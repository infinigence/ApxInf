//! Device-composed reference Gated Delta rule for Ascend 910.

#[cfg(feature = "910b-bf16-native")]
mod cann;
#[cfg(feature = "910b-bf16-native")]
mod cann_gates;
mod chunked;
#[cfg(feature = "910b-bf16-native")]
mod decay;
#[cfg(feature = "910b-bf16-native")]
mod delta_proj_conv;
#[cfg(feature = "910b-bf16-native")]
mod gates;
mod native;
#[cfg(feature = "910b-bf16-native")]
mod native_chunk;
#[cfg(feature = "910b-bf16-native")]
mod qkv_l2;
#[cfg(feature = "910b-bf16-native")]
mod qkv_pack;
#[cfg(feature = "910b-bf16-native")]
mod readout;
#[cfg(feature = "910b-bf16-native")]
mod scan;
#[cfg(feature = "910b-bf16-native")]
pub use cann_gates::try_cann_gates_bf16;
#[cfg(feature = "910b-bf16-native")]
pub use delta_proj_conv::{try_delta_ab_conv_bf16, try_delta_proj_conv_bf16};
#[cfg(feature = "910b-bf16-native")]
pub use qkv_l2::try_conv_l2_qkv_bf16;
#[cfg(feature = "910b-bf16-native")]
pub use qkv_l2::try_split_l2_qkv_bf16;
#[cfg(feature = "910b-bf16-native")]
pub use readout::try_delta_readout_rows_bf16;

use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use crate::runtime::{
    acl_tensor::AclTensor,
    execution::{transfers::to_npu, AscendNewContext},
    ffi::aclnn::aclFormat,
};

use super::gather;
use native::StreamOps;

/// Single-sequence, contiguous TND operands. Query and key have already been
/// L2-normalized. Beta is BF16; log decay is F32. Both gates are TN.
pub struct GatedDeltaRuleArgs<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub beta: &'a Tensor,
    pub log_decay: &'a Tensor,
    pub output: &'a mut Tensor,
}

/// Apply unweighted RMS normalization, a learned BF16 weight and FP32 SiLU gating.
#[cfg(feature = "910b-bf16-native")]
pub struct GatedDeltaReadout<'a> {
    pub gate: &'a Tensor,
    pub weight: &'a Tensor,
    pub eps: f32,
}

/// Gate projection deferred into the native DeltaNet QKV pack launch.
/// The packed weight is identified by its device address and logical extent,
/// which the caller reads from the opaque NZ weight handle.
#[cfg(feature = "910b-bf16-native")]
pub struct GatedDeltaDeferredGate<'a> {
    pub input: &'a Tensor,
    pub weight_ptr: usize,
    pub weight_shape: [usize; 2],
    pub output: &'a Tensor,
}

/// One BF16 projection with A followed by B on each token row.
#[cfg(feature = "910b-bf16-native")]
pub struct GatedDeltaGateProjection<'a> {
    pub ab: &'a Tensor,
    pub dt_bias: &'a Tensor,
    pub negative_decay: &'a Tensor,
}

#[cfg(feature = "910b-bf16-native")]
enum GateInputs<'a> {
    Prepared {
        beta: &'a Tensor,
        log_decay: &'a Tensor,
    },
    Projected(GatedDeltaGateProjection<'a>),
}

#[cfg(feature = "910b-bf16-native")]
enum QkvInput<'a> {
    Activated(&'a Tensor),
    PaddedProjection(&'a Tensor, &'a [Tensor]),
}

const HEADS: usize = 16;
const WIDTH: usize = 128;
const VECTOR_ELEMS: usize = HEADS * WIDTH;

fn query_scale() -> f32 {
    1.0 / (WIDTH as f32).sqrt()
}

/// An FP32 recurrence composed from CANN operators. Each invocation starts
/// from zero state and uses scratch owned by the profile.
pub struct GatedDeltaRule<'ctx> {
    ctx: &'ctx AscendNewContext,
    tokens: usize,
    schedule: Schedule<'ctx>,
    #[cfg(feature = "910b-bf16-native")]
    native_chunk: Option<native_chunk::NativeChunk384>,
    #[cfg(feature = "910b-bf16-native")]
    native_chunk_320: Option<native_chunk::NativeChunk320>,
}

enum Schedule<'ctx> {
    Sequential(Box<Sequential<'ctx>>),
    Chunked(Box<chunked::Chunked>),
    #[cfg(feature = "910b-bf16-native")]
    Cann(Box<cann::CannDelta<'ctx>>),
    /// Only the chip-local native suffix kernel runs for this plan.
    #[cfg(feature = "910b-bf16-native")]
    Native,
}

impl<'ctx> GatedDeltaRule<'ctx> {
    pub fn prepare(
        ctx: &'ctx AscendNewContext,
        tokens: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> Result<Self> {
        Self::prepare_impl(ctx, tokens, key_heads, value_heads, false)
    }

    /// Prepare for a contiguous [token, 2, head, width] Q/K operand.
    pub fn prepare_packed_qk(
        ctx: &'ctx AscendNewContext,
        tokens: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> Result<Self> {
        Self::prepare_impl(ctx, tokens, key_heads, value_heads, true)
    }

    fn prepare_impl(
        ctx: &'ctx AscendNewContext,
        tokens: usize,
        key_heads: usize,
        value_heads: usize,
        packed: bool,
    ) -> Result<Self> {
        let token_limit_divisor = if packed { 3 } else { 2 };
        if tokens == 0
            || tokens > (i32::MAX as usize + 1) / token_limit_divisor
            || key_heads != HEADS
            || value_heads != HEADS
        {
            return Err(Error::Contract(
                "910 gated delta rule requires one nonempty sequence and 16 heads",
            ));
        }
        super::super::validate_device(ctx)?;
        ctx.ensure_context();
        #[cfg(feature = "910b-bf16-native")]
        let native_chunk =
            if packed && tokens == native_chunk::TOKENS && super::supports_910b4_1_kernels() {
                native_chunk::NativeChunk384::prepare(ctx).ok()
            } else {
                None
            };
        #[cfg(feature = "910b-bf16-native")]
        let native_chunk_320 = if packed
            && tokens == native_chunk::TOKENS_SUFFIX
            && super::supports_910b4_1_kernels()
        {
            native_chunk::NativeChunk320::prepare(ctx).ok()
        } else {
            None
        };
        #[cfg(feature = "910b-bf16-native")]
        if native_chunk_320.is_some() {
            return Ok(Self {
                ctx,
                tokens,
                schedule: Schedule::Native,
                native_chunk,
                native_chunk_320,
            });
        }
        #[cfg(feature = "910b-bf16-native")]
        if packed && matches!(tokens, 384 | 448) && super::supports_910b4_1_kernels() {
            if let Ok(plan) = cann::CannDelta::prepare(ctx, tokens) {
                return Ok(Self {
                    ctx,
                    tokens,
                    schedule: Schedule::Cann(Box::new(plan)),
                    native_chunk,
                    native_chunk_320,
                });
            }
        }
        let schedule = if packed && chunked::supports(tokens) {
            Schedule::Chunked(Box::new(chunked::Chunked::prepare(ctx, tokens)?))
        } else {
            Schedule::Sequential(Box::new(Sequential::prepare(ctx, tokens, packed)?))
        };
        Ok(Self {
            ctx,
            tokens,
            schedule,
            #[cfg(feature = "910b-bf16-native")]
            native_chunk,
            #[cfg(feature = "910b-bf16-native")]
            native_chunk_320,
        })
    }

    /// Submit on the bound stream. Run under an execution session for capture.
    /// The session, operands and plan must remain alive through completion.
    pub fn enqueue(&mut self, args: GatedDeltaRuleArgs<'_>) -> Result<()> {
        self.enqueue_impl(
            Some(args.query),
            args.key,
            args.value,
            args.beta,
            args.log_decay,
            args.output,
        )
    }

    /// Submit normalized packed Q/K, with the same stream and lifetime requirements.
    pub fn enqueue_packed_qk(
        &mut self,
        qk: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        output: &mut Tensor,
    ) -> Result<()> {
        self.enqueue_impl(None, qk, value, beta, log_decay, output)
    }

    /// Submit contiguous BF16 [token, Q/K/V, head, width] with Q and K
    /// L2-normalized by the native packing kernel. False leaves work unsubmitted.
    #[cfg(feature = "910b-bf16-native")]
    pub fn try_enqueue_qkv(
        &mut self,
        qkv: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        output: &mut Tensor,
        eps: f32,
    ) -> Result<bool> {
        self.try_enqueue_qkv_impl(
            QkvInput::Activated(qkv),
            GateInputs::Prepared { beta, log_decay },
            None,
            output,
            eps,
            None,
        )
    }

    /// As in `try_enqueue_qkv`, with an RMS-normalized and gated BF16 readout.
    #[cfg(feature = "910b-bf16-native")]
    pub fn try_enqueue_qkv_with_readout(
        &mut self,
        qkv: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        output: &mut Tensor,
        eps: f32,
        readout: GatedDeltaReadout<'_>,
    ) -> Result<bool> {
        self.try_enqueue_qkv_impl(
            QkvInput::Activated(qkv),
            GateInputs::Prepared { beta, log_decay },
            None,
            output,
            eps,
            Some(readout),
        )
    }

    /// Prepare the gates on the bound stream and submit the packed recurrence.
    /// False leaves work unsubmitted.
    #[cfg(feature = "910b-bf16-native")]
    pub fn try_enqueue_qkv_with_projected_gates(
        &mut self,
        qkv: &Tensor,
        gates: GatedDeltaGateProjection<'_>,
        output: &mut Tensor,
        eps: f32,
        readout: GatedDeltaReadout<'_>,
    ) -> Result<bool> {
        self.try_enqueue_qkv_impl(
            QkvInput::Activated(qkv),
            GateInputs::Projected(gates),
            None,
            output,
            eps,
            Some(readout),
        )
    }

    /// Fuse four causal taps and BF16 SiLU into packed QKV preparation.
    /// The projection has three leading history rows. False submits no work.
    #[cfg(feature = "910b-bf16-native")]
    pub fn try_enqueue_convolved_qkv(
        &mut self,
        padded: &Tensor,
        taps: &[Tensor],
        gates: GatedDeltaGateProjection<'_>,
        output: &mut Tensor,
        eps: f32,
        readout: GatedDeltaReadout<'_>,
    ) -> Result<bool> {
        self.try_enqueue_qkv_impl(
            QkvInput::PaddedProjection(padded, taps),
            GateInputs::Projected(gates),
            None,
            output,
            eps,
            Some(readout),
        )
    }

    /// Fuse the DeltaNet gate projection into the AIC half of a MIX pack
    /// launch while the AIV half prepares the convolved QKV. False submits no work.
    #[cfg(feature = "910b-bf16-native")]
    pub fn try_enqueue_convolved_qkv_with_gate(
        &mut self,
        padded: &Tensor,
        taps: &[Tensor],
        gates: GatedDeltaGateProjection<'_>,
        deferred: GatedDeltaDeferredGate<'_>,
        output: &mut Tensor,
        eps: f32,
        readout: GatedDeltaReadout<'_>,
    ) -> Result<bool> {
        self.try_enqueue_qkv_impl(
            QkvInput::PaddedProjection(padded, taps),
            GateInputs::Projected(gates),
            Some(deferred),
            output,
            eps,
            Some(readout),
        )
    }

    /// Whether the CANN BF16 recurrence schedule is active for this plan.
    #[cfg(feature = "910b-bf16-native")]
    pub fn supports_cann_qkv(&self) -> bool {
        matches!(self.schedule, Schedule::Cann(_) | Schedule::Native)
    }

    /// Whether the 320-row cached-prefix suffix kernel plan is available.
    #[cfg(feature = "910b-bf16-native")]
    pub fn native_320_available(&self) -> bool {
        self.native_chunk_320.is_some() && self.tokens == native_chunk::TOKENS_SUFFIX
    }

    /// Whether the 384-row native kernel plan (and its seed state capture) is available.
    #[cfg(feature = "910b-bf16-native")]
    pub fn native_384_available(&self) -> bool {
        self.native_chunk.is_some() && self.tokens == native_chunk::TOKENS
    }

    /// Submit normalized contiguous BF16 query/key/value with the CANN
    /// `aclnnChunkGatedDeltaRule` operator. The output holds the unnormalized
    /// recurrence result; callers apply the gated readout.
    #[cfg(feature = "910b-bf16-native")]
    pub fn enqueue_cann_qkv(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        output: &mut Tensor,
    ) -> Result<()> {
        let Schedule::Cann(plan) = &mut self.schedule else {
            return Err(Error::Contract(
                "gated delta rule CANN schedule is unavailable",
            ));
        };
        plan.enqueue(query, key, value, beta, log_decay, output)
    }

    /// Run the chip-local 16-block MIX chunked gated delta rule with fused
    /// gated RMS readout for the 384-row prefill path. Returns `Ok(false)`
    /// without submitting work if preconditions are not met.
    #[cfg(feature = "910b-bf16-native")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_enqueue_native_384_with_readout(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        readout: GatedDeltaReadout<'_>,
        state_out: Option<&Tensor>,
        output: &mut Tensor,
    ) -> Result<bool> {
        let Some(plan) = &self.native_chunk else {
            return Ok(false);
        };
        if self.tokens != native_chunk::TOKENS {
            return Ok(false);
        }
        plan.enqueue_with_readout(
            self.ctx,
            query,
            key,
            value,
            beta,
            log_decay,
            readout.gate,
            readout.weight,
            state_out,
            readout.eps,
            output,
        )
    }

    /// Run the chip-local 320-row suffix chunked gated delta rule from the
    /// cached FP32 prefix state with fused gated RMS readout.
    #[cfg(feature = "910b-bf16-native")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_enqueue_native_320_with_readout(
        &mut self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        initial_state: &Tensor,
        readout: GatedDeltaReadout<'_>,
        output: &mut Tensor,
    ) -> Result<bool> {
        let Some(plan) = &self.native_chunk_320 else {
            return Ok(false);
        };
        if self.tokens != native_chunk::TOKENS_SUFFIX {
            return Ok(false);
        }
        plan.enqueue_with_readout(
            self.ctx,
            query,
            key,
            value,
            beta,
            log_decay,
            readout.gate,
            readout.weight,
            initial_state,
            readout.eps,
            output,
        )
    }

    #[cfg(feature = "910b-bf16-native")]
    pub fn supports_projected_gates(&self) -> bool {
        let schedule_supported = match &self.schedule {
            Schedule::Chunked(_) => self.tokens == qkv_pack::TOKENS,
            Schedule::Cann(_) | Schedule::Native => true,
            Schedule::Sequential(_) => false,
        };
        schedule_supported && super::supports_910b4_1_kernels()
    }

    #[cfg(feature = "910b-bf16-native")]
    fn try_enqueue_qkv_impl(
        &mut self,
        input: QkvInput<'_>,
        gates: GateInputs<'_>,
        deferred_gate: Option<GatedDeltaDeferredGate<'_>>,
        output: &mut Tensor,
        eps: f32,
        readout: Option<GatedDeltaReadout<'_>>,
    ) -> Result<bool> {
        let Schedule::Chunked(plan) = &mut self.schedule else {
            return Ok(false);
        };
        let tokens = self.tokens;
        if tokens != qkv_pack::TOKENS {
            return Ok(false);
        }
        let activated_shape = [tokens, 3, HEADS, WIDTH];
        let padded_shape = [tokens + 3, 3 * VECTOR_ELEMS];
        let tap_shape = [1, 3 * VECTOR_ELEMS];
        let (qkv, shape, taps): (_, &[usize], _) = match input {
            QkvInput::Activated(qkv) => (qkv, &activated_shape, None),
            QkvInput::PaddedProjection(padded, taps) => {
                let [a, b, c, d] = taps else {
                    return Ok(false);
                };
                if taps
                    .iter()
                    .any(|tap| tap.dtype() != DType::F32 || tap.shape().dims() != tap_shape)
                {
                    return Ok(false);
                }
                (padded, &padded_shape, Some([a, b, c, d]))
            }
        };
        if qkv.dtype() != DType::BF16 || qkv.shape().dims() != shape {
            return Ok(false);
        }
        self.ctx.ensure_context();
        if !super::supports_910b4_1_kernels() {
            return Ok(false);
        }
        let activations = [tokens, HEADS, WIDTH];
        let output = address(self.ctx, output, &activations, DType::BF16)?;
        let operand = |tensor: &Tensor, shape: &[usize], dtype| {
            disjoint_address(self.ctx, tensor, shape, dtype, &output)
        };
        let qkv = operand(qkv, shape, DType::BF16)?;
        let taps = if let Some(taps) = taps {
            let [a, b, c, d] = taps.map(|tap| operand(tap, &tap_shape, DType::F32));
            let taps = [a?, b?, c?, d?];
            if taps.iter().any(|ptr| ptr % 32 != 0) {
                return Ok(false);
            }
            Some(taps)
        } else {
            None
        };
        if qkv % 32 != 0 {
            return Ok(false);
        }
        let (readout, readout_gate) = match readout {
            Some(readout) => {
                if readout.gate.shape().dims() != activations
                    || readout.weight.shape().dims() != [WIDTH]
                    || readout.gate.dtype() != DType::BF16
                    || readout.weight.dtype() != DType::BF16
                    || !readout.eps.is_finite()
                    || readout.eps <= 0.0
                {
                    return Ok(false);
                }
                let gate = operand(readout.gate, &activations, DType::BF16)?;
                let weight = operand(readout.weight, &[WIDTH], DType::BF16)?;
                if [gate, weight, output.start].iter().any(|ptr| ptr % 32 != 0) {
                    return Ok(false);
                }
                (
                    chunked::Readout::Gated {
                        output: output.start,
                        gate,
                        weight,
                        eps: readout.eps,
                    },
                    Some(gate),
                )
            }
            None => (chunked::Readout::Plain(output.start), None),
        };
        let gates = match gates {
            GateInputs::Prepared { beta, log_decay } => chunked::Gates::Prepared {
                beta: operand(beta, &[tokens, HEADS], DType::BF16)?,
                log_decay: operand(log_decay, &[tokens, HEADS], DType::F32)?,
            },
            GateInputs::Projected(gates) => {
                if gates.ab.shape().dims() != [tokens, 2 * HEADS]
                    || gates.dt_bias.numel() != HEADS
                    || gates.negative_decay.numel() != HEADS
                    || gates.ab.dtype() != DType::BF16
                    || gates.dt_bias.dtype() != DType::F32
                    || gates.negative_decay.dtype() != DType::F32
                {
                    return Ok(false);
                }
                let ab = operand(gates.ab, &[tokens, 2 * HEADS], DType::BF16)?;
                let dt_bias = operand(gates.dt_bias, gates.dt_bias.shape().dims(), DType::F32)?;
                let negative_decay = operand(
                    gates.negative_decay,
                    gates.negative_decay.shape().dims(),
                    DType::F32,
                )?;
                if [ab, dt_bias, negative_decay]
                    .iter()
                    .any(|ptr| ptr % 32 != 0)
                {
                    return Ok(false);
                }
                chunked::Gates::Projected(gates::Inputs {
                    ab,
                    dt_bias,
                    negative_decay,
                })
            }
        };
        let gate_projection = match deferred_gate {
            Some(deferred) => {
                if deferred.input.dtype() != DType::BF16
                    || deferred.input.shape().dims() != [tokens, VECTOR_ELEMS]
                    || deferred.output.dtype() != DType::BF16
                    || deferred.output.shape().dims() != activations
                    || deferred.weight_shape != [VECTOR_ELEMS, VECTOR_ELEMS]
                {
                    return Ok(false);
                }
                let gate_input = operand(deferred.input, &[tokens, VECTOR_ELEMS], DType::BF16)?;
                let gate_output = operand(deferred.output, &activations, DType::BF16)?;
                let weight = deferred.weight_ptr;
                if readout_gate != Some(gate_output)
                    || weight == 0
                    || weight % 32 != 0
                    || gate_input % 32 != 0
                {
                    return Ok(false);
                }
                Some(qkv_pack::GateProjection {
                    input: gate_input,
                    weight,
                    output: gate_output,
                })
            }
            None => None,
        };
        plan.enqueue(
            self.ctx,
            &StreamOps::new(self.ctx.raw_stream()),
            chunked::Vectors::Qkv {
                qkv,
                taps,
                eps,
                gate: gate_projection,
            },
            gates,
            readout,
        )?;
        Ok(true)
    }

    fn enqueue_impl(
        &mut self,
        query: Option<&Tensor>,
        key_or_qk: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
        output: &mut Tensor,
    ) -> Result<()> {
        let act = [self.tokens, HEADS, WIDTH];
        let gate = [self.tokens, HEADS];
        let output = address(self.ctx, output, &act, DType::BF16)?;
        let operand = |tensor: &Tensor, shape: &[usize], dtype| {
            disjoint_address(self.ctx, tensor, shape, dtype, &output)
        };
        let input = |tensor: &Tensor, shape: &[usize], dtype| {
            describe(operand(tensor, shape, dtype)?, tensor.shape(), dtype)
        };
        let stream = StreamOps::new(self.ctx.raw_stream());
        match &mut self.schedule {
            Schedule::Sequential(plan) => {
                let query = query.map(|q| input(q, &act, DType::BF16)).transpose()?;
                match &query {
                    Some(_) => operand(key_or_qk, &act, DType::BF16)?,
                    None => operand(key_or_qk, &[self.tokens, 2, HEADS, WIDTH], DType::BF16)?,
                };
                plan.enqueue(
                    &stream,
                    query,
                    key_or_qk,
                    &input(value, &act, DType::BF16)?,
                    &input(beta, &gate, DType::BF16)?,
                    &input(log_decay, &gate, DType::F32)?,
                    output.start,
                )
            }
            Schedule::Chunked(plan) => {
                if query.is_some() {
                    return Err(Error::Contract(
                        "gated delta rule Q/K layout does not match plan",
                    ));
                }
                plan.enqueue(
                    self.ctx,
                    &stream,
                    chunked::Vectors::Normalized {
                        qk: operand(key_or_qk, &[self.tokens, 2, HEADS, WIDTH], DType::BF16)?,
                        value: operand(value, &act, DType::BF16)?,
                    },
                    chunked::Gates::Prepared {
                        beta: operand(beta, &gate, DType::BF16)?,
                        log_decay: operand(log_decay, &gate, DType::F32)?,
                    },
                    chunked::Readout::Plain(output.start),
                )
            }
            #[cfg(feature = "910b-bf16-native")]
            Schedule::Cann(_) => Err(Error::Contract(
                "gated delta rule requires separate query and key operands for CANN",
            )),
            #[cfg(feature = "910b-bf16-native")]
            Schedule::Native => Err(Error::Contract(
                "gated delta rule suffix plan only runs the native 320 kernel",
            )),
        }
    }
}

struct Sequential<'ctx> {
    ctx: &'ctx AscendNewContext,
    tokens: usize,
    // FP32 scaled Q followed by widened K for separate inputs, or BF16
    // gathered pairs for packed inputs.
    vectors: Tensor,
    packed_scales: Option<Tensor>,
    vector_rows: Tensor,
    paired_vectors: Tensor,
    paired_result: Tensor,
    value: Tensor,
    beta: Tensor,
    decay: Tensor,
    initial: Tensor,
    states: Tensor,
    prediction: Tensor,
    innovation: Tensor,
    weighted_innovation: Tensor,
}

impl<'ctx> Sequential<'ctx> {
    fn prepare(ctx: &'ctx AscendNewContext, tokens: usize, packed: bool) -> Result<Self> {
        let activation = Shape::from((tokens, HEADS, WIDTH));
        let gate = Shape::from((tokens, HEADS));
        let state = Shape::from((HEADS, WIDTH, WIDTH));
        let row = Shape::from((HEADS, 1, WIDTH));
        let initial = ctx.retain_output(&to_npu(
            &Tensor::zeros(state.clone(), DType::F32),
            ctx.device_id(),
        )?)?;
        let alloc = |shape: &Shape| ctx.allocate_output(shape.clone(), DType::F32);
        let upload_rows = |rows: &[i32]| {
            ctx.retain_output(&to_npu(
                &Tensor::from_i32(vec![rows.len()], rows)?,
                ctx.device_id(),
            )?)
        };
        let mut vector_rows = Vec::with_capacity(2 * tokens);
        let mut scales = Vec::with_capacity(if packed { 2 * tokens } else { 0 });
        let scale = query_scale();
        for token in 0..tokens {
            let next = (token + 1) % tokens;
            let (query, key) = if packed {
                // Keep K0 in the last pair's spare slot.
                (2 * token, 2 * next + 1)
            } else if next == 0 {
                (token, token)
            } else {
                (token, tokens + next)
            };
            // The updated state always precedes the next decayed state.
            vector_rows.extend([query as i32, key as i32]);
            if packed {
                scales.extend([scale, 1.0]);
            }
        }
        let packed_scales = if packed {
            let scales = Tensor::from_f32((2 * tokens, 1), &scales)?;
            Some(ctx.retain_output(&to_npu(&scales, ctx.device_id())?)?)
        } else {
            None
        };
        let pair = Shape::from((2 * tokens, VECTOR_ELEMS));
        Ok(Self {
            ctx,
            tokens,
            vectors: ctx
                .allocate_output(pair.clone(), if packed { DType::BF16 } else { DType::F32 })?,
            packed_scales,
            vector_rows: upload_rows(&vector_rows)?,
            paired_vectors: alloc(&pair)?,
            paired_result: alloc(&pair)?,
            value: alloc(&activation)?,
            beta: alloc(&gate)?,
            decay: alloc(&gate)?,
            initial,
            states: alloc(&Shape::from((2 * HEADS, WIDTH, WIDTH)))?,
            prediction: alloc(&row)?,
            innovation: alloc(&row)?,
            weighted_innovation: alloc(&row)?,
        })
    }

    fn enqueue(
        &mut self,
        stream: &StreamOps,
        query: Option<AclTensor>,
        key_or_qk: &Tensor,
        value: &AclTensor,
        beta: &AclTensor,
        log_decay: &AclTensor,
        output: usize,
    ) -> Result<()> {
        match (query, &self.packed_scales) {
            (Some(query), None) => {
                let key = self.descriptor(key_or_qk)?;
                let shape = (self.tokens, HEADS, WIDTH);
                // Pair outputs are written later on this stream.
                let widened_query = self.row(&self.paired_result, 0, shape)?;
                stream.cast(&query, &widened_query, DType::F32)?;
                stream.cast(&key, &self.row(&self.vectors, 1, shape)?, DType::F32)?;
                stream.scale(
                    &widened_query,
                    query_scale(),
                    &self.row(&self.vectors, 0, shape)?,
                )?;
                gather::lookup(
                    self.ctx,
                    &self.vectors,
                    &self.vector_rows,
                    &mut self.paired_vectors,
                )?;
            }
            (None, Some(scales)) => {
                let qk = key_or_qk.reshape((2 * self.tokens, VECTOR_ELEMS))?;
                gather::lookup(self.ctx, &qk, &self.vector_rows, &mut self.vectors)?;
                // Mul promotes the BF16 rows to the FP32 factor and output
                // type. Q uses the query scale, and K uses unity.
                stream.multiply(
                    &self.descriptor(&self.vectors)?,
                    &self.descriptor(scales)?,
                    &self.descriptor(&self.paired_vectors)?,
                )?;
            }
            _ => {
                return Err(Error::Contract(
                    "gated delta rule Q/K layout does not match plan",
                ));
            }
        }
        stream.cast(value, &self.descriptor(&self.value)?, DType::F32)?;
        stream.cast(beta, &self.descriptor(&self.beta)?, DType::F32)?;
        stream.exp(log_decay, &self.descriptor(&self.decay)?)?;
        let state_shape = (HEADS, WIDTH, WIDTH);
        let updated = self.row(&self.states, 0, state_shape)?;
        let decayed = self.row(&self.states, 1, state_shape)?;
        let state_range = address(
            self.ctx,
            &self.states,
            self.states.shape().dims(),
            DType::F32,
        )?;
        let updated_transposed = transposed_state(state_range.start, HEADS)?;
        let decayed_transposed =
            transposed_state(state_range.start + state_range.len() / 2, HEADS)?;
        let paired_states = transposed_state(state_range.start, 2 * HEADS)?;
        let initial = self.descriptor(&self.initial)?;
        let column = (HEADS, WIDTH, 1);
        let pair_column = (2 * HEADS, WIDTH, 1);
        let row = (HEADS, 1, WIDTH);
        let key_at = |token| {
            if self.packed_scales.is_some() {
                // Each key shares a pair with the previous token's query.
                // K0 occupies the unused key slot of the last pair.
                let previous = if token == 0 {
                    self.tokens - 1
                } else {
                    token - 1
                };
                self.row(&self.paired_vectors, 2 * previous + 1, column)
            } else {
                self.row(&self.vectors, self.tokens + token, column)
            }
        };
        let decay_at = |token| self.row(&self.decay, token, (HEADS, 1, 1));
        stream.multiply(&initial, &decay_at(0)?, &decayed)?;
        stream.matmul(
            &decayed_transposed,
            &key_at(0)?,
            &self.row(&self.prediction, 0, column)?,
        )?;
        let mut prediction = self.descriptor(&self.prediction)?;
        let innovation = self.descriptor(&self.innovation)?;
        let weighted = self.descriptor(&self.weighted_innovation)?;
        for token in 0..self.tokens {
            let k_column = key_at(token)?;
            let v = self.row(&self.value, token, row)?;
            let beta = self.row(&self.beta, token, (HEADS, 1, 1))?;
            stream.subtract(&v, &prediction, &innovation)?;
            stream.multiply(&innovation, &beta, &weighted)?;
            // Broadcast the key column and weighted innovation row into the
            // state update. The distinct output slot lets Addcmul consume
            // the decayed state without aliasing or a full-size update buffer.
            stream.add_product(&decayed, &k_column, &weighted, &updated)?;
            if token + 1 == self.tokens {
                let readout_row = 2 * token;
                let query = self.row(&self.paired_vectors, readout_row, column)?;
                let y = self.row(&self.paired_result, readout_row, column)?;
                stream.matmul(&updated_transposed, &query, &y)?;
                break;
            }
            // Readout reads the updated state. The next prediction reads the
            // other slot, after its own FP32 decay. Batched Matmul has one
            // independent matrix-vector product for each head of each slot.
            stream.multiply(&updated, &decay_at(token + 1)?, &decayed)?;
            let vectors = self.row(&self.paired_vectors, token, pair_column)?;
            let output = self.row(&self.paired_result, token, pair_column)?;
            stream.matmul(&paired_states, &vectors, &output)?;
            prediction = self.row(&self.paired_result, 2 * token + 1, row)?;
        }

        // Each pair stores the readout first and the next prediction second.
        let shape = Shape::from((self.tokens, VECTOR_ELEMS));
        let paired = address(
            self.ctx,
            &self.paired_result,
            self.paired_result.shape().dims(),
            DType::F32,
        )?;
        let width = VECTOR_ELEMS as i64;
        let readouts = AclTensor::from_device_strided(
            paired.start,
            &[self.tokens as i64, width],
            &[2 * width, 1],
            DType::F32,
            &[2 * self.tokens as i64, width],
            aclFormat::ACL_FORMAT_ND,
        );
        if readouts.raw().is_null() {
            return Err(Error::Contract("could not describe gated delta readouts"));
        }
        stream.cast(
            &readouts,
            &describe(output, &shape, DType::BF16)?,
            DType::BF16,
        )
    }

    fn row(
        &self,
        buffer: &Tensor,
        token: usize,
        shape: (usize, usize, usize),
    ) -> Result<AclTensor> {
        let extent = address(self.ctx, buffer, buffer.shape().dims(), DType::F32)?;
        let shape = Shape::from(shape);
        let row_bytes = shape.numel() * DType::F32.size_in_bytes();
        let offset = token * row_bytes;
        if offset + row_bytes > extent.len() {
            return Err(Error::Contract("invalid gated delta row extent"));
        }
        describe(extent.start + offset, &shape, DType::F32)
    }

    fn descriptor(&self, tensor: &Tensor) -> Result<AclTensor> {
        let address = address(self.ctx, tensor, tensor.shape().dims(), tensor.dtype())?;
        describe(address.start, tensor.shape(), tensor.dtype())
    }
}

fn disjoint_address(
    ctx: &AscendNewContext,
    tensor: &Tensor,
    shape: &[usize],
    dtype: DType,
    output: &std::ops::Range<usize>,
) -> Result<usize> {
    let range = address(ctx, tensor, shape, dtype)?;
    if range.start < output.end && output.start < range.end {
        return Err(Error::Contract(
            "gated delta rule output overlaps an operand",
        ));
    }
    Ok(range.start)
}

fn address(
    ctx: &AscendNewContext,
    tensor: &Tensor,
    shape: &[usize],
    dtype: DType,
) -> Result<std::ops::Range<usize>> {
    let expected = Device::Npu(ctx.device_id());
    let Storage::Gpu { handle, device } = tensor.storage() else {
        return Err(Error::Contract("gated delta rule requires device storage"));
    };
    if tensor.device() != expected
        || *device != expected
        || tensor.dtype() != dtype
        || tensor.shape().dims() != shape
        || handle.ptr() == 0
    {
        return Err(Error::Contract("incompatible gated delta rule operand"));
    }
    let bytes = tensor.size_in_bytes();
    let end = handle
        .ptr()
        .checked_add(bytes)
        .filter(|_| handle.len() >= bytes)
        .ok_or(Error::Contract("invalid gated delta rule storage extent"))?;
    Ok(handle.ptr()..end)
}

fn transposed_state(ptr: usize, heads: usize) -> Result<AclTensor> {
    let dims = [heads as i64, WIDTH as i64, WIDTH as i64];
    // Expose [head, value, key] to Matmul. Pointwise operations still use
    // the dense [head, key, value] view of the corresponding state slot.
    let view = AclTensor::from_device_strided(
        ptr,
        &dims,
        &[(WIDTH * WIDTH) as i64, 1, WIDTH as i64],
        DType::F32,
        &dims,
        aclFormat::ACL_FORMAT_ND,
    );
    if view.raw().is_null() {
        return Err(Error::Contract(
            "could not describe transposed gated delta state",
        ));
    }
    Ok(view)
}

fn describe(address: usize, shape: &Shape, dtype: DType) -> Result<AclTensor> {
    let value = AclTensor::from_device(address, shape, dtype);
    if value.raw().is_null() {
        return Err(Error::Contract(
            "could not describe gated delta rule operand",
        ));
    }
    Ok(value)
}
