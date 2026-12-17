//! Greedy generation loop (Stage 7): forced prefix, suppress /
//! begin-suppress masks, EOS latch, 448 cap. Token-exact against the
//! frozen HF oracle (`devlocal/whisper/reports/stage7-generation-spec.md`).

use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{
    whisper_add, whisper_argmax, CudaContext as Context, CudaEvent, HostMappedBuffer,
};

use super::decoder::{
    id_to_host, ids_to_device, ids_to_device_into, Decoder, DecoderLayerCache, DecoderSpace,
};
use super::ops;
use super::weights::Weights;

pub const VOCAB: usize = 51866;
pub const SOT: i32 = 50258;
/// zh (explicit-language profile).
pub const LANG_ZH: i32 = 50260;
pub const TASK_TRANSCRIBE: i32 = 50360;
pub const NOTIMESTAMPS: i32 = 50364;
pub const EOS: i32 = 50257;
pub const MAX_TOKENS: usize = 448;

/// `suppress_tokens` from generation_config.json — masked EVERY step.
/// (88 ids — the Stage 7 spec draft said "82", miscounted; this list is
/// verified against the checkpoint's generation_config.json.)
pub const SUPPRESS_TOKENS: [i32; 88] = [
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 359,
    503, 522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246, 3253, 3268,
    3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331,
    12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075, 21675, 22520,
    26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470, 36865, 42863, 47425, 49870, 50254,
    50258, 50359, 50360, 50361, 50362, 50363,
];

/// `begin_suppress_tokens` — masked at the first generated step only.
pub const BEGIN_SUPPRESS: [i32; 2] = [220, 50257];

/// Forced decoder prefix for the explicit-language transcribe profile.
pub fn prefix() -> Vec<i32> {
    vec![SOT, LANG_ZH, TASK_TRANSCRIBE, NOTIMESTAMPS]
}

/// Per-step decode buffers whose addresses stay fixed across transcriptions,
/// so the relaxed session's operator cache keys recur. Built once, only when
/// the session is enabled.
pub struct GenerationScratch {
    /// `[1]` I32 token id fed to the decoder.
    pub ids: Tensor,
    /// `[1, VOCAB]` F16 logits.
    pub logits: Tensor,
    /// `[1, VOCAB]` F16 logits + suppression bias.
    pub masked: Tensor,
    /// `[1]` I32 argmax index.
    pub index: Tensor,
    /// `[1, VOCAB]` F16 suppress bias (every step after the first).
    pub bias: Tensor,
    /// `[1, VOCAB]` F16 begin-suppress bias (first generated step only).
    pub begin_bias: Tensor,
    /// `[MAX_TOKENS]` u32 pinned staging for argmax ids.
    pub pinned_ids: HostMappedBuffer,
    /// Two alternating events over `pinned_ids` copies.
    pub events: [CudaEvent; 2],
}

impl GenerationScratch {
    pub fn new(ctx: &Context) -> Result<Self> {
        let ids = ctx
            .allocate_output(Shape::new(vec![1]), DType::I32)
            .map_err(|e| Error::Other(format!("ids alloc: {e}")))?;
        let logits = ops::alloc(ctx, &[1, VOCAB])?;
        let masked = ops::alloc(ctx, &[1, VOCAB])?;
        let index = ctx
            .allocate_output(Shape::new(vec![1]), DType::I32)
            .map_err(|e| Error::Other(format!("argmax alloc: {e}")))?;
        let bias = ops::alloc(ctx, &[1, VOCAB])?;
        let begin_bias = ops::alloc(ctx, &[1, VOCAB])?;
        ops::upload_into(ctx, &suppress_bias_host(&[])?, &bias)?;
        ops::upload_into(ctx, &suppress_bias_host(&BEGIN_SUPPRESS)?, &begin_bias)?;
        let pinned_ids =
            HostMappedBuffer::alloc(MAX_TOKENS * std::mem::size_of::<u32>(), ctx.device_id())
                .map_err(|e| Error::Other(format!("pinned ids alloc: {e}")))?;
        let events = [
            CudaEvent::new(ctx.device_id())
                .map_err(|e| Error::Other(format!("event alloc: {e}")))?,
            CudaEvent::new(ctx.device_id())
                .map_err(|e| Error::Other(format!("event alloc: {e}")))?,
        ];
        Ok(Self {
            ids,
            logits,
            masked,
            index,
            bias,
            begin_bias,
            pinned_ids,
            events,
        })
    }
}

/// Host F16 `[1, VOCAB]` additive bias: -65504 (F16 min) at the suppressed
/// ids, 0 elsewhere. Adding it to a logits row drives the suppressed entries
/// to the F16 floor before argmax.
fn suppress_bias_host(extra: &[i32]) -> Result<Tensor> {
    let mut vals = vec![0.0f32; VOCAB];
    for id in SUPPRESS_TOKENS.iter().chain(extra.iter()) {
        let id = *id as usize;
        if id < VOCAB {
            vals[id] = -65504.0;
        }
    }
    let f16: Vec<half::f16> = vals.iter().map(|v| half::f16::from_f32(*v)).collect();
    Tensor::from_f16(vec![1, VOCAB], &f16)
        .map_err(|e| Error::Other(format!("bias host tensor: {e}")))
}

fn suppress_bias(ctx: &Context, extra: &[i32]) -> Result<Tensor> {
    let host = suppress_bias_host(extra)?;
    apxinf_cuda_new::transfers::to_cuda(&host, ctx.device_id())
}

fn add(ctx: &Context, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let dims = a.shape().dims().to_vec();
    let mut out = ops::alloc(ctx, &dims)?;
    whisper_add(ctx, a, b, &mut out)?;
    Ok(out)
}

/// Greedy loop from an arbitrary prompt prefix (the `AsrRequest` path:
/// the policy layer owns the prefix contents). Requires `bind_encoder`
/// to have run. `max_total` caps the FULL sequence length (prompt +
/// generated + EOS). Returns the generated tokens ONLY (prompt excluded,
/// EOS included when produced) plus the stop reason.
///
/// `scratch` supplies the persistent decode buffers when the session is
/// enabled; `None` allocates them per call, exactly as the session-less
/// path does.
#[allow(clippy::too_many_arguments)]
pub fn greedy_from_prompt(
    ctx: &Context,
    weights: &mut Weights,
    decoder: &Decoder,
    caches: &mut [DecoderLayerCache],
    prompt: &[i32],
    max_total: usize,
    mut scratch: Option<&mut GenerationScratch>,
    mut ws: Option<&mut DecoderSpace>,
) -> Result<(Vec<i32>, crate::asr_trait::AsrStopReason)> {
    use crate::asr_trait::AsrStopReason;
    let prefix_len = prompt.len();
    if prefix_len == 0 {
        return Err(Error::Other(
            "greedy_from_prompt needs a non-empty prompt prefix".into(),
        ));
    }
    if prefix_len >= MAX_TOKENS {
        return Err(Error::Other(format!(
            "prompt prefix of {prefix_len} tokens leaves no decoder positions"
        )));
    }
    let cap = max_total.clamp(prefix_len + 1, MAX_TOKENS);
    let mut tokens: Vec<i32> = prompt.to_vec();
    // Session-less path: the original per-call allocations, in the original
    // order (`APXINF_WHISPER_SESSION=0` keeps this path bit-identical).
    let legacy = if scratch.is_none() {
        Some(LegacyBuffers {
            bias: suppress_bias(ctx, &[])?,
            begin_bias: suppress_bias(ctx, &BEGIN_SUPPRESS)?,
            index: ctx
                .allocate_output(Shape::new(vec![1]), DType::I32)
                .map_err(|e| Error::Other(format!("argmax alloc: {e}")))?,
        })
    } else {
        None
    };

    // Warm the self-attention cache with the first prefix_len-1 forced
    // tokens, fed one at a time (T=1) — the incremental numerics the
    // Stage 6 decoder parity test validated. Their logits are discarded:
    // forced tokens are inputs, not predictions. The loop's first step
    // then feeds the last prompt token at position prefix_len-1 and
    // predicts the first free token from its logits row.
    for i in 0..prefix_len - 1 {
        match (scratch.as_deref_mut(), ws.as_deref_mut()) {
            (Some(scratch), Some(space)) => {
                ids_to_device_into(ctx, &[tokens[i]], &scratch.ids)?;
                let _ = decoder.forward_into_ws(
                    ctx,
                    weights,
                    caches,
                    &scratch.ids,
                    i,
                    false,
                    &mut scratch.logits,
                    space,
                )?;
            }
            (Some(scratch), None) => {
                ids_to_device_into(ctx, &[tokens[i]], &scratch.ids)?;
                let _ = decoder.forward_into(
                    ctx,
                    weights,
                    caches,
                    &scratch.ids,
                    i,
                    &mut scratch.logits,
                )?;
            }
            (None, None) => {
                let ids = ids_to_device(ctx, &[tokens[i]])?;
                let _ = decoder.forward(ctx, weights, caches, &ids, i)?;
            }
            (None, Some(_)) => {
                return Err(Error::Other(
                    "decoder workspace requires the session scratch".into(),
                ))
            }
        }
    }

    match (scratch.as_deref_mut(), ws.as_deref_mut()) {
        // Device-side greedy: the argmax id feeds the next step straight
        // from device memory; the host observes it one step behind through a
        // pinned copy + event, so the stream is never drained per token.
        (Some(scratch), mut ws) => {
            let total_steps = cap - prefix_len;
            let mut stopped = false;
            for step in 0..total_steps {
                let pos = prefix_len - 1 + step;
                let begin = step == 0;
                if step == 0 {
                    ids_to_device_into(ctx, &[prompt[prefix_len - 1]], &scratch.ids)?;
                }
                let feed: &Tensor = if step == 0 {
                    &scratch.ids
                } else {
                    &scratch.index
                };
                match ws.as_deref_mut() {
                    Some(space) => {
                        let _ = decoder.forward_into_ws(
                            ctx,
                            weights,
                            caches,
                            feed,
                            pos,
                            false,
                            &mut scratch.logits,
                            space,
                        )?;
                    }
                    None => {
                        let _ = decoder.forward_into(
                            ctx,
                            weights,
                            caches,
                            feed,
                            pos,
                            &mut scratch.logits,
                        )?;
                    }
                }
                let b = if begin {
                    &scratch.begin_bias
                } else {
                    &scratch.bias
                };
                ops::add_into(ctx, &scratch.logits, b, &mut scratch.masked)?;
                whisper_argmax(ctx, &scratch.masked, &scratch.index)?;
                scratch
                    .pinned_ids
                    .copy_from_device_async(ctx, step * std::mem::size_of::<u32>(), &scratch.index)
                    .map_err(Error::Other)?;
                scratch.events[step % 2]
                    .record(ctx.stream())
                    .map_err(Error::Other)?;
                if step > 0 {
                    scratch.events[(step - 1) % 2]
                        .synchronize()
                        .map_err(Error::Other)?;
                    let id = scratch
                        .pinned_ids
                        .read_u32(step - 1)
                        .map_err(Error::Other)? as i32;
                    tokens.push(id);
                    if id == EOS {
                        stopped = true;
                        break;
                    }
                }
            }
            if !stopped && total_steps > 0 {
                scratch.events[(total_steps - 1) % 2]
                    .synchronize()
                    .map_err(Error::Other)?;
                let id = scratch
                    .pinned_ids
                    .read_u32(total_steps - 1)
                    .map_err(Error::Other)? as i32;
                tokens.push(id);
            }
        }
        (None, Some(_)) => {
            return Err(Error::Other(
                "decoder workspace requires the session scratch".into(),
            ))
        }
        (None, None) => {
            while tokens.len() < cap {
                // Feed the last token at its cache position; its logits row
                // predicts the next token.
                let pos = tokens.len() - 1;
                let begin = tokens.len() == prefix_len;
                let legacy = legacy
                    .as_ref()
                    .ok_or_else(|| Error::Other("generation buffers missing".into()))?;
                let ids = ids_to_device(ctx, &[tokens[pos]])?;
                let (_, logits) = decoder.forward(ctx, weights, caches, &ids, pos)?;
                let b = if begin {
                    &legacy.begin_bias
                } else {
                    &legacy.bias
                };
                let masked = add(ctx, &logits, b)?;
                whisper_argmax(ctx, &masked, &legacy.index)?;
                let id = id_to_host(ctx, &legacy.index)?;
                tokens.push(id);
                if id == EOS {
                    break;
                }
            }
        }
    }

    let stopped_by_eos = tokens.last() == Some(&EOS);
    let reason = if stopped_by_eos {
        AsrStopReason::Eos
    } else if cap < MAX_TOKENS {
        // The request's own max_new_tokens bound (prompt + max_new) was
        // the binding constraint.
        AsrStopReason::MaxTokens
    } else {
        // The decoder position limit (448) was the binding constraint.
        AsrStopReason::PositionCap
    };
    let generated: Vec<i32> = tokens[prefix_len..].to_vec();
    Ok((generated, reason))
}

/// Per-call buffers of the session-less path.
struct LegacyBuffers {
    bias: Tensor,
    begin_bias: Tensor,
    index: Tensor,
}

/// Greedy transcribe loop over the bound encoder memory. Requires
/// `bind_encoder` to have run. `max_len` caps the total sequence length
/// (prefix + generated + EOS); pass `MAX_TOKENS` (448) for the Whisper
/// contract. Returns the full sequence including the 4-token prefix and
/// the final EOS.
pub fn greedy_transcribe(
    ctx: &Context,
    weights: &mut Weights,
    decoder: &Decoder,
    caches: &mut [DecoderLayerCache],
    max_len: usize,
) -> Result<Vec<i32>> {
    let prompt = prefix();
    let (generated, _) = greedy_from_prompt(
        ctx,
        weights,
        decoder,
        caches,
        &prompt,
        max_len.min(MAX_TOKENS),
        None,
        None,
    )?;
    let mut tokens = prompt;
    tokens.extend(generated);
    Ok(tokens)
}
