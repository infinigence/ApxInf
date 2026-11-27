//! MolmoAct2 BF16 dataflow on HIP: vision tower → adapter → text backbone →
//! flow-matching action expert.
//!
//! Every activation comes from the caller's [`HipArena`] in a fixed order, so a
//! plan allocates the same addresses on every run and the forward can be
//! recorded as one graph. Nothing synchronizes until the caller reads a result.
//!
//! ```text
//! patches ──▶ ViT (25 blocks) ──┬─▶ stacked ─▶ pooling ─▶ projector ─▶ image tokens
//! prompt ──▶ embed + scatter ───┴─▶ text prefill (36 layers) ─▶ per-layer K/V
//!                                                                  │
//! noise ─────────────────▶ flow steps (36 action blocks × steps) ◀──┘
//! ```
//!
//! Four details are decided at load time or plan time rather than per
//! inference, each because the checkpoint's layout differs from what the
//! kernels consume:
//!
//! * the text MLP's fused `ff_proj` arrives as `[up | gate]` and is split, so
//!   `silu_mul` sees two tensors instead of a packed one that has no kernel;
//! * the text `att_proj` stays fused: one qkv GEMM, and the q/k/v column
//!   sections are strided views — `rms_norm_apply_mrope_qk` and attention
//!   read them with the packed row stride, so no split kernel runs. The ViT's
//!   `qkv` is the same shape of win: one GEMM and `attention_qkv_packed`
//!   reads the sections in place. The action `qkv` is still split into dense
//!   q/k/v at load time (the action path projects q, k and v from separate
//!   GEMMs with biases);
//! * the modulation projections are emitted as `(shift, scale, gate)` and are
//!   permuted at load into `(scale, shift, gate)`, the layout the adaptive norm
//!   and the gate read expect — and each sublayer reads its pair by offset out
//!   of the single `[9 * width]` row rather than copying it;
//! * the action expert's norms carry no affine weights in the checkpoint, so
//!   they run with an all-ones scale that the model holds as a constant.

use std::sync::Arc;

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_hip::native::{self, AttentionGeometry, HipArena, HipDeviceBytes, PreparedRowIndices};
use apxinf_hip::HipContext;
use half::bf16;

use super::super::config::Config;
use super::super::weights::HipMolmoAct2Weights;

/// One layer's K and V as the action expert consumes them.
pub struct LayerKv {
    pub key: Tensor,
    pub value: Tensor,
}

/// The text backbone's output: one K/V pair per layer, plus the final norm's
/// output. The norm is the seam between the text stack and the action expert,
/// so the accuracy gate can localize a mismatch to one side or the other.
pub struct Prefill {
    pub kv: Vec<LayerKv>,
    pub final_norm: Tensor,
}

/// The action expert's per-plan context: one projected K/V pair per text layer.
pub struct ActionContext {
    pub kv: Vec<LayerKv>,
}

pub struct HipMolmoAct2Model {
    ctx: Arc<HipContext>,
    config: Arc<Config>,
    weights: HipMolmoAct2Weights,
    /// `[image_tokens * pool_side²]` patch indices and one byte of validity per
    /// slot. Both depend on the patch grid alone, so they are built once.
    pooling_indices: PreparedRowIndices,
    pooling_valid: HipDeviceBytes,
    /// All-ones scale vectors, one per width the activation-free norms need.
    /// Held here rather than in a plan's arena because they never change and
    /// the arena hands back uninitialized memory.
    ones: Ones,
}

/// An all-ones BF16 row per width.
struct Ones {
    vision: Tensor,
    text: Tensor,
    action: Tensor,
    action_head: Tensor,
}

impl HipMolmoAct2Model {
    pub fn new(
        ctx: Arc<HipContext>,
        config: Arc<Config>,
        weights: HipMolmoAct2Weights,
    ) -> Result<Self> {
        let (pooling_indices, pooling_valid) = build_pooling_table(&ctx, &config)?;
        let a = &config.action;
        let ones = Ones {
            vision: ones_row(&ctx, config.vit.hidden_size)?,
            text: ones_row(&ctx, config.text.hidden_size)?,
            action: ones_row(&ctx, a.hidden_size)?,
            action_head: ones_row(&ctx, a.head_dim)?,
        };
        Ok(Self {
            ctx,
            config,
            weights,
            pooling_indices,
            pooling_valid,
            ones,
        })
    }

    /// The device weight tree, for diagnostics that need one projection.
    pub fn weights_ref(&self) -> &HipMolmoAct2Weights {
        &self.weights
    }

    pub fn config(&self) -> &Arc<Config> {
        &self.config
    }

    pub fn context(&self) -> &Arc<HipContext> {
        &self.ctx
    }

    /// Arena bytes for a plan over `token_count` prompt tokens.
    ///
    /// `HipArena` is a bump allocator: it never reuses a freed slot, and
    /// `reset` only rewinds to the start. So the capacity has to cover the
    /// **sum of every intermediate the forward allocates**, not the peak live
    /// set — computing it from the widest live stage instead undercounts by
    /// roughly an order of magnitude and fails partway through the tower.
    ///
    /// The terms below follow the allocation order of [`Self::encode_vision`],
    /// [`Self::text_prefill`], [`Self::prepare_context`] and [`Self::flow`].
    pub fn arena_bytes(config: &Config, token_count: usize) -> usize {
        let v = &config.vit;
        let a = &config.adapter;
        let t = &config.text;
        let act = &config.action;
        let patches = config.total_patches();
        let steps = config.num_flow_steps;
        let horizon = config.action_horizon;

        // Tower: patch projection, position add and the block-0 norm, then per
        // block qkv + attended + projected + after_attention + ffn_normed +
        // narrowed + next_hidden + next_normed + wide. The qkv GEMM output is
        // the projection (attention reads its column sections in place, so
        // there are no q/k/v copies), and each block's tail fuses the next
        // block's attention norm, which is what the hoisted head norm and the
        // fused tails trade away.
        let tower = patches * (3 * v.hidden_size)
            + patches * (10 * v.hidden_size + v.intermediate_size) * v.built_layers
            + patches * a.stacked_width();

        // Adapter: the gathered windows (three times: features, keys, values),
        // the pooled query, the three projections, the attention output, and
        // the SwiGLU pair.
        let pooled = config.image_tokens();
        let slots = a.pool_side * a.pool_side;
        let adapter = pooled * slots * a.stacked_width()   // gathered
            + pooled * a.stacked_width()                   // query
            + pooled * slots * a.hidden_size * 2           // keys, values
            + pooled * a.hidden_size * 2                   // q, attention output
            + pooled * a.hidden_size                       // projected
            + pooled * a.intermediate_size * 3             // gate, up, mixed
            + pooled * a.text_hidden_size; // projector out

        // Text layer: 5 x hidden (norms/residuals/hidden) + 3 x q_width
        // (q, rotated q, attention output) + 3 x kv_width (k, v, rotated key)
        // + 3 x intermediate (gate, up, mixed) + the fused qkv projection the
        // q/k/v sections are views of (2026-11-25: the split copies are gone,
        // so the qkv rows are live through attention instead of dead after a
        // split; net change: -q_width - 2*kv_width of separate buffers).
        let text = token_count
            * (5 * t.hidden_size
                + 4 * t.q_width()
                + 5 * t.kv_width()
                + 3 * t.intermediate_size)
            * t.num_layers;

        // The mRoPE angle table: token_count * head_dim F32, once per
        // prefill (not per layer — every layer reads the same table).
        let angle_table_bytes = token_count * t.head_dim * DType::F32.size_in_bytes();

        // Action context: the two raw batched projections plus the normalized
        // key (twice: width-wide and per-head) and value, per layer — the same
        // five tensors per layer the sequential path allocated; the batched
        // pointer table (under 2 KB) rides in the slack.
        let context = token_count * act.hidden_size * 4 * act.num_layers;

        // Flow: the masked start state, then per step per block the
        // normalization, q/k/v, rotated pair, both attention outputs, both
        // residuals, the MLP widening and the new hidden; plus the Euler
        // result, its masked copy, the final layer, and the one
        // cross-attention flash-decoding scratch (F32 elements: one stats
        // block of 258 per (chunk, head, row), 16 chunks at the context
        // length).
        let per_block = 8 * act.hidden_size + 3 * act.intermediate_size;
        let context_len = token_count;
        let cross_chunks = (context_len + 31) / 32;
        let cross_scratch = cross_chunks * act.num_heads * horizon * 258;
        let flow = horizon * config.action_dim
            + horizon
                * (per_block * act.num_layers + 3 * act.hidden_size + config.action_dim)
                * steps
            + horizon * act.hidden_size * 2
            + cross_scratch;

        // The modulation schedule lives in its own arena (see `prepare`); a
        // small allowance here covers the plan-time conditioning vectors.
        let elements = tower + adapter + text + context + flow + angle_table_bytes / 2;
        // The formula tracks the allocation order closely but not exactly: a
        // few per-step temporaries sit outside the terms above. 64 MiB is the
        // measured slack against a real-geometry run (`molmoact2_hip_bench`
        // prints the peak), and it is a floor rather than a hidden multiplier
        // so an undercount large enough to matter still fails loudly.
        2 * elements + (256 << 20)
    }

    /// Vision tower + adapter: `[views · patches, 3·p²]` patches to
    /// `[image_tokens, text_width]` rows ready for the prompt.
    pub fn encode_vision(&self, arena: &HipArena, patches: &Tensor) -> Result<Tensor> {
        let c = &self.config;
        let v = &c.vit;
        let rows = c.total_patches();

        let mut hidden = arena.tensor(vec![rows, v.hidden_size], DType::BF16)?;
        native::gemm_bias_activation(
            &self.ctx,
            patches,
            &self.weights.patch_embedding.weight,
            self.weights.patch_embedding.bias.as_ref(),
            native::Activation::None,
            &hidden,
        )?;
        let positioned = arena.tensor(vec![rows, v.hidden_size], DType::BF16)?;
        // The patch grid is exactly the learned position table's size, so this
        // is the plain add the reference's `add_pos_emb` does when no
        // interpolation is needed.
        native::add_position(
            &self.ctx,
            &hidden,
            None,
            &self.weights.position_embedding,
            self.config.vit.patches_per_image(),
            &positioned,
        )?;
        hidden = positioned;

        let grid = AttentionGeometry {
            batch: c.num_views,
            q_tokens: v.patches_per_image(),
            q_heads: v.num_heads,
            kv_heads: v.num_heads,
            head_dim: v.head_dim,
            kv_tokens: v.patches_per_image(),
            causal_query_start: None,
        };
        // Only the two blocks the adapter concatenates are kept; the rest are
        // consumed by the next block in place.
        let mut kept: [Option<Tensor>; 2] = [None, None];

        // `normed` is produced by the previous iteration's fused tail (or the
        // head norm for block 0); each iteration consumes it and produces the
        // next pair. Its width is `hidden + QKV_ONES_PAD`: the qkv projection
        // carries its bias in the weight's first padded row, and the norm
        // kernels write the matching ones-row pad, so the GEMM's product
        // leaves already biased and the separate bias pass over
        // `[rows, 3 * hidden]` (31 µs per block, ~0.78 ms per forward) is
        // gone. The bias enters the GEMM's F32 accumulator directly -- one
        // rounding point instead of two, at most one BF16 ulp per element
        // off the separately-biased product, inside the acceptance gate.
        let qkv_width = {
            let dims = self.weights.vision_layers[0].qkv.weight.shape().dims();
            if dims.len() != 2 || dims[0] != v.hidden_size + native::QKV_ONES_PAD || dims[1] != 3 * v.hidden_size
            {
                return Err(Error::Contract(
                    "hip_molmoact2 vision qkv: the weights must be bias-folded to \
                     [hidden + QKV_ONES_PAD, 3 * hidden]",
                ));
            }
            if self.weights.vision_layers[0].qkv.bias.is_some() {
                return Err(Error::Contract(
                    "hip_molmoact2 vision qkv: the bias is folded into the weight; \
                     a separate bias would double-apply",
                ));
            }
            dims[0]
        };
        let mut normed = arena.tensor(vec![rows, qkv_width], DType::BF16)?;
        native::layer_norm_qkv(
            &self.ctx,
            &hidden,
            &self.weights.vision_layers[0].attention_norm.weight,
            &self.weights.vision_layers[0].attention_norm.bias,
            c.vit_layer_norm_eps,
            &normed,
        )?;
        for (index, block) in self.weights.vision_layers.iter().enumerate() {
            let qkv = arena.tensor(vec![rows, 3 * v.hidden_size], DType::BF16)?;
            native::gemm(&self.ctx, &normed, &block.qkv.weight, &qkv)?;
            // The tower has no RoPE and no QK norm, and attention writes a
            // fresh output, so the q/k/v column sections of the fused
            // projection are all this block ever needs: attention reads them
            // in place (the gr00t packed contract — same values, same order,
            // bit-identical). The product already carries the qkv bias: it
            // rides the GEMM's last k-slice off the ones-row pad in
            // `normed` (see the tower comment above).
            let attended = arena.tensor(vec![rows, v.hidden_size], DType::BF16)?;
            native::attention_qkv_packed(
                &self.ctx,
                &qkv,
                v.hidden_size,
                v.hidden_size,
                &grid,
                &attended,
            )?;
            let projected = arena.tensor(vec![rows, v.hidden_size], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &attended,
                &block.output.weight,
                block.output.bias.as_ref(),
                native::Activation::None,
                &projected,
            )?;
            // The tower's gates are the all-ones row (`gated_residual(ones)`),
            // so residual + projection is bit-identical to the unfused pair.
            // `projected` already carries the output bias (the GEMM's fused
            // epilogue), so the residual pass takes no bias of its own.
            let after_attention = arena.tensor(vec![rows, v.hidden_size], DType::BF16)?;
            let ffn_normed = arena.tensor(vec![rows, v.hidden_size], DType::BF16)?;
            native::bias_residual_layer_norm(
                &self.ctx,
                &projected,
                None,
                &hidden,
                &block.ffn_norm.weight,
                &block.ffn_norm.bias,
                c.vit_layer_norm_eps,
                &after_attention,
                &ffn_normed,
            )?;
            // A plain two-layer MLP: GELU, no gate.
            let wide = arena.tensor(vec![rows, v.intermediate_size], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &ffn_normed,
                &block.w1.weight,
                block.w1.bias.as_ref(),
                native::Activation::GeluTanh,
                &wide,
            )?;
            let narrowed = arena.tensor(vec![rows, v.hidden_size], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &wide,
                &block.w2.weight,
                block.w2.bias.as_ref(),
                native::Activation::None,
                &narrowed,
            )?;
            // MLP tail: residual add, then the NEXT block's attention norm is
            // folded in here (the loop's head norm consumed `hidden` from the
            // previous iteration's tail, which this fused call now provides).
            let mut next_hidden = arena.tensor(vec![rows, v.hidden_size], DType::BF16)?;
            let mut next_normed = arena.tensor(vec![rows, qkv_width], DType::BF16)?;
            let next_norm = self
                .weights
                .vision_layers
                .get(index + 1)
                .map(|b| (&b.attention_norm.weight, &b.attention_norm.bias));
            match next_norm {
                Some((nw, nb)) => {
                    // The qkv-fold form: `next_normed` carries the ones-row
                    // pad, so the next block's qkv GEMM reads a biased
                    // product without a bias pass.
                    native::bias_residual_layer_norm_qkv(
                        &self.ctx,
                        &narrowed,
                        None,
                        &after_attention,
                        nw,
                        nb,
                        c.vit_layer_norm_eps,
                        &next_hidden,
                        &next_normed,
                    )?;
                }
                None => {
                    native::gated_residual(
                        &self.ctx,
                        &after_attention,
                        &self.ones.vision,
                        &narrowed,
                        &next_hidden,
                    )?;
                }
            }
            (hidden, normed) = (next_hidden, next_normed);

            if let Some(slot) = c.adapter.feature_layers.iter().position(|&w| w == index) {
                kept[slot] = Some(hidden.clone());
            }
        }
        let (Some(first), Some(second)) = (kept[0].take(), kept[1].take()) else {
            return Err(Error::Other(
                "molmoact2 vision did not reach every block the adapter reads".into(),
            ));
        };

        // Concatenate in the order the adapter lists them — that order is what
        // the pooling projections were trained against, and it is not sorted.
        let stacked = arena.tensor(vec![rows, c.adapter.stacked_width()], DType::BF16)?;
        native::copy_columns(&self.ctx, &first, &stacked, 0)?;
        native::copy_columns(&self.ctx, &second, &stacked, c.adapter.vit_width())?;
        self.pool(arena, &stacked)
    }

    /// Pooling attention + projector: stacked per-patch features become one
    /// token per 2×2 window, in the text width.
    fn pool(&self, arena: &HipArena, stacked: &Tensor) -> Result<Tensor> {
        let c = &self.config;
        let a = &c.adapter;
        let slots = a.pool_side * a.pool_side;
        let tokens = c.image_tokens();

        let gathered = arena.tensor(vec![tokens * slots, a.stacked_width()], DType::BF16)?;
        native::gather_rows_repeating(&self.ctx, stacked, &self.pooling_indices, &gathered)?;
        let query = arena.tensor(vec![tokens, a.stacked_width()], DType::BF16)?;
        native::pooled_query(&self.ctx, &gathered, &self.pooling_valid, slots, &query)?;

        let q = arena.tensor(vec![tokens, a.hidden_size], DType::BF16)?;
        native::gemm_bias_activation(
            &self.ctx,
            &query,
            &self.weights.pooling_q.weight,
            self.weights.pooling_q.bias.as_ref(),
            native::Activation::None,
            &q,
        )?;
        let k = arena.tensor(vec![tokens * slots, a.hidden_size], DType::BF16)?;
        native::gemm_bias_activation(
            &self.ctx,
            &gathered,
            &self.weights.pooling_k.weight,
            self.weights.pooling_k.bias.as_ref(),
            native::Activation::None,
            &k,
        )?;
        let v = arena.tensor(vec![tokens * slots, a.hidden_size], DType::BF16)?;
        native::gemm_bias_activation(
            &self.ctx,
            &gathered,
            &self.weights.pooling_v.weight,
            self.weights.pooling_v.bias.as_ref(),
            native::Activation::None,
            &v,
        )?;

        // One query per pooled token over its own `slots` keys: the batch axis
        // is the pooled token, so windows never see each other's patches.
        let geometry = AttentionGeometry {
            batch: tokens,
            q_tokens: 1,
            q_heads: a.num_heads,
            kv_heads: a.num_heads,
            head_dim: a.head_dim,
            kv_tokens: slots,
            causal_query_start: None,
        };
        let attended = arena.tensor(vec![tokens, a.hidden_size], DType::BF16)?;
        native::attention_masked(
            &self.ctx,
            &q,
            &k,
            &v,
            &geometry,
            None,
            Some(&self.pooling_valid),
            &attended,
        )?;
        let projected = arena.tensor(vec![tokens, a.hidden_size], DType::BF16)?;
        native::gemm_bias_activation(
            &self.ctx,
            &attended,
            &self.weights.pooling_out.weight,
            self.weights.pooling_out.bias.as_ref(),
            native::Activation::None,
            &projected,
        )?;

        // SwiGLU projector. Its input is the adapter width, which is exactly
        // what the pooling attention just produced.
        let gate = arena.tensor(vec![tokens, a.intermediate_size], DType::BF16)?;
        native::gemm(&self.ctx, &projected, &self.weights.projector_w1.weight, &gate)?;
        let up = arena.tensor(vec![tokens, a.intermediate_size], DType::BF16)?;
        native::gemm(&self.ctx, &projected, &self.weights.projector_w3.weight, &up)?;
        let mixed = arena.tensor(vec![tokens, a.intermediate_size], DType::BF16)?;
        native::silu_mul(&self.ctx, &gate, &up, &mixed)?;
        let out = arena.tensor(vec![tokens, a.text_hidden_size], DType::BF16)?;
        native::gemm(&self.ctx, &mixed, &self.weights.projector_w2.weight, &out)?;
        Ok(out)
    }

    /// Text backbone prefill: embed the prompt, splice the image tokens in, and
    /// return one K/V pair per layer.
    ///
    /// `image_rows` are the prompt positions the pooled tokens occupy and
    /// `image_bitmap` marks every image position (including the `<|image|>`
    /// span's delimiters) for the query-type attention rule.
    #[allow(clippy::too_many_arguments)]
    pub fn text_prefill(
        &self,
        arena: &HipArena,
        token_ids: &HipDeviceBytes,
        image_tokens: &Tensor,
        image_rows: &PreparedRowIndices,
        image_bitmap: &HipDeviceBytes,
        positions: &HipDeviceBytes,
        token_count: usize,
    ) -> Result<Prefill> {
        let c = &self.config;
        let t = &c.text;
        let mut hidden = arena.tensor(vec![token_count, t.hidden_size], DType::BF16)?;
        native::embedding(
            &self.ctx,
            &self.weights.token_embedding,
            token_ids,
            native::EmbeddingScale::None,
            &hidden,
        )?;
        // The image positions carry the pooled features, not the marker's row.
        native::scatter_rows(&self.ctx, &hidden, image_rows, image_tokens, false)?;

        let geometry = AttentionGeometry {
            batch: 1,
            q_tokens: token_count,
            q_heads: t.num_heads,
            kv_heads: t.num_kv_heads,
            head_dim: t.head_dim,
            kv_tokens: token_count,
            causal_query_start: Some(0),
        };
        // The mRoPE rotation angles do not depend on the layer: one
        // sin/cos table (492 x 64 F32 pairs, 252 KB) built once serves all
        // 36 layers, replacing a software `sincosf` (~60-100 VALU
        // instructions, no hardware lowering) that the inline path paid per
        // element -- 157 us/layer against a ~45 us bandwidth floor
        // (2026-11-25). Bit-identical by construction: the table stores the
        // same F32 sincosf results.
        let angle_table =
            arena.tensor(vec![token_count * t.head_dim / 2, 2], DType::F32)?;
        native::mrope_sincos_table(
            &self.ctx,
            positions,
            token_count,
            t.head_dim,
            c.rope_theta,
            [t.head_dim / 2, 0, 0],
            &angle_table,
        )?;
        let mut kv = Vec::with_capacity(t.num_layers);
        // The per-layer attn norm rides on the previous layer's fused MLP
        // tail; block 0 (and the final `ln_f`) are the unfused entries.
        let mut normed = arena.tensor(vec![token_count, t.hidden_size], DType::BF16)?;
        native::rms_norm(
            &self.ctx,
            &hidden,
            &self.weights.text_layers[0].attn_norm,
            c.text_rms_eps,
            &normed,
        )?;
        let mut final_norm: Option<Tensor> = None;
        for (layer_index, layer) in self.weights.text_layers.iter().enumerate() {

            // One [token_count, hidden, q+2·kv] GEMM + split: the packed shape
            // holds the library rate (37.8 TF/s) where separate q/k/v pay a
            // 3.2-wave tail and 0.8-wave starvation (2026-11-25 profile).
            // The q/k/v column sections stay *views* of the GEMM output
            // (2026-11-25): `rms_norm_apply_mrope_qk` reads q and k with the
            // packed row stride, attention reads v as a strided k/v input,
            // and the split copy kernel (1.3 ms/fwd) is gone. The rotated
            // outputs stay dense, so the rest of the block is unchanged.
            let qkv = arena.tensor(
                vec![token_count, t.q_width() + 2 * t.kv_width()],
                DType::BF16,
            )?;
            native::gemm(&self.ctx, &normed, &layer.qkv.weight, &qkv)?;
            let fused = t.q_width() + 2 * t.kv_width();
            let q = column_view(&qkv, token_count, fused, 0, t.q_width())?;
            let k_raw = column_view(&qkv, token_count, fused, t.q_width(), t.kv_width())?;
            let value = column_view(&qkv, token_count, fused, t.q_width() + t.kv_width(), t.kv_width())?;

            // Qwen3 order: per-head RMSNorm over `head_dim`, then RoPE. The
            // section split puts every frequency pair on the sequence axis,
            // which is the reference's plain half-split rotation.
            // The kernel works in `[tokens * heads, head_dim]` rows: the norm
            // is per head, so the projections are viewed that way for the call
            // and back afterwards. Q and k are qkv column sections, so their
            // *input* row stride is the packed width; the rotated outputs are
            // dense.
            let q_rows = q.reshape(vec![token_count * t.num_heads, t.head_dim])?;
            let k_rows = k_raw.reshape(vec![token_count * t.num_kv_heads, t.head_dim])?;
            let q_rotated_rows =
                arena.tensor(vec![token_count * t.num_heads, t.head_dim], DType::BF16)?;
            let key_rows =
                arena.tensor(vec![token_count * t.num_kv_heads, t.head_dim], DType::BF16)?;
            // The table path serves the vec kernel's shapes; anything else
            // (a synthetic-checkpoint geometry) falls back to the inline
            // entry, which handles every head_dim.
            let qk_normed = if matches!(t.head_dim, 64 | 128 | 256) {
                native::rms_norm_apply_mrope_qk_table(
                    &self.ctx,
                    &q_rows,
                    &layer.q_norm,
                    &k_rows,
                    &layer.k_norm,
                    &angle_table,
                    t.num_heads,
                    t.num_kv_heads,
                    t.head_dim,
                    c.text_rms_eps,
                    [t.head_dim / 2, 0, 0],
                    fused,
                    fused,
                    &q_rotated_rows,
                    &key_rows,
                )
            } else {
                native::rms_norm_apply_mrope_qk(
                    &self.ctx,
                    &q_rows,
                    &layer.q_norm,
                    &k_rows,
                    &layer.k_norm,
                    positions,
                    t.num_heads,
                    t.num_kv_heads,
                    t.head_dim,
                    c.text_rms_eps,
                    c.rope_theta,
                    [t.head_dim / 2, 0, 0],
                    fused,
                    fused,
                    &q_rotated_rows,
                    &key_rows,
                )
            };
            qk_normed?;
            let q_rotated = q_rotated_rows.reshape(vec![token_count, t.q_width()])?;
            let key = key_rows.reshape(vec![token_count, t.kv_width()])?;

            let attended = arena.tensor(vec![token_count, t.q_width()], DType::BF16)?;
            // WMMA first (XGH4-style flash tiles, the mask applied between
            // QK and softmax): 2.1x the tiled bitmap kernel at this geometry.
            // The tiled kernel covers the geometries WMMA does not
            // (batch != 1, head_dim != 128, kv != q). `value` is a strided
            // qkv section, so its row stride rides along on both paths.
            if t.head_dim == 128
                && geometry.batch == 1
                && geometry.kv_tokens == geometry.q_tokens
            {
                native::attention_masked_wmma(
                    &self.ctx,
                    &q_rotated,
                    &key,
                    &value,
                    &geometry,
                    image_bitmap,
                    fused,
                    &attended,
                )?;
            } else {
            // Fallback for geometries WMMA does not serve: dense rotated q
            // and k, but the v section is strided, so it is materialized
            // once here. Dead for the real text stack (128/1/kv==q); the
            // synthetic-checkpoint tests exercise it.
            let dense_v = arena.tensor(vec![token_count, t.kv_width()], DType::BF16)?;
            native::copy_rows_strided(&self.ctx, &value, fused, &dense_v)?;
            native::attention_masked_tiled(
                &self.ctx,
                &q_rotated,
                &key,
                &dense_v,
                &geometry,
                Some(image_bitmap),
                None,
                &attended,
            )?;
            }
            let projected = arena.tensor(vec![token_count, t.hidden_size], DType::BF16)?;
            native::gemm(&self.ctx, &attended, &layer.attn_out.weight, &projected)?;
            // ones-gate residual + the ff RMS norm in one pass (bit-identical
            // to the pair: same single-rounding f32 add, same norm math).
            let after_attention = arena.tensor(vec![token_count, t.hidden_size], DType::BF16)?;
            let ffn_normed = arena.tensor(vec![token_count, t.hidden_size], DType::BF16)?;
            native::bias_residual_rms_norm(
                &self.ctx,
                &projected,
                None,
                &hidden,
                &layer.ff_norm,
                c.text_rms_eps,
                &after_attention,
                &ffn_normed,
            )?;
            let gate = arena.tensor(vec![token_count, t.intermediate_size], DType::BF16)?;
            native::gemm(&self.ctx, &ffn_normed, &layer.gate.weight, &gate)?;
            let up = arena.tensor(vec![token_count, t.intermediate_size], DType::BF16)?;
            native::gemm(&self.ctx, &ffn_normed, &layer.up.weight, &up)?;
            let mixed = arena.tensor(vec![token_count, t.intermediate_size], DType::BF16)?;
            native::silu_mul(&self.ctx, &gate, &up, &mixed)?;
            let narrowed = arena.tensor(vec![token_count, t.hidden_size], DType::BF16)?;
            native::gemm(&self.ctx, &mixed, &layer.ff_out.weight, &narrowed)?;
            // MLP tail residual + the NEXT layer's attn RMS norm folded in
            // (the loop head's `rms_norm` becomes the block-0-only entry;
            // `normed` below is produced by this tail in later iterations).
            // The LAST layer's tail folds `ln_f` instead (its normed output
            // becomes the prefill's `final_norm` directly).
            hidden = arena.tensor(vec![token_count, t.hidden_size], DType::BF16)?;
            let next_normed = arena.tensor(vec![token_count, t.hidden_size], DType::BF16)?;
            match self.weights.text_layers.get(layer_index + 1) {
                Some(next) => {
                    native::bias_residual_rms_norm(
                        &self.ctx,
                        &narrowed,
                        None,
                        &after_attention,
                        &next.attn_norm,
                        c.text_rms_eps,
                        &hidden,
                        &next_normed,
                    )?;
                    normed = next_normed;
                }
                None => {
                    // Last layer: fold the prefill's `ln_f` into the same
                    // fused tail; its normalized output IS the final_norm.
                    native::bias_residual_rms_norm(
                        &self.ctx,
                        &narrowed,
                        None,
                        &after_attention,
                        &self.weights.ln_f,
                        c.text_rms_eps,
                        &hidden,
                        &next_normed,
                    )?;
                    final_norm = Some(next_normed);
                }
            }

            // `key` is the dense rotated tensor; `value` is still a strided
            // qkv section, and `prepare_context` projects it with a GEMM that
            // reads a dense layout — so it is materialized here once (one
            // 492x1024 pass). This copy is the only traffic the split-kill
            // could not remove; the q/k/mrope and attention reads all take
            // the strided path.
            let dense_value = arena.tensor(vec![token_count, t.kv_width()], DType::BF16)?;
            native::copy_rows_strided(&self.ctx, &value, fused, &dense_value)?;
            kv.push(LayerKv { key, value: dense_value });
        }

        // The last iteration's tail left `hidden` with the ones-gate residual;
        // its norm partner IS `final_norm` when the fused tail ran, and is
        // filled by the None arm with ln_f below when it did not.
        let final_norm = match final_norm {
            Some(f) => f,
            None => {
                let f = arena.tensor(vec![token_count, t.hidden_size], DType::BF16)?;
                native::rms_norm(&self.ctx, &hidden, &self.weights.ln_f, c.text_rms_eps, &f)?;
                f
            }
        };
        Ok(Prefill { kv, final_norm })
    }

    /// Project the text K/V into the action expert's context: one shared
    /// `context_width → width` projection per side, applied to every layer, then
    /// the reference's affine-free RMS norms.
    ///
    /// The 72 per-layer projections (36 keys through `context_k`, 36 values
    /// through `context_v`) are independent same-shape products, so they run as
    /// ONE `hipblasGemmBatchedEx` launch (2026-11-25): the single-GEMM path
    /// paid 72 launches and 72 starvation-sized grids (6 CTAs each) for
    /// shapes the library's splitK8 tactic served at 82.5 GB/s; batched, the
    /// grid is 72x the single shape's and the launch tax is one.
    pub fn prepare_context(
        &self,
        arena: &HipArena,
        kv: &[LayerKv],
        token_count: usize,
    ) -> Result<ActionContext> {
        let c = &self.config;
        let a = &c.action;
        // Raw projections: 2 per layer, allocated consecutively so the batched
        // output lives in one arena region (not required, but tidy).
        let mut raw = Vec::with_capacity(kv.len() * 2);
        for _ in 0..kv.len() * 2 {
            raw.push(arena.tensor(vec![token_count, a.hidden_size], DType::BF16)?);
        }
        // The pointer table the batched entry uploads (i8 bytes; kept alive by
        // the arena until the launch retires).
        let table_bytes = 3 * kv.len() * 2 * std::mem::size_of::<usize>();
        let table = arena.tensor(vec![table_bytes], DType::I8)?;
        let (mut a_list, mut b_list, mut c_list) = (
            Vec::with_capacity(kv.len() * 2),
            Vec::with_capacity(kv.len() * 2),
            Vec::with_capacity(kv.len() * 2),
        );
        for (layer, pair) in kv.iter().zip(raw.chunks(2)) {
            a_list.push(&layer.key);
            b_list.push(&self.weights.action.context_k.weight);
            c_list.push(&pair[0]);
            a_list.push(&layer.value);
            b_list.push(&self.weights.action.context_v.weight);
            c_list.push(&pair[1]);
        }
        native::gemm_batched(
            &self.ctx,
            token_count,
            a.context_width,
            a.hidden_size,
            &a_list,
            &b_list,
            &c_list,
            &table,
        )?;

        // The norms over the projections, per layer. The key's pair —
        // `context_norm` over the full width, then the cross-attention key
        // norm per head — is pure RMS twice in the checkpoint, so it runs as
        // ONE fused kernel (`rms_norm_per_head`, bit-identical to the two
        // passes: same rounding points, same reduction trees): one read and
        // one write of the key and one launch per layer instead of two of
        // each. Applying the head norm only after the full-width one matches
        // the reference, which normalizes the projected key again per head;
        // missing either one leaves the expert's keys on the wrong scale,
        // which is invisible in the output's magnitude but fatal to the
        // match. The value keeps its single full-width `context_norm`.
        let mut projected = Vec::with_capacity(kv.len());
        for pair in raw.chunks(2) {
            let key = arena.tensor(vec![token_count, a.hidden_size], DType::BF16)?;
            native::rms_norm_per_head(
                &self.ctx,
                &pair[0],
                &self.ones.action,
                &self.ones.action_head,
                a.head_dim,
                c.action_rms_eps,
                &key,
            )?;

            let value = arena.tensor(vec![token_count, a.hidden_size], DType::BF16)?;
            native::rms_norm(&self.ctx, &pair[1], &self.ones.action, c.action_rms_eps, &value)?;
            projected.push(LayerKv { key, value });
        }
        Ok(ActionContext { kv: projected })
    }

    /// One flow step: the action expert's velocity for `state`.
    ///
    /// `modulation` is the step's conditioning projected through every block's
    /// modulation layer; the caller caches it per plan because it depends only
    /// on the flow schedule.
    pub fn flow_step(
        &self,
        arena: &HipArena,
        state: &Tensor,
        modulations: &[Tensor],
        final_modulation: &Tensor,
        context: &ActionContext,
        positions: &HipDeviceBytes,
        cross_scratch: &Tensor,
    ) -> Result<Tensor> {
        let c = &self.config;
        let a = &c.action;
        let horizon = c.action_horizon;
        let width = a.hidden_size;
        if modulations.len() != self.weights.action.blocks.len() {
            return Err(Error::Other(format!(
                "molmoact2 flow step got {} block modulations for {} blocks",
                modulations.len(),
                self.weights.action.blocks.len()
            )));
        }

        let mut hidden = arena.tensor(vec![horizon, width], DType::BF16)?;
        native::gemm_bias_activation(
            &self.ctx,
            state,
            &self.weights.action.action_embed.weight,
            self.weights.action.action_embed.bias.as_ref(),
            native::Activation::None,
            &hidden,
        )?;

        // `self_normed` (the self-attention qkv norm) rides on the PREVIOUS
        // block's fused MLP tail; block 0 is the unfused entry. `final_normed`
        // is the last block's fused tail folding the final (scale, shift).
        let mut self_normed: Option<Tensor> = None;
        let mut final_normed: Option<Tensor> = None;
        for (index, block) in self.weights.action.blocks.iter().enumerate() {
            let modulation = &modulations[index];
            // Reordered at load into three `(scale, shift, gate)` groups, in
            // self-attention, cross-attention, MLP order.
            let group = |slot: usize| slot * 3 * width;

            // Self-attention over the action chunk, causally masked.
            let normed = match self_normed.take() {
                Some(n) => n,
                None => {
                    let n = arena.tensor(vec![horizon, width], DType::BF16)?;
                    native::ada_rms_norm_at(
                        &self.ctx,
                        &hidden,
                        modulation,
                        group(0),
                        c.action_rms_eps,
                        &n,
                    )?;
                    n
                }
            };
            // One [horizon, 3·width] GEMM replaces the separate q/k/v
            // projections (all three consume `normed`): 152 GB/s against 59
            // for each 768-wide call — the wider tile fills the memory system
            // where the narrow one cannot (2026-11-26 profile), the same
            // measured law the text qkv and act gate_up fusions follow. The
            // q/k/v column sections stay *views* of the GEMM output: the
            // QK-norm+RoPE kernel reads q and k with the packed row stride,
            // the self-attention kernel reads v strided, and the rotated
            // outputs stay dense, so the rest of the block is unchanged.
            let fused = 3 * width;
            let qkv = arena.tensor(vec![horizon, fused], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &normed,
                &block.qkv.weight,
                block.qkv.bias.as_ref(),
                native::Activation::None,
                &qkv,
            )?;
            let q = column_view(&qkv, horizon, fused, 0, width)?;
            let k_raw = column_view(&qkv, horizon, fused, width, width)?;
            let value = column_view(&qkv, horizon, fused, 2 * width, width)?;
            // The expert's qk norms are pure RMS (no affine weights), then
            // RoPE at the action expert's own base.
            let q_rows = q.reshape(vec![horizon * a.num_heads, a.head_dim])?;
            let k_rows = k_raw.reshape(vec![horizon * a.num_heads, a.head_dim])?;
            let q_rotated_rows =
                arena.tensor(vec![horizon * a.num_heads, a.head_dim], DType::BF16)?;
            let key_rows = arena.tensor(vec![horizon * a.num_heads, a.head_dim], DType::BF16)?;
            // q and k are qkv column sections, so their *input* row stride is
            // the packed width; the rotated outputs are dense.
            native::rms_norm_apply_mrope_qk(
                &self.ctx,
                &q_rows,
                &self.ones.action_head,
                &k_rows,
                &self.ones.action_head,
                positions,
                a.num_heads,
                a.num_heads,
                a.head_dim,
                c.action_rms_eps,
                ACTION_ROPE_BASE,
                [a.head_dim / 2, 0, 0],
                fused,
                fused,
                &q_rotated_rows,
                &key_rows,
            )?;
            let q_rotated = q_rotated_rows.reshape(vec![horizon, width])?;
            let key = key_rows.reshape(vec![horizon, width])?;
            // The expert's self-attention is **not** causal
            // (`causal_attn: false`): the whole action chunk is one query set
            // that attends to every action token, so the flow step reads the
            // chunk as a whole rather than as a sequence.
            let self_geometry = AttentionGeometry {
                batch: 1,
                q_tokens: horizon,
                q_heads: a.num_heads,
                kv_heads: a.num_heads,
                head_dim: a.head_dim,
                kv_tokens: horizon,
                causal_query_start: None,
            };
            let attended = arena.tensor(vec![horizon, width], DType::BF16)?;
            // The small-square kernel holds the whole 10x10 problem in LDS
            // where CK's 64-row pipeline pays its full fill cost (7.8 us,
            // 26x roofline, 2026-11-25); `APXINF_HIP_ACT_SELF=ck` is the A/B
            // control and falls through to the selector route. `value` is a
            // strided qkv section, so its row stride rides along.
            let self_custom = native::act_self_attention(
                &self.ctx,
                &q_rotated,
                &key,
                &value,
                a.num_heads,
                a.head_dim,
                fused,
                &attended,
            );
            if self_custom.is_err() {
                // The dispatcher path needs a dense v: the strided section is
                // materialized once here. Dead for the real geometry (the
                // small-square kernel serves it); the A/B control and the
                // synthetic-checkpoint tests exercise this path.
                let dense_v = arena.tensor(vec![horizon, width], DType::BF16)?;
                native::copy_rows_strided(&self.ctx, &value, fused, &dense_v)?;
                let self_kernel =
                    native::attention_kernel(self.ctx.caps().base_arch(), &self_geometry);
                native::attention(
                    &self.ctx,
                    &q_rotated,
                    &key,
                    &dense_v,
                    &self_geometry,
                    self_kernel,
                    None,
                    &attended,
                )?;
            }
            let projected = arena.tensor(vec![horizon, width], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &attended,
                &block.self_out.weight,
                block.self_out.bias.as_ref(),
                native::Activation::None,
                &projected,
            )?;
            let mut residual = arena.tensor(vec![horizon, width], DType::BF16)?;
            // Self-out gated residual + the cross-q ada norm in ONE pass
            // (gr00t's DiT tail pattern): the gate is modulation group(0)'s
            // third slot, the norm style is group(1)'s (scale, shift) — the
            // exact pair the two separate kernels read. The style slices are
            // views at the group offsets so one fused call sees both.
            let cross_normed = arena.tensor(vec![horizon, width], DType::BF16)?;
            native::ada_gate_residual_rms_norm_at(
                &self.ctx,
                &projected,
                &hidden,
                modulation,
                group(0),
                modulation,
                group(1),
                c.action_rms_eps,
                &residual,
                &cross_normed,
            )?;

            // Cross-attention into this layer's text K/V, unmasked.
            let normed = cross_normed;
            let q_proj = arena.tensor(vec![horizon, width], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &normed,
                &block.cross_q.weight,
                block.cross_q.bias.as_ref(),
                native::Activation::None,
                &q_proj,
            )?;
            // The cross-attention query carries its own per-head RMS norm, the
            // same affine-free one the self-attention pair uses.
            let q_rows = q_proj.reshape(vec![horizon * a.num_heads, a.head_dim])?;
            let q_normed = arena.tensor(vec![horizon * a.num_heads, a.head_dim], DType::BF16)?;
            native::rms_norm(
                &self.ctx,
                &q_rows,
                &self.ones.action_head,
                c.action_rms_eps,
                &q_normed,
            )?;
            let q = q_normed.reshape(vec![horizon, width])?;
            let layer = &context.kv[index];
            let kv_tokens = layer.key.shape().dims()[0];
            let cross_geometry = AttentionGeometry {
                batch: 1,
                q_tokens: horizon,
                q_heads: a.num_heads,
                kv_heads: a.num_heads,
                head_dim: a.head_dim,
                kv_tokens,
                causal_query_start: None,
            };
            let attended = arena.tensor(vec![horizon, width], DType::BF16)?;
            // Block flash-decoding: the K/V pass is one read through the
            // MALL with 160 warps of occupancy where CK's 8-CTA dispatch
            // idles (30.9 µs, 2026-11-25); `APXINF_HIP_ACT_CROSS=ck` is the
            // A/B control and falls through to the selector route. The
            // scratch is allocated once per flow (the caller passes it) --
            // 0.6 MB reused across 360 block calls rather than 226 MB of
            // arena accumulation.
            let cross_custom = native::act_cross_attention(
                &self.ctx,
                &q,
                &layer.key,
                &layer.value,
                a.num_heads,
                a.head_dim,
                cross_scratch,
                &attended,
            );
            if cross_custom.is_err() {
                let cross_kernel =
                    native::attention_kernel(self.ctx.caps().base_arch(), &cross_geometry);
                native::attention(
                    &self.ctx,
                    &q,
                    &layer.key,
                    &layer.value,
                    &cross_geometry,
                    cross_kernel,
                    None,
                    &attended,
                )?;
            }
            let projected = arena.tensor(vec![horizon, width], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &attended,
                &block.cross_out.weight,
                block.cross_out.bias.as_ref(),
                native::Activation::None,
                &projected,
            )?;
            let after_cross = arena.tensor(vec![horizon, width], DType::BF16)?;
            // Cross-out gated residual (group(1)'s gate slot) + the MLP
            // ada norm (group(2)'s scale/shift) in one pass.
            let mlp_normed = arena.tensor(vec![horizon, width], DType::BF16)?;
            native::ada_gate_residual_rms_norm_at(
                &self.ctx,
                &projected,
                &residual,
                modulation,
                group(1),
                modulation,
                group(2),
                c.action_rms_eps,
                &after_cross,
                &mlp_normed,
            )?;
            residual = after_cross;

            // MLP.
            let normed = mlp_normed;
            // One [10, 768] x [768, 6144] GEMM replaces the separate gate and
            // up projections (both consume `normed`): 211 GB/s against 138 per
            // narrow half — the wider tile fills the memory system where the
            // narrow one cannot. The packed [gate | up] output feeds
            // packed_silu_mul directly.
            let packed = arena.tensor(vec![horizon, 2 * a.intermediate_size], DType::BF16)?;
            native::gemm(&self.ctx, &normed, &block.gate_up.weight, &packed)?;
            let mixed = arena.tensor(vec![horizon, a.intermediate_size], DType::BF16)?;
            native::packed_silu_mul(&self.ctx, &packed, &mixed)?;
            let narrowed = arena.tensor(vec![horizon, width], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &mixed,
                &block.down.weight,
                block.down.bias.as_ref(),
                native::Activation::None,
                &narrowed,
            )?;
            hidden = arena.tensor(vec![horizon, width], DType::BF16)?;
            // MLP tail: gated residual (group(2)'s gate slot) + the NEXT
            // block's self-attn ada norm (next group(0)) in one pass; the
            // LAST block folds the final layer's (scale, shift) pair instead.
            let next_modulation: Option<&Tensor> = modulations.get(index + 1);
            let next_normed = arena.tensor(vec![horizon, width], DType::BF16)?;
            match next_modulation {
                Some(next) => {
                    native::ada_gate_residual_rms_norm_at(
                        &self.ctx,
                        &narrowed,
                        &residual,
                        modulation,
                        group(2),
                        next,
                        group(0),
                        c.action_rms_eps,
                        &hidden,
                        &next_normed,
                    )?;
                    self_normed = Some(next_normed);
                }
                None => {
                    native::ada_gate_residual_rms_norm_at(
                        &self.ctx,
                        &narrowed,
                        &residual,
                        modulation,
                        group(2),
                        final_modulation,
                        0,
                        c.action_rms_eps,
                        &hidden,
                        &next_normed,
                    )?;
                    final_normed = Some(next_normed);
                }
            }

        }

        // Final layer head: the last block's fused tail produced `final_normed`
        // (the (scale, shift) pair's norm of the final hidden); the velocity
        // projection consumes it directly.
        let normed = match final_normed {
            Some(f) => f,
            None => {
                let f = arena.tensor(vec![horizon, width], DType::BF16)?;
                native::ada_rms_norm_at(
                    &self.ctx,
                    &hidden,
                    final_modulation,
                    0,
                    c.action_rms_eps,
                    &f,
                )?;
                f
            }
        };
        let velocity = arena.tensor(vec![horizon, c.action_dim], DType::BF16)?;
        native::gemm_bias_activation(
            &self.ctx,
            &normed,
            &self.weights.action.final_linear.weight,
            self.weights.action.final_linear.bias.as_ref(),
            native::Activation::None,
            &velocity,
        )?;
        Ok(velocity)
    }
}

impl HipMolmoAct2Model {
    /// The flow schedule's modulation for every step: one `[9 * width]` row per
    /// block plus the `[2 * width]` final-layer pair.
    ///
    /// These depend only on the step index, never on the request, so a plan
    /// computes them once. The reference caches them under the same key.
    pub fn prepare_modulations(
        &self,
        arena: &HipArena,
        steps: usize,
    ) -> Result<(Vec<Vec<Tensor>>, Vec<Tensor>)> {
        let c = &self.config;
        let a = &c.action;
        let mut per_step = Vec::with_capacity(steps);
        let mut finals = Vec::with_capacity(steps);
        for step in 0..steps {
            // The sinusoid is computed on the host in F32 and uploaded as
            // BF16, the dtype every operator here takes.
            let embedding: Vec<bf16> = c
                .time_embedding(step, steps)
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            let host = Tensor::from_bf16(vec![1, a.timestep_embed_dim], &embedding)?;
            let input = self.ctx.to_device(&host)?;
            // sinusoid -> Linear -> SiLU -> Linear, the reference's
            // `time_embed` stack.
            let first = arena.tensor(vec![1, a.hidden_size], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &input,
                &self.weights.action.time_first.weight,
                self.weights.action.time_first.bias.as_ref(),
                native::Activation::Silu,
                &first,
            )?;
            let conditioning = arena.tensor(vec![1, a.hidden_size], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &first,
                &self.weights.action.time_second.weight,
                self.weights.action.time_second.bias.as_ref(),
                native::Activation::None,
                &conditioning,
            )?;
            // `ActionExpertModulation` is `linear(silu(conditioning))`: the
            // activation sits on the conditioning, **before** the projection,
            // not on its output. Missing it leaves every block's scale/shift/
            // gate on the wrong values while their layout and ordering stay
            // correct, which is why the modulation looked right in the
            // chunk-mapping checks and still produced a wrong model.
            let activated = arena.tensor(vec![1, a.hidden_size], DType::BF16)?;
            native::bias_activation(
                &self.ctx,
                &conditioning,
                None,
                native::Activation::Silu,
                &activated,
            )?;
            let mut blocks = Vec::with_capacity(a.num_layers);
            for block in &self.weights.action.blocks {
                let row = arena.tensor(vec![1, 9 * a.hidden_size], DType::BF16)?;
                native::gemm_bias_activation(
                    &self.ctx,
                    &activated,
                    &block.modulation.weight,
                    block.modulation.bias.as_ref(),
                    native::Activation::None,
                    &row,
                )?;
                blocks.push(row);
            }
            let final_row = arena.tensor(vec![1, 2 * a.hidden_size], DType::BF16)?;
            native::gemm_bias_activation(
                &self.ctx,
                &activated,
                &self.weights.action.final_modulation.weight,
                self.weights.action.final_modulation.bias.as_ref(),
                native::Activation::None,
                &final_row,
            )?;
            per_step.push(blocks);
            finals.push(final_row);
        }
        Ok((per_step, finals))
    }

    /// Run the whole flow schedule from `state`, returning the action chunk.
    ///
    /// `modulations[step][block]` and `finals[step]` are the plan's cached
    /// schedule; `mask` zeroes the inactive action columns after every step.
    pub fn flow(
        &self,
        arena: &HipArena,
        state: &Tensor,
        steps: usize,
        modulations: &[Vec<Tensor>],
        finals: &[Tensor],
        context: &ActionContext,
        positions: &HipDeviceBytes,
        mask: Option<&HipDeviceBytes>,
    ) -> Result<Tensor> {
        if modulations.len() != steps || finals.len() != steps {
            return Err(Error::Other(format!(
                "molmoact2 flow got {} / {} modulation steps for {steps}",
                modulations.len(),
                finals.len()
            )));
        }
        // The reference steps `trajectory + dt * velocity` with `dt = 1/steps`,
        // and masks the initial trajectory as well as every update. Masking the
        // starting state here keeps the padded columns zero, which is what
        // makes re-masking the velocity unnecessary.
        let dt = 1.0 / steps as f32;
        // One cross-attention scratch for the whole flow: the block
        // flash-decoding pair reuses it for every (block, step) call.
        let cross_scratch = arena.tensor(
            vec![native::act_cross_scratch_elements(
                self.config.action_horizon,
                self.config.action.num_heads,
                context.kv[0].key.shape().dims()[0],
            )],
            DType::F32,
        )?;
        let mut trajectory = match mask {
            Some(mask) => {
                let masked = arena.tensor(state.shape().dims().to_vec(), DType::BF16)?;
                native::column_mask(&self.ctx, state, mask, &masked)?;
                masked
            }
            None => state.clone(),
        };
        for step in 0..steps {
            let velocity = self.flow_step(
                arena,
                &trajectory,
                &modulations[step],
                &finals[step],
                context,
                positions,
                &cross_scratch,
            )?;
            let advanced = arena.tensor(trajectory.shape().dims().to_vec(), DType::BF16)?;
            native::euler_update(&self.ctx, &trajectory, &velocity, dt, &advanced)?;
            trajectory = match mask {
                Some(mask) => {
                    let masked = arena.tensor(advanced.shape().dims().to_vec(), DType::BF16)?;
                    native::column_mask(&self.ctx, &advanced, mask, &masked)?;
                    masked
                }
                None => advanced,
            };
        }
        Ok(trajectory)
    }
}

/// The action expert's RoPE base (`ActionExpertRotaryEmbedding`'s default).
const ACTION_ROPE_BASE: f32 = 10_000.0;

fn ones_row(ctx: &HipContext, width: usize) -> Result<Tensor> {
    let values = vec![bf16::from_f32(1.0); width];
    let host = Tensor::from_bf16(vec![width], &values)?;
    ctx.to_device(&host)
}

/// A `[rows, width]` view of `column_offset..column_offset + width` columns of
/// a `[rows, fused]` packed tensor, without copying: the same device memory,
/// a handle whose extent is the viewed slice. Downstream `ctx.ptr` checks
/// pass because the slice's bytes are no larger than the view's extent, and
/// every kernel that consumes the view must be told the *packed* row stride
/// — `Tensor` itself still claims a dense `[rows, width]` layout.
///
/// SAFETY: the caller keeps `packed` alive for the view's lifetime (the arena
/// does here — the view is dropped before the next `arena.reset`).
fn column_view(packed: &Tensor, rows: usize, fused: usize, column_offset: usize, width: usize) -> Result<Tensor> {
    use apxinf_core::storage::{GpuStorageHandle, Storage};
    if rows * fused != packed.numel() {
        return Err(Error::ShapeMismatch {
            expected: format!("[{rows}, {fused}]"),
            got: packed.shape().to_string(),
        });
    }
    let device = packed.device();
    let Storage::Gpu { handle, .. } = packed.storage() else {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: apxinf_core::Device::Cpu,
        });
    };
    let element = DType::BF16.size_in_bytes();
    // SAFETY: `ptr + offset .. ptr + offset + rows*width` lies inside the
    // parent allocation, whose owner the cloned handle retains.
    let view_handle = unsafe {
        GpuStorageHandle::from_raw_parts(
            handle.ptr() + column_offset * element,
            rows * width * element,
            handle.owner().cloned(),
        )
    };
    // SAFETY: the slice holds exactly `rows * width` BF16 elements.
    Ok(unsafe {
        Tensor::from_raw_parts_unchecked(
            apxinf_core::Shape::new(vec![rows, width]),
            DType::BF16,
            device,
            Storage::Gpu {
                device,
                handle: view_handle,
            },
        )
    })
}

fn build_pooling_table(
    ctx: &Arc<HipContext>,
    config: &Config,
) -> Result<(PreparedRowIndices, HipDeviceBytes)> {
    let side = config.vit.patches_per_side;
    let pool = config.adapter.pool_side;
    let windows = config.pooled_side();
    let slots = pool * pool;
    let tokens = config.image_tokens();
    let mut indices = Vec::with_capacity(tokens * slots);
    let mut valid = Vec::with_capacity(tokens * slots);
    let patches_per_view = config.vit.patches_per_image();
    for view in 0..config.num_views {
        let view_base = view * patches_per_view;
        for wy in 0..windows {
            for wx in 0..windows {
                for dy in 0..pool {
                    for dx in 0..pool {
                        let (y, x) = (wy * pool + dy, wx * pool + dx);
                        if y < side && x < side {
                            // The stacked tensor holds every view's patches
                            // back to back, so the index is global.
                            indices.push(view_base + y * side + x);
                            valid.push(1u8);
                        } else {
                            // The reference pads the window and masks it out;
                            // index 0 keeps the gather in bounds, and the
                            // validity byte is what removes the slot.
                            indices.push(0);
                            valid.push(0u8);
                        }
                    }
                }
            }
        }
    }
    let table = PreparedRowIndices::new(ctx, &indices, config.total_patches())?;
    let bitmap = HipDeviceBytes::new(ctx, valid.len())?;
    bitmap.upload(&valid)?;
    Ok((table, bitmap))
}
