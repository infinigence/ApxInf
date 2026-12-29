//! Pointwise activations, gathers, QKV splits with RoPE, and row copies.
//!
//! Semantics are cuda-new's (see `kernels/elementwise.hip`).

use std::ffi::c_void;
use std::sync::Arc;

use apxinf_core::{Error, Result, Tensor};

use super::{
    bf16_ptr, disjoint_outputs, int, long, optional_ptr, require_numel, rows_cols, same_shape, span,
};
use crate::ffi::{self, check};
use crate::runtime::{DcuBuffer, DcuContext};

/// Raw device bytes for inputs that are not BF16 tensors: RGB images (`u8`)
/// and token ids (`u32`). Allocated once at a fixed address and refilled
/// before each run, so a captured graph reads the new contents.
pub struct DcuDeviceBytes {
    ctx: Arc<DcuContext>,
    buffer: DcuBuffer,
    len: usize,
}

impl DcuDeviceBytes {
    pub fn new(ctx: &Arc<DcuContext>, len: usize) -> Result<Self> {
        ctx.bind()?;
        Ok(Self {
            ctx: Arc::clone(ctx),
            buffer: ctx.alloc(len.max(1))?,
            len,
        })
    }

    /// Copy `bytes` to the start of the buffer and wait for the copy, so the
    /// caller may reuse its host memory immediately.
    pub fn upload(&self, bytes: &[u8]) -> Result<()> {
        if bytes.len() > self.len {
            return Err(Error::DataLengthMismatch {
                expected: self.len,
                got: bytes.len(),
            });
        }
        self.ctx.bind()?;
        self.ctx.upload(self.buffer.ptr(), bytes)
    }

    /// Upload `u32` values (token ids) in native byte order.
    pub fn upload_u32(&self, values: &[u32]) -> Result<()> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        self.upload(&bytes)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(super) fn ptr(&self, ctx: &DcuContext) -> Result<*const c_void> {
        if self.ctx.device() != ctx.device() {
            return Err(Error::DeviceMismatch {
                expected: ctx.device(),
                got: self.ctx.device(),
            });
        }
        Ok(self.buffer.ptr().cast_const())
    }
}

/// Whether an embedding lookup multiplies each row by `sqrt(width)`.
///
/// pi05's Gemma table is scaled; GR00T's Qwen3-VL table is not
/// (cuda-new's `EmbeddingScale::None`). The two are numerically different
/// contracts, so the caller names the one it means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingScale {
    SqrtWidth,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    None,
    /// GELU, tanh approximation (`gelu_pytorch_tanh`).
    GeluTanh,
    Silu,
    Relu,
    /// GELU, exact error function -- Torch's default `nn.GELU()`.
    GeluErf,
}

/// Epilogue codes, mirroring `kEpilogue*` in `kernels/apxinf_dcu.hip`.
pub(crate) const EPILOGUE_NONE: i32 = 0;
pub(crate) const EPILOGUE_BIAS: i32 = 1;
pub(crate) const EPILOGUE_BIAS_GELU_TANH: i32 = 2;
pub(crate) const EPILOGUE_BIAS_RELU: i32 = 3;

impl Activation {
    /// The hipBLASLt epilogue that computes `bias` then this activation, or
    /// `None` when no epilogue does.
    /// GELU here is the tanh variant. Leave erf and SiLU unfused.
    pub(crate) fn epilogue(self) -> Option<i32> {
        match self {
            Self::None => Some(EPILOGUE_BIAS),
            Self::GeluTanh => Some(EPILOGUE_BIAS_GELU_TANH),
            Self::Relu => Some(EPILOGUE_BIAS_RELU),
            Self::Silu | Self::GeluErf => None,
        }
    }

    fn code(self) -> i32 {
        match self {
            Self::None => 0,
            Self::GeluTanh => 1,
            Self::Silu => 2,
            Self::Relu => 3,
            Self::GeluErf => 4,
        }
    }
}

/// `out = activation(x + bias)`, the bias per column and optional.
pub fn bias_activation(
    ctx: &DcuContext,
    x: &Tensor,
    bias: Option<&Tensor>,
    activation: Activation,
    out: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(x)?;
    same_shape(x, out)?;
    let pb = optional_ptr(ctx, bias, cols)?;
    let (px, py) = (bf16_ptr(ctx, x)?, bf16_ptr(ctx, out)?);
    check("bias_activation", unsafe {
        ffi::apxinf_dcu_native_bias_activation(
            px,
            pb,
            py,
            long(rows)?,
            int(cols)?,
            activation.code(),
            ctx.stream(),
        )
    })
}

/// GeGLU over a packed `[rows, 2 * inner]` gate/up projection, gate half
/// first: `out[rows, inner] = gelu_tanh(gate) * up`.
pub fn geglu(ctx: &DcuContext, gate_up: &Tensor, out: &Tensor) -> Result<()> {
    let (rows, packed) = rows_cols(gate_up)?;
    let (out_rows, inner) = rows_cols(out)?;
    if packed != 2 * inner || out_rows != rows {
        return Err(Error::ShapeMismatch {
            expected: format!("[{rows}, {}] from [{rows}, {packed}]", packed / 2),
            got: out.shape().to_string(),
        });
    }
    let (pg, py) = (bf16_ptr(ctx, gate_up)?, bf16_ptr(ctx, out)?);
    check("geglu", unsafe {
        ffi::apxinf_dcu_native_geglu(pg, py, long(rows)?, int(inner)?, ctx.stream())
    })
}

/// One explicit-Euler flow step: `out = state + dt * velocity`.
pub fn euler_update(
    ctx: &DcuContext,
    state: &Tensor,
    velocity: &Tensor,
    dt: f32,
    out: &Tensor,
) -> Result<()> {
    same_shape(state, velocity)?;
    same_shape(state, out)?;
    let (ps, pv, py) = (
        bf16_ptr(ctx, state)?,
        bf16_ptr(ctx, velocity)?,
        bf16_ptr(ctx, out)?,
    );
    check("euler_update", unsafe {
        ffi::apxinf_dcu_native_euler_update(ps, pv, py, long(state.numel())?, dt, ctx.stream())
    })
}

/// Token-embedding lookup scaled by `sqrt(width)`: `out[t] = table[ids[t]] *
/// sqrt(width)` for the first `out.rows` ids in `ids` (`u32`, native order).
/// Ids outside the vocabulary produce zero rows.
pub fn embedding(
    ctx: &DcuContext,
    table: &Tensor,
    ids: &DcuDeviceBytes,
    scale: EmbeddingScale,
    out: &Tensor,
) -> Result<()> {
    let dims = table.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Contract(
            "apxinf-dcu embedding: table must be [vocab, width]",
        ));
    }
    let (vocab, width) = (dims[0], dims[1]);
    let (tokens, out_width) = rows_cols(out)?;
    if out_width != width {
        return Err(Error::ShapeMismatch {
            expected: format!("[tokens, {width}]"),
            got: out.shape().to_string(),
        });
    }
    let needed = tokens.checked_mul(4).ok_or(Error::Contract(
        "apxinf-dcu embedding: token count overflow",
    ))?;
    if ids.len() < needed {
        return Err(Error::DataLengthMismatch {
            expected: needed,
            got: ids.len(),
        });
    }
    let vocab = u32::try_from(vocab)
        .map_err(|_| Error::Contract("apxinf-dcu embedding: vocabulary exceeds u32"))?;
    let (pt, py) = (bf16_ptr(ctx, table)?, bf16_ptr(ctx, out)?);
    disjoint_outputs(&[span(py, 0, out.numel())], &[span(pt, 0, table.numel())])?;
    check("embedding", unsafe {
        ffi::apxinf_dcu_native_embedding(
            pt,
            ids.ptr(ctx)?,
            py,
            int(tokens)?,
            int(width)?,
            vocab,
            i32::from(scale == EmbeddingScale::SqrtWidth),
            ctx.stream(),
        )
    })
}

/// `out = silu(gate) * up`, elementwise over equally shaped operands.
///
/// GR00T's SwiGLU MLP keeps the two projections apart; [`geglu`] is the packed
/// `gate_up` form pi05 uses.
pub fn silu_mul(ctx: &DcuContext, gate: &Tensor, up: &Tensor, out: &Tensor) -> Result<()> {
    same_shape(gate, up)?;
    same_shape(gate, out)?;
    let (pg, pu, py) = (
        bf16_ptr(ctx, gate)?,
        bf16_ptr(ctx, up)?,
        bf16_ptr(ctx, out)?,
    );
    check("silu_mul", unsafe {
        ffi::apxinf_dcu_native_silu_mul(pg, pu, py, long(gate.numel())?, ctx.stream())
    })
}

/// Vision patch-embedding epilogue: `out = projection + position (+ bias)`,
/// where `position` is `[tokens_per_view, cols]` and repeats across views.
pub fn add_position(
    ctx: &DcuContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    position: &Tensor,
    tokens_per_view: usize,
    out: &Tensor,
) -> Result<()> {
    let (rows, cols) = rows_cols(projection)?;
    same_shape(projection, out)?;
    require_numel(position, tokens_per_view * cols, || {
        format!("[{tokens_per_view}, {cols}]")
    })?;
    if tokens_per_view == 0 || !rows.is_multiple_of(tokens_per_view) {
        return Err(Error::Contract(
            "apxinf-dcu add_position: rows are not whole views",
        ));
    }
    let pb = optional_ptr(ctx, bias, cols)?;
    let (pp, ppos, py) = (
        bf16_ptr(ctx, projection)?,
        bf16_ptr(ctx, position)?,
        bf16_ptr(ctx, out)?,
    );
    check("add_position", unsafe {
        ffi::apxinf_dcu_native_add_position(
            pp,
            pb,
            ppos,
            py,
            long(rows)?,
            int(cols)?,
            int(tokens_per_view)?,
            ctx.stream(),
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageLayout {
    Nhwc,
    Nchw,
}

/// Cut `views` square RGB `u8` images into flattened patches
/// `[views * (image_size / patch_size)², 3 * patch_size²]`, channel-major
/// within a patch, mapping `[0, 255]` to `[-1, 1]`.
pub fn rgb_to_patches(
    ctx: &DcuContext,
    images: &DcuDeviceBytes,
    layout: ImageLayout,
    views: usize,
    image_size: usize,
    patch_size: usize,
    out: &Tensor,
) -> Result<()> {
    if patch_size == 0 || !image_size.is_multiple_of(patch_size) {
        return Err(Error::Contract(
            "apxinf-dcu rgb_to_patches: image is not whole patches",
        ));
    }
    let image_bytes = views * image_size * image_size * 3;
    if images.len() < image_bytes {
        return Err(Error::DataLengthMismatch {
            expected: image_bytes,
            got: images.len(),
        });
    }
    let per_view = (image_size / patch_size).pow(2);
    let width = 3 * patch_size * patch_size;
    require_numel(out, views * per_view * width, || {
        format!("[{}, {width}]", views * per_view)
    })?;
    let py = bf16_ptr(ctx, out)?;
    check("rgb_to_patches", unsafe {
        ffi::apxinf_dcu_native_rgb_to_patches(
            images.ptr(ctx)?,
            py,
            int(views)?,
            int(image_size)?,
            int(patch_size)?,
            (layout == ImageLayout::Nhwc) as i32,
            ctx.stream(),
        )
    })
}

/// Geometry of a packed `[tokens, (q_heads + 2 kv_heads) * head_dim]` QKV
/// projection and the RoPE applied to its Q and K.
#[derive(Clone, Copy, Debug)]
pub struct QkvRope {
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f32,
    /// Position of the first token.
    pub position_offset: usize,
}

/// Split a packed QKV projection, add the optional bias, apply half-split RoPE
/// (frequency `theta^(-pair / (head_dim / 2))`) to Q and K, and copy V.
///
/// `q` receives `[tokens, q_heads, head_dim]`. `k` and `v` are
/// `[rows, kv_heads, head_dim]` buffers — typically a KV cache — and token `t`
/// lands at row `kv_row_offset + t`.
#[allow(clippy::too_many_arguments)]
pub fn split_qkv_rope(
    ctx: &DcuContext,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    rope: &QkvRope,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    kv_row_offset: usize,
) -> Result<()> {
    let QkvRope {
        q_heads,
        kv_heads,
        head_dim,
        theta,
        position_offset,
    } = *rope;
    let (tokens, width) = rows_cols(qkv)?;
    if q_heads == 0 || kv_heads == 0 || head_dim == 0 || q_heads % kv_heads != 0 {
        return Err(Error::Contract(
            "apxinf-dcu split_qkv_rope: invalid head geometry",
        ));
    }
    let fused = kv_heads
        .checked_mul(2)
        .and_then(|kv| q_heads.checked_add(kv))
        .and_then(|h| h.checked_mul(head_dim))
        .ok_or(Error::Contract("apxinf-dcu split_qkv_rope: width overflow"))?;
    if width != fused || head_dim % 2 != 0 {
        return Err(Error::ShapeMismatch {
            expected: format!("[tokens, {fused}] with an even head_dim"),
            got: qkv.shape().to_string(),
        });
    }
    require_numel(q, tokens * q_heads * head_dim, || {
        format!("[{tokens}, {q_heads}, {head_dim}]")
    })?;
    let kv_row = kv_heads * head_dim;
    let end = kv_row_offset
        .checked_add(tokens)
        .ok_or(Error::Contract("apxinf-dcu split_qkv_rope: row overflow"))?;
    for cache in [k, v] {
        if !cache.numel().is_multiple_of(kv_row) || cache.numel() / kv_row < end {
            return Err(Error::ShapeMismatch {
                expected: format!("[>= {end}, {kv_heads}, {head_dim}]"),
                got: cache.shape().to_string(),
            });
        }
    }
    let pb = optional_ptr(ctx, bias, fused)?;
    let pqkv = bf16_ptr(ctx, qkv)?;
    let (pq, pk, pv) = (bf16_ptr(ctx, q)?, bf16_ptr(ctx, k)?, bf16_ptr(ctx, v)?);
    let offset = kv_row_offset * kv_row;
    disjoint_outputs(
        &[
            span(pq, 0, q.numel()),
            span(pk, offset, tokens * kv_row),
            span(pv, offset, tokens * kv_row),
        ],
        &[span(pqkv, 0, qkv.numel()), span(pb, 0, fused)],
    )?;
    check("split_qkv_rope", unsafe {
        ffi::apxinf_dcu_native_split_qkv_rope(
            pqkv,
            pb,
            pq,
            pk,
            pv,
            int(tokens)?,
            int(q_heads)?,
            int(kv_heads)?,
            int(head_dim)?,
            theta,
            int(position_offset)?,
            int(kv_row_offset)?,
            ctx.stream(),
        )
    })
}

/// Split a packed `[tokens, 3 * width]` projection into `q`, `k`, `v` of
/// `[tokens, width]` elements each, adding the optional bias; no rotation.
pub fn split_qkv_bias(
    ctx: &DcuContext,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> Result<()> {
    let (tokens, fused) = rows_cols(qkv)?;
    if fused % 3 != 0 {
        return Err(Error::Contract(
            "apxinf-dcu split_qkv_bias: width is not 3 * projection",
        ));
    }
    let width = fused / 3;
    for t in [q, k, v] {
        require_numel(t, tokens * width, || format!("{tokens} x {width} elements"))?;
    }
    let pb = optional_ptr(ctx, bias, fused)?;
    let pqkv = bf16_ptr(ctx, qkv)?;
    let (pq, pk, pv) = (bf16_ptr(ctx, q)?, bf16_ptr(ctx, k)?, bf16_ptr(ctx, v)?);
    disjoint_outputs(
        &[
            span(pq, 0, q.numel()),
            span(pk, 0, k.numel()),
            span(pv, 0, v.numel()),
        ],
        &[span(pqkv, 0, qkv.numel()), span(pb, 0, fused)],
    )?;
    check("split_qkv_bias", unsafe {
        ffi::apxinf_dcu_native_split_qkv_bias(
            pqkv,
            pb,
            pq,
            pk,
            pv,
            int(tokens)?,
            int(width)?,
            ctx.stream(),
        )
    })
}

/// Split a packed `[tokens, 3 * heads * head_dim]` projection into `q`, `k`
/// and `v` of `[tokens, heads, head_dim]` elements each, adding the optional
/// bias and rotating Q and K by (h, w) axial positions -- cuda-new's fused
/// vision `split_qkv_axial_rope`, one kernel.
///
/// `positions` holds `tokens * 2` `u32` values as `(h, w)` per token, the
/// layout [`super::apply_vision_2d`] reads. The first quarter of each head's
/// half-split pairs rotate by the height position, the rest by the width one.
/// The biased projection is rounded to BF16 before rotating, so the result is
/// bit-identical to [`split_qkv_bias`] followed by [`super::apply_vision_2d`]
/// on q and k -- which is the acceptance contract between the two forms.
#[allow(clippy::too_many_arguments)]
pub fn split_qkv_axial_rope(
    ctx: &DcuContext,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    positions: &DcuDeviceBytes,
    heads: usize,
    head_dim: usize,
    theta: f32,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> Result<()> {
    let (tokens, fused) = rows_cols(qkv)?;
    let width = heads
        .checked_mul(head_dim)
        .and_then(|w| w.checked_mul(3))
        .ok_or(Error::Contract(
            "apxinf-dcu split_qkv_axial_rope: width overflow",
        ))?;
    if fused != width {
        return Err(Error::ShapeMismatch {
            expected: format!("[tokens, {width}]"),
            got: qkv.shape().to_string(),
        });
    }
    // head_dim % 4 keeps the half-split pairs evenly divisible between the two
    // axes, which the per-axis frequency indexing assumes.
    if head_dim == 0 || head_dim % 4 != 0 {
        return Err(Error::Contract(
            "apxinf-dcu split_qkv_axial_rope: head_dim must be a non-zero multiple of 4",
        ));
    }
    let elements = tokens * heads * head_dim;
    for t in [q, k, v] {
        require_numel(t, elements, || format!("[{tokens}, {heads}, {head_dim}]"))?;
    }
    let needed = tokens
        .checked_mul(2)
        .and_then(|value| value.checked_mul(std::mem::size_of::<u32>()))
        .ok_or(Error::Contract(
            "apxinf-dcu split_qkv_axial_rope: position size overflow",
        ))?;
    if positions.len() < needed {
        return Err(Error::DataLengthMismatch {
            expected: needed,
            got: positions.len(),
        });
    }
    let pb = optional_ptr(ctx, bias, fused)?;
    let pqkv = bf16_ptr(ctx, qkv)?;
    let (pq, pk, pv) = (bf16_ptr(ctx, q)?, bf16_ptr(ctx, k)?, bf16_ptr(ctx, v)?);
    disjoint_outputs(
        &[
            span(pq, 0, q.numel()),
            span(pk, 0, k.numel()),
            span(pv, 0, v.numel()),
        ],
        &[span(pqkv, 0, qkv.numel()), span(pb, 0, fused)],
    )?;
    check("split_qkv_axial_rope", unsafe {
        ffi::apxinf_dcu_native_split_qkv_axial_rope(
            pqkv,
            pb,
            positions.ptr(ctx)?,
            pq,
            pk,
            pv,
            int(tokens)?,
            int(heads)?,
            int(head_dim)?,
            theta,
            ctx.stream(),
        )
    })
}

/// Copy all rows of `src` into `dst` starting at row `dst_row`; both are
/// `[.., cols]` with the same column count. Concatenation is two of these.
pub fn copy_rows(ctx: &DcuContext, src: &Tensor, dst: &Tensor, dst_row: usize) -> Result<()> {
    let (rows, cols) = rows_cols(src)?;
    let (dst_rows, dst_cols) = rows_cols(dst)?;
    if cols != dst_cols || src.dtype() != dst.dtype() || dst_row + rows > dst_rows {
        return Err(Error::ShapeMismatch {
            expected: format!("[>= {}, {cols}] {}", dst_row + rows, src.dtype()),
            got: format!("{} {}", dst.shape(), dst.dtype()),
        });
    }
    let element = src.dtype().size_in_bytes();
    let (ps, pd) = (ctx.ptr(src)?, ctx.ptr(dst)?);
    // SAFETY: `dst_row + rows <= dst_rows`, so the destination range lies
    // inside `dst`'s storage, which `ptr` checked covers its shape.
    let pd = unsafe { pd.cast::<u8>().add(dst_row * cols * element) };
    ctx.copy_on_device(pd.cast(), ps, rows * cols * element)
}

/// Copy `rows` rows of `src` starting at `src_row` into `dst` at `dst_row`.
///
/// The general form of [`copy_rows`]: a row slice (cuda-new's
/// `contiguous_rows`) is this with a source offset, and concatenation is two
/// calls at different destination offsets.
pub fn copy_row_range(
    ctx: &DcuContext,
    src: &Tensor,
    src_row: usize,
    rows: usize,
    dst: &Tensor,
    dst_row: usize,
) -> Result<()> {
    let (src_rows, cols) = rows_cols(src)?;
    let (dst_rows, dst_cols) = rows_cols(dst)?;
    if rows == 0
        || cols != dst_cols
        || src.dtype() != dst.dtype()
        || src_row + rows > src_rows
        || dst_row + rows > dst_rows
    {
        return Err(Error::ShapeMismatch {
            expected: format!(
                "{rows} rows of [{src_rows}, {cols}] from {src_row} into [{dst_rows}, {dst_cols}] at {dst_row}"
            ),
            got: format!("{} -> {}", src.shape(), dst.shape()),
        });
    }
    let element = src.dtype().size_in_bytes();
    let (ps, pd) = (ctx.ptr(src)?, ctx.ptr(dst)?);
    // SAFETY: both ranges were bounds-checked above against the shapes that
    // `ptr` already confirmed the storages cover.
    let ps = unsafe { ps.cast::<u8>().add(src_row * cols * element) };
    let pd = unsafe { pd.cast::<u8>().add(dst_row * cols * element) };
    ctx.copy_on_device(pd.cast(), ps.cast(), rows * cols * element)
}

/// A bounds-checked `u32` row-index table on the device, the HIP mirror of
/// cuda-new's `PreparedRowIndices`.
///
/// `gather_rows` and `scatter_rows` read whatever the device buffer holds, so
/// the values must be validated while they are still on the host: an
/// out-of-range gather reads garbage, and an out-of-range scatter writes past
/// the destination into the next arena allocation. Both are caught in
/// [`Self::new`]; the row count and the bound travel with the buffer, so the
/// gather/scatter signatures cannot be satisfied with an unchecked
/// `DcuDeviceBytes`.
pub struct PreparedRowIndices {
    bytes: DcuDeviceBytes,
    row_count: usize,
    /// The matrix row count the indices were validated against. Gather and
    /// scatter re-check it against the tensor they are given, so an index
    /// table built for one token layout cannot be replayed against another.
    bound: usize,
    /// Whether the target rows are distinct. `scatter_rows` accumulates
    /// without atomics, so a repeated row races with itself; even the
    /// replacing scatter resolves duplicate writes by launch order rather
    /// than by intent.
    unique: bool,
}

impl PreparedRowIndices {
    /// Validate `rows` against `bound` and upload them to the device.
    pub fn new(ctx: &Arc<DcuContext>, rows: &[usize], bound: usize) -> Result<Self> {
        if rows.is_empty() {
            return Err(Error::Other(
                "apxinf-dcu row selection requires at least one row".into(),
            ));
        }
        let indices = rows
            .iter()
            .map(|&row| {
                if row >= bound {
                    return Err(Error::Other(format!(
                        "apxinf-dcu row index {row} is outside 0..{bound}"
                    )));
                }
                u32::try_from(row).map_err(|_| Error::Contract("row index exceeds u32"))
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = DcuDeviceBytes::new(ctx, indices.len() * std::mem::size_of::<u32>())?;
        bytes.upload_u32(&indices)?;
        let unique = rows.iter().collect::<std::collections::HashSet<_>>().len() == rows.len();
        Ok(Self {
            bytes,
            row_count: rows.len(),
            bound,
            unique,
        })
    }

    fn validate(&self, matrix_rows: usize, operation: &str) -> Result<()> {
        if self.bound != matrix_rows {
            return Err(Error::Other(format!(
                "{operation}: indices were validated against 0..{}, but the matrix has \
                 {matrix_rows} rows",
                self.bound
            )));
        }
        Ok(())
    }

    /// How many rows the table selects. `out`/`source` must match this.
    pub fn row_count(&self) -> usize {
        self.row_count
    }
}

/// Gather whole rows of `input` named by `indices` into `out`.
///
/// The indices are validated against `input`'s row count when the table is
/// built ([`PreparedRowIndices::new`]) and re-checked here, as cuda-new's
/// `prepare_row_indices` does.
pub fn gather_rows(
    ctx: &DcuContext,
    input: &Tensor,
    indices: &PreparedRowIndices,
    out: &Tensor,
) -> Result<()> {
    let (input_rows, cols) = rows_cols(input)?;
    let (rows, out_cols) = rows_cols(out)?;
    if cols != out_cols {
        return Err(Error::ShapeMismatch {
            expected: format!("[rows, {cols}]"),
            got: out.shape().to_string(),
        });
    }
    indices.validate(input_rows, "apxinf-dcu gather_rows")?;
    if rows != indices.row_count {
        return Err(Error::DataLengthMismatch {
            expected: indices.row_count,
            got: rows,
        });
    }
    if rows > input_rows {
        return Err(Error::Other(format!(
            "apxinf-dcu gather_rows: {rows} rows requested from {input_rows}"
        )));
    }
    let (pi, py) = (bf16_ptr(ctx, input)?, bf16_ptr(ctx, out)?);
    check("gather_rows", unsafe {
        ffi::apxinf_dcu_native_gather_rows(
            pi.cast_const(),
            indices.bytes.ptr(ctx)?,
            py,
            int(rows)?,
            int(cols)?,
            ctx.stream(),
        )
    })
}

/// Scatter the rows of `source` into the rows of `destination` named by
/// `indices`, replacing them or adding to them.
///
/// The indices are validated against `destination`'s row count when the table
/// is built and re-checked here, and must be distinct: accumulation reads and
/// writes each target row once, without atomics, which is what cuda-new's
/// permutation scatter relies on.
pub fn scatter_rows(
    ctx: &DcuContext,
    destination: &Tensor,
    indices: &PreparedRowIndices,
    source: &Tensor,
    add: bool,
) -> Result<()> {
    let (destination_rows, cols) = rows_cols(destination)?;
    let (rows, source_cols) = rows_cols(source)?;
    if cols != source_cols {
        return Err(Error::ShapeMismatch {
            expected: format!("[rows, {cols}]"),
            got: source.shape().to_string(),
        });
    }
    indices.validate(destination_rows, "apxinf-dcu scatter_rows")?;
    if !indices.unique {
        return Err(Error::Other(
            "apxinf-dcu scatter_rows: destination rows must be distinct".into(),
        ));
    }
    if rows != indices.row_count {
        return Err(Error::DataLengthMismatch {
            expected: indices.row_count,
            got: rows,
        });
    }
    if rows > destination_rows {
        return Err(Error::Other(format!(
            "apxinf-dcu scatter_rows: {rows} rows into {destination_rows}"
        )));
    }
    let (pd, ps) = (bf16_ptr(ctx, destination)?, bf16_ptr(ctx, source)?);
    check("scatter_rows", unsafe {
        ffi::apxinf_dcu_native_scatter_rows(
            pd,
            indices.bytes.ptr(ctx)?,
            ps.cast_const(),
            int(rows)?,
            int(cols)?,
            i32::from(add),
            ctx.stream(),
        )
    })
}

/// Copy `src` into the column window of `dst` starting at `dst_col`.
///
/// Column concatenation is one call per source, the way [`copy_rows`]
/// composes into row concatenation.
pub fn copy_columns(ctx: &DcuContext, src: &Tensor, dst: &Tensor, dst_col: usize) -> Result<()> {
    let (rows, src_cols) = rows_cols(src)?;
    let (dst_rows, dst_cols) = rows_cols(dst)?;
    if rows != dst_rows || dst_col + src_cols > dst_cols {
        return Err(Error::ShapeMismatch {
            expected: format!("[{rows}, >= {}]", dst_col + src_cols),
            got: dst.shape().to_string(),
        });
    }
    let (ps, pd) = (bf16_ptr(ctx, src)?, bf16_ptr(ctx, dst)?);
    check("copy_columns", unsafe {
        ffi::apxinf_dcu_native_copy_columns(
            ps.cast_const(),
            pd,
            int(rows)?,
            int(src_cols)?,
            int(dst_cols)?,
            int(dst_col)?,
            ctx.stream(),
        )
    })
}
