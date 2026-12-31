use apxinf_core::{storage::GpuStorageHandle, DType, Device, Error, Result, Storage, Tensor};

use crate::runtime::{
    acl_tensor::{acl_dtype, run_op, AclTensor},
    execution::AscendNewContext,
    ffi::aclnn,
};

fn device_ptr(ctx: &AscendNewContext, tensor: &Tensor) -> Result<usize> {
    let Storage::Gpu { handle, device } = tensor.storage() else {
        return Err(Error::Contract("slice needs device storage"));
    };
    let expected = Device::Npu(ctx.device_id());
    if *device != expected
        || tensor.device() != expected
        || handle.ptr() == 0
        || handle.len() < tensor.size_in_bytes()
    {
        return Err(Error::Contract("invalid slice storage"));
    }
    Ok(handle.ptr())
}

/// Borrow dense matrix rows for use by 910 operators.
///
/// When the allocation owner is unavailable or the view is unaligned, callers
/// can use a dense slice instead. A caller writing through the view must order
/// accesses on the bound stream and keep overlapping views out of its operands.
pub fn try_row_view(
    ctx: &AscendNewContext,
    input: &Tensor,
    start: usize,
    rows: usize,
) -> Result<Option<Tensor>> {
    try_row_view_with_dtype(ctx, input, start, rows, input.dtype())
}

/// Borrow I32 rows from an F32-sized backing buffer populated with raw ID bytes.
pub fn try_i32_row_view_of_f32(
    ctx: &AscendNewContext,
    input: &Tensor,
    start: usize,
    rows: usize,
) -> Result<Option<Tensor>> {
    if input.dtype() != DType::F32 {
        return Err(Error::Contract("I32 row view needs F32 backing storage"));
    }
    try_row_view_with_dtype(ctx, input, start, rows, DType::I32)
}

fn try_row_view_with_dtype(
    ctx: &AscendNewContext,
    input: &Tensor,
    start: usize,
    rows: usize,
    dtype: DType,
) -> Result<Option<Tensor>> {
    let &[capacity, cols] = input.shape().dims() else {
        return Err(Error::Contract("row view needs a matrix"));
    };
    if rows == 0 || cols == 0 || start.checked_add(rows).is_none_or(|end| end > capacity) {
        return Err(Error::Contract("invalid row view dimensions"));
    }
    let bytes_per_row = cols
        .checked_mul(input.dtype().size_in_bytes())
        .filter(|&bytes| capacity.checked_mul(bytes).is_some())
        .ok_or(Error::Contract("row view size overflow"))?;
    let ptr = device_ptr(ctx, input)?
        .checked_add(start * bytes_per_row)
        .ok_or(Error::Contract("row view offset overflow"))?;
    let bytes = rows * bytes_per_row;
    ptr.checked_add(bytes)
        .ok_or(Error::Contract("row view range overflow"))?;
    let Some(owner) = input.storage().as_gpu().and_then(GpuStorageHandle::owner) else {
        return Ok(None);
    };
    if ptr % 32 != 0 {
        return Ok(None);
    }
    let device = input.device();
    // The checked range lies inside the source, and the new handle retains its owner.
    // Both callers preserve the element width of the source.
    let view = unsafe {
        Tensor::from_raw_parts_unchecked(
            (rows, cols).into(),
            dtype,
            device,
            Storage::Gpu {
                handle: GpuStorageHandle::from_raw_parts(ptr, bytes, Some(owner.clone())),
                device,
            },
        )
    };
    Ok(Some(view))
}

/// Widen BF16 rows directly into a fresh F32 allocation after an F32 prefix.
/// Returns the widened rows and the full prefixed tensor as read-only operands.
pub fn try_widen_with_prefix(
    ctx: &AscendNewContext,
    input: &Tensor,
    prefix: &Tensor,
) -> Result<Option<(Tensor, Tensor)>> {
    let (&[rows, cols], &[prefix_rows, prefix_cols]) =
        (input.shape().dims(), prefix.shape().dims())
    else {
        return Err(Error::Contract("prefixed cast needs matrices"));
    };
    if input.dtype() != DType::BF16
        || prefix.dtype() != DType::F32
        || cols != prefix_cols
        || prefix.size_in_bytes() % 32 != 0
    {
        return Ok(None);
    }
    let padded_rows = prefix_rows
        .checked_add(rows)
        .ok_or(Error::Contract("prefixed cast row count overflow"))?;
    let padded = ctx.allocate_output((padded_rows, cols).into(), DType::F32)?;
    let Some(mut widened) = try_row_view(ctx, &padded, prefix_rows, rows)? else {
        return Ok(None);
    };
    // The prefix copy and cast initialize disjoint ranges on the same stream.
    super::super::aclnn_d2d_copy(
        device_ptr(ctx, &padded)?,
        device_ptr(ctx, prefix)?,
        prefix.numel(),
        DType::F32,
        ctx.raw_stream(),
    )?;
    super::cast(ctx, input, DType::F32, &mut widened)?;
    Ok(Some((widened, padded)))
}

/// Cast two dense FP32 matrices into adjacent columns of a new BF16 matrix.
/// Returns None before enqueuing any work when the column views are unaligned.
pub fn try_cast_bf16_column_pair(
    ctx: &AscendNewContext,
    left: &Tensor,
    right: &Tensor,
) -> Result<Option<Tensor>> {
    let (&[rows, left_cols], &[right_rows, right_cols]) =
        (left.shape().dims(), right.shape().dims())
    else {
        return Err(Error::Contract("column pair cast needs matrices"));
    };
    let out_cols = left_cols
        .checked_add(right_cols)
        .ok_or(Error::Contract("column pair width overflow"))?;
    let element_bytes = DType::BF16.size_in_bytes();
    let out_bytes = rows
        .checked_mul(out_cols)
        .and_then(|n| n.checked_mul(element_bytes))
        .ok_or(Error::Contract("column pair size overflow"))?;
    if rows == 0
        || left_cols == 0
        || right_cols == 0
        || rows != right_rows
        || left.dtype() != DType::F32
        || right.dtype() != DType::F32
    {
        return Err(Error::Contract("invalid column pair cast bindings"));
    }
    let alignment = 32 / element_bytes;
    if left_cols % alignment != 0
        || out_cols % alignment != 0
        || i64::try_from(out_bytes / element_bytes).is_err()
    {
        return Ok(None);
    }
    let left_ptr = device_ptr(ctx, left)?;
    let right_ptr = device_ptr(ctx, right)?;
    let out = ctx.allocate_output((rows, out_cols).into(), DType::BF16)?;
    let ptr = device_ptr(ctx, &out)?;
    ptr.checked_add(out_bytes)
        .ok_or(Error::Contract("column pair address overflow"))?;
    if ptr % 32 != 0 {
        return Ok(None);
    }
    let stride = [out_cols as i64, 1];
    // Describe each column region against the remaining storage after its
    // first element. The regions are disjoint and share the bound stream.
    let cast_columns = |src: &Tensor, src_ptr, offset, cols| {
        let input = AclTensor::from_device(src_ptr, src.shape(), DType::F32);
        let output = AclTensor::from_device_strided(
            ptr + offset * element_bytes,
            &[rows as i64, cols],
            &stride,
            DType::BF16,
            &[(out_bytes / element_bytes - offset) as i64],
            aclnn::aclFormat::ACL_FORMAT_ND,
        );
        if input.raw().is_null() || output.raw().is_null() {
            return Err(Error::Contract("invalid column pair cast descriptor"));
        }
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnCastGetWorkspaceSize(
                    input.raw(),
                    acl_dtype(DType::BF16),
                    output.raw(),
                    ws,
                    exec,
                )
            },
            |ws, bytes, exec, stream| unsafe { aclnn::aclnnCast(ws, bytes, exec, stream) },
            ctx.raw_stream(),
            "aclnnCast (column pair)",
        )
        .map_err(Error::Other)
    };
    cast_columns(left, left_ptr, 0, left_cols as i64)?;
    cast_columns(right, right_ptr, left_cols, right_cols as i64)?;
    Ok(Some(out))
}

/// Copy a contiguous interval along one dimension into a dense result.
pub fn slice(
    ctx: &AscendNewContext,
    input: &Tensor,
    axis: usize,
    start: usize,
    out: &mut Tensor,
) -> Result<()> {
    let source = input.shape().dims();
    let result = out.shape().dims();
    let end = result
        .get(axis)
        .and_then(|&size| start.checked_add(size))
        .ok_or(Error::Contract("invalid slice axis or end"))?;
    if input.dtype() != out.dtype()
        || source.len() != result.len()
        || source.get(axis).is_none_or(|&size| end > size)
        || source
            .iter()
            .zip(result)
            .enumerate()
            .any(|(dim, (a, b))| dim != axis && a != b)
        || end == start
    {
        return Err(Error::Contract("invalid slice bindings"));
    }
    let stream = ctx.raw_stream();
    let x = AclTensor::from_device(device_ptr(ctx, input)?, input.shape(), input.dtype());
    let y = AclTensor::from_device(device_ptr(ctx, out)?, out.shape(), out.dtype());
    run_op(
        |ws, exec| unsafe {
            aclnn::aclnnSliceGetWorkspaceSize(
                x.raw(),
                axis as i64,
                start as i64,
                end as i64,
                1,
                y.raw(),
                ws,
                exec,
            )
        },
        |ws, bytes, exec, stream| unsafe { aclnn::aclnnSlice(ws, bytes, exec, stream) },
        stream,
        "aclnnSlice",
    )
    .map_err(Error::Other)
}

/// Split a dense matrix into contiguous column groups in output order.
pub fn split_columns(
    ctx: &AscendNewContext,
    input: &Tensor,
    outputs: &mut [&mut Tensor],
) -> Result<()> {
    let &[rows, mut remaining] = input.shape().dims() else {
        return Err(Error::Contract("column split needs a matrix"));
    };
    let mut sizes = Vec::with_capacity(outputs.len());
    let mut pointers = Vec::with_capacity(outputs.len());
    for out in outputs {
        let &[out_rows, cols] = out.shape().dims() else {
            return Err(Error::Contract("column split needs matrix outputs"));
        };
        if out_rows != rows || out.dtype() != input.dtype() || cols == 0 {
            return Err(Error::Contract("invalid column split output"));
        }
        remaining = remaining
            .checked_sub(cols)
            .ok_or(Error::Contract("column split exceeds input width"))?;
        sizes.push(i64::try_from(cols).map_err(|_| Error::Contract("column split too wide"))?);
        pointers.push(device_ptr(ctx, out)?);
    }
    if remaining != 0 || sizes.is_empty() || rows == 0 {
        return Err(Error::Contract("invalid column split dimensions"));
    }
    super::super::aclnn_split_with_size(
        device_ptr(ctx, input)?,
        input.shape(),
        &pointers,
        &sizes,
        input.dtype(),
        ctx.raw_stream(),
    )
}
