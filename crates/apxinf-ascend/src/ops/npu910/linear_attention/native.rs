use apxinf_core::{DType, Error, Result};

use crate::runtime::{
    acl_tensor::{acl_dtype, run_op, AclIntArray, AclScalar, AclTensor},
    ffi::{acl::aclrtStream, aclnn},
};

pub(super) struct StreamOps(aclrtStream);

impl StreamOps {
    pub(super) fn new(stream: aclrtStream) -> Self {
        Self(stream)
    }

    pub(super) fn cast(&self, x: &AclTensor, out: &AclTensor, dtype: DType) -> Result<()> {
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnCastGetWorkspaceSize(x.raw(), acl_dtype(dtype), out.raw(), ws, exec)
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnCast(ws, size, exec, stream) },
            self.0,
            "aclnnCast",
        )
        .map_err(Error::Other)
    }

    pub(super) fn exp(&self, x: &AclTensor, out: &AclTensor) -> Result<()> {
        run_op(
            |ws, exec| unsafe { aclnn::aclnnExpGetWorkspaceSize(x.raw(), out.raw(), ws, exec) },
            |ws, size, exec, stream| unsafe { aclnn::aclnnExp(ws, size, exec, stream) },
            self.0,
            "aclnnExp",
        )
        .map_err(Error::Other)
    }

    pub(super) fn scale(&self, x: &AclTensor, scale: f32, out: &AclTensor) -> Result<()> {
        let factor = AclScalar::f32(scale);
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnMulsGetWorkspaceSize(x.raw(), factor.raw(), out.raw(), ws, exec)
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnMuls(ws, size, exec, stream) },
            self.0,
            "aclnnMuls",
        )
        .map_err(Error::Other)
    }

    pub(super) fn matmul(&self, a: &AclTensor, b: &AclTensor, out: &AclTensor) -> Result<()> {
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnMatmulGetWorkspaceSize(a.raw(), b.raw(), out.raw(), 0, ws, exec)
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnMatmul(ws, size, exec, stream) },
            self.0,
            "aclnnMatmul (gated delta rule)",
        )
        .map_err(Error::Other)
    }

    pub(super) fn multiply(&self, a: &AclTensor, b: &AclTensor, out: &AclTensor) -> Result<()> {
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnMulGetWorkspaceSize(a.raw(), b.raw(), out.raw(), ws, exec)
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnMul(ws, size, exec, stream) },
            self.0,
            "aclnnMul",
        )
        .map_err(Error::Other)
    }

    pub(super) fn add_product(
        &self,
        state: &AclTensor,
        key: &AclTensor,
        innovation: &AclTensor,
        out: &AclTensor,
    ) -> Result<()> {
        let one = AclScalar::f32(1.0);
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnAddcmulGetWorkspaceSize(
                    state.raw(),
                    key.raw(),
                    innovation.raw(),
                    one.raw(),
                    out.raw(),
                    ws,
                    exec,
                )
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnAddcmul(ws, size, exec, stream) },
            self.0,
            "aclnnAddcmul (gated delta rule)",
        )
        .map_err(Error::Other)
    }

    pub(super) fn permute(&self, input: &AclTensor, dims: &[i64], out: &AclTensor) -> Result<()> {
        let dims = AclIntArray::new(dims);
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnPermuteGetWorkspaceSize(input.raw(), dims.raw(), out.raw(), ws, exec)
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnPermute(ws, size, exec, stream) },
            self.0,
            "aclnnPermute (gated delta rule)",
        )
        .map_err(Error::Other)
    }

    pub(super) fn slice(
        &self,
        input: &AclTensor,
        dim: i64,
        start: i64,
        end: i64,
        out: &AclTensor,
    ) -> Result<()> {
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnSliceGetWorkspaceSize(
                    input.raw(),
                    dim,
                    start,
                    end,
                    1,
                    out.raw(),
                    ws,
                    exec,
                )
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnSlice(ws, size, exec, stream) },
            self.0,
            "aclnnSlice (gated delta rule)",
        )
        .map_err(Error::Other)
    }

    pub(super) fn add(&self, a: &AclTensor, b: &AclTensor, out: &AclTensor) -> Result<()> {
        let one = AclScalar::f32(1.0);
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnAddGetWorkspaceSize(a.raw(), b.raw(), one.raw(), out.raw(), ws, exec)
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnAdd(ws, size, exec, stream) },
            self.0,
            "aclnnAdd (gated delta rule)",
        )
        .map_err(Error::Other)
    }

    pub(super) fn add_scaled_inplace(
        &self,
        dst: &AclTensor,
        src: &AclTensor,
        scale: f32,
    ) -> Result<()> {
        let scale = AclScalar::f32(scale);
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnInplaceAddGetWorkspaceSize(dst.raw(), src.raw(), scale.raw(), ws, exec)
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnInplaceAdd(ws, size, exec, stream) },
            self.0,
            "aclnnInplaceAdd (gated delta rule)",
        )
        .map_err(Error::Other)
    }

    pub(super) fn subtract(&self, a: &AclTensor, b: &AclTensor, out: &AclTensor) -> Result<()> {
        let one = AclScalar::f32(1.0);
        run_op(
            |ws, exec| unsafe {
                aclnn::aclnnSubGetWorkspaceSize(a.raw(), b.raw(), one.raw(), out.raw(), ws, exec)
            },
            |ws, size, exec, stream| unsafe { aclnn::aclnnSub(ws, size, exec, stream) },
            self.0,
            "aclnnSub",
        )
        .map_err(Error::Other)
    }
}
