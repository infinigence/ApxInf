use std::ffi::c_void;
use std::ptr::NonNull;

use crate::runtime::ffi::acl::{
    self,
    aclrtMemcpyKind::{ACL_MEMCPY_DEVICE_TO_HOST, ACL_MEMCPY_HOST_TO_DEVICE},
    aclrtStream,
};
use super::graph::CapturedGraph;
use apxinf_core::{DType, Device, Error, Result, Storage, Tensor};
use half::bf16;

use crate::runtime::execution::{AscendBuffer as DeviceBuffer, AscendNewContext};

/// Per-plan pinned storage for host patches, provided noise, token IDs and actions.
pub struct PinnedReplay {
    host: NonNull<u8>,
    sizes: [usize; 4],
    noise_offset: usize,
    ids_offset: usize,
    actions_offset: usize,
    // Kept only if completion could not be confirmed.
    pending_stream: Option<aclrtStream>,
}

impl PinnedReplay {
    /// Whether this build enables the pinned host replay path.
    pub fn supported() -> bool {
        cfg!(feature = "910b-selective-int8")
    }

    pub fn new(patches: usize, noise: usize, ids: usize, actions: usize) -> Result<Self> {
        // Preserve DMA alignment for each independent copy.
        let size_error = || Error::Other("pinned replay buffer size overflow".into());
        let aligned = |size: usize| size.checked_next_multiple_of(64).ok_or_else(size_error);
        let noise_offset = aligned(patches)?;
        let ids_offset = noise_offset.checked_add(aligned(noise)?).ok_or_else(size_error)?;
        let actions_offset = ids_offset.checked_add(aligned(ids)?).ok_or_else(size_error)?;
        let bytes = actions_offset.checked_add(actions).ok_or_else(size_error)?;
        let mut ptr = std::ptr::null_mut();
        acl::check(
            unsafe { acl::aclrtMallocHost(&mut ptr, bytes) },
            "allocate pinned replay buffers",
        )
        .map_err(Error::Other)?;
        let host = NonNull::new(ptr.cast())
            .ok_or_else(|| Error::Other("ACL returned a null pinned buffer".into()))?;
        Ok(Self {
            host,
            sizes: [patches, noise, ids, actions],
            noise_offset,
            ids_offset,
            actions_offset,
            pending_stream: None,
        })
    }

    pub fn run(
        &mut self,
        context: &AscendNewContext,
        graph: &CapturedGraph,
        patches: (&Tensor, &Tensor),
        noise: (&Tensor, &Tensor),
        ids: (&[u32], &DeviceBuffer),
        output: &Tensor,
    ) -> Result<Vec<f32>> {
        self.run_on(context, graph.stream(), || graph.replay(), patches, noise, ids, output)
    }

    pub fn run_on(
        &mut self,
        context: &AscendNewContext,
        replay_stream: aclrtStream,
        replay: impl FnOnce() -> Result<()>,
        patches: (&Tensor, &Tensor),
        noise: (&Tensor, &Tensor),
        ids: (&[u32], &DeviceBuffer),
        output: &Tensor,
    ) -> Result<Vec<f32>> {
        if let Some(previous_stream) = self.pending_stream {
            Self::wait(previous_stream)?;
            self.pending_stream = None;
        }

        let stream = context.raw_stream();
        let device = Device::Npu(context.device_id());
        let token_bytes = std::mem::size_of_val(ids.0);
        if replay_stream != stream
            || output.device() != device
            || output.dtype() != DType::BF16
            || output.size_in_bytes() != self.sizes[3]
            || token_bytes > self.sizes[2]
            || token_bytes > ids.1.size()
            || ids.1.device_id() != context.device_id()
        {
            return Err(Error::Other("pinned replay bindings do not match the plan".into()));
        }
        let binding = |(src, dst): (&Tensor, &Tensor), size: usize| {
            if src.shape() != dst.shape() || src.dtype() != dst.dtype()
                || src.size_in_bytes() != size || dst.device() != device
            {
                return Err(Error::Other("pinned replay input does not match the plan".into()));
            }
            Ok(device_ptr(dst)?)
        };
        let params = [
            (cpu_bytes(patches.0)?, binding(patches, self.sizes[0])?, 0),
            (cpu_bytes(noise.0)?, binding(noise, self.sizes[1])?, self.noise_offset),
        ];
        let output_ptr = device_ptr(output)?;
        let action_bytes = output.size_in_bytes();
        let host = self.host.as_ptr();

        // The staging slots and all device bindings belong to the live plan.
        // They stay in use until the capture stream has consumed all copies.
        self.pending_stream = Some(stream);
        let submitted = (|| {
            for (bytes, dst, offset) in params {
                unsafe {
                    let src = host.add(offset);
                    src.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
                    upload(stream, dst, src, bytes.len())?;
                }
            }
            if token_bytes != 0 {
                unsafe {
                    let src = host.add(self.ids_offset);
                    src.copy_from_nonoverlapping(ids.0.as_ptr().cast(), token_bytes);
                    upload(stream, ids.1.raw_ptr() as *mut c_void, src, token_bytes)?;
                }
            }
            replay()?;
            acl::check(
                unsafe {
                    acl::aclrtMemcpyAsync(
                        host.add(self.actions_offset).cast(),
                        action_bytes,
                        output_ptr,
                        action_bytes,
                        ACL_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    )
                },
                "queue PI0.5 action readback",
            )
            .map_err(Error::Other)
        })();
        Self::wait(stream)?;
        self.pending_stream = None;
        submitted?;

        let actions = unsafe {
            std::slice::from_raw_parts(host.add(self.actions_offset).cast::<bf16>(), output.numel())
        };
        Ok(actions.iter().map(|value| value.to_f32()).collect())
    }

    fn wait(stream: aclrtStream) -> Result<()> {
        acl::check(
            unsafe { acl::aclrtSynchronizeStream(stream) },
            "finish PI0.5 pinned replay",
        )
        .map_err(Error::Other)
    }
}

impl Drop for PinnedReplay {
    fn drop(&mut self) {
        // Avoid freeing storage that the DMA engine may still access.
        if self.pending_stream.is_none_or(|stream| Self::wait(stream).is_ok()) {
            unsafe { acl::aclrtFreeHost(self.host.as_ptr().cast()) };
        }
    }
}

fn cpu_bytes(tensor: &Tensor) -> Result<&[u8]> {
    tensor
        .storage()
        .as_cpu()
        .ok_or_else(|| Error::Other("expected CPU replay input".into()))
}

fn device_ptr(tensor: &Tensor) -> Result<*mut c_void> {
    match tensor.storage() {
        Storage::Gpu { handle, .. } if handle.ptr() != 0 && handle.len() >= tensor.size_in_bytes() => {
            Ok(handle.ptr() as *mut c_void)
        }
        _ => Err(Error::Other("expected NPU replay tensor".into())),
    }
}

unsafe fn upload(stream: aclrtStream, dst: *mut c_void, src: *const u8, len: usize) -> Result<()> {
    acl::check(
        unsafe {
            acl::aclrtMemcpyAsync(dst, len, src.cast(), len, ACL_MEMCPY_HOST_TO_DEVICE, stream)
        },
        "queue PI0.5 replay upload",
    )
    .map_err(Error::Other)
}
