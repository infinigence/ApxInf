#pragma once
#include "volume_types.h"
#ifdef __cplusplus
extern "C" {
#endif
apxinf_status_t apxinf_unfold3d_prepare(apxinf_runtime_t runtime,
    const apxinf_unfold3d_spec_t* spec, const apxinf_unfold3d_bindings_t* bindings,
    void** execution);
apxinf_status_t apxinf_unfold3d_enqueue(void* execution);
void apxinf_unfold3d_destroy(void* execution);
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
/* Independent NCDHW volumes, each convolved to one BF16 row with its
 * full-volume kernel. Bias belongs after the convolution output rounding. */
uint32_t apxinf_patch_conv3d_available(apxinf_runtime_t runtime);
apxinf_status_t apxinf_patch_conv3d_prepare(
    apxinf_runtime_t runtime, const int32_t* shape, int32_t output_channels,
    const apxinf_conv3d_bindings_t* bindings,
    uint64_t* workspace_bytes, void** execution);
apxinf_status_t apxinf_patch_conv3d_bind(
    void* execution, void* workspace, uint64_t workspace_bytes);

apxinf_status_t apxinf_conv3d_prepare(apxinf_runtime_t runtime,
    const apxinf_conv3d_spec_t* spec, const apxinf_conv3d_policy_t* policy,
    const apxinf_conv3d_bindings_t* bindings, void** execution);
apxinf_status_t apxinf_conv3d_enqueue(void* execution);
void apxinf_conv3d_destroy(void* execution);
const char* apxinf_conv3d_summary(void* execution);
// NHWC RGB u8 -> THWC BF16 2x2 patches, channels ordered (c, x, y).
apxinf_status_t apxinf_rgb_patch2x2(apxinf_runtime_t runtime,
    const void* input, void* output, int64_t frames, int64_t height,
    int64_t width, apxinf_cuda_stream_t stream);
#ifdef __cplusplus
}
#endif
