#pragma once

#include "status.h"
#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

apxinf_status_t apxinf_sampling_argmax(
    const void* logits, void* index, int64_t count,
    apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_sampling_argmax_f16(const void* logits, void* index,
    int64_t count, const void* remap, apxinf_cuda_stream_t stream);

/* Query once at preparation. Zero means the existing launcher is retained. */
apxinf_status_t apxinf_sampling_argmax_f16_workspace_bytes(int32_t device, uint64_t* bytes);
/* Caller retains disjoint workspace until stream/graph completion. */
apxinf_status_t apxinf_sampling_argmax_f16_with_workspace(
    const void* logits, void* index, int64_t count, const void* remap,
    void* workspace, uint64_t bytes, apxinf_cuda_stream_t stream);

#ifdef __cplusplus
}
#endif
