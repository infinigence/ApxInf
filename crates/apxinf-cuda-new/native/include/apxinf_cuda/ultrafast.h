// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "status.h"
#include "types.h"
#include "ultrafast_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// The image is linked into the library. Only prepare may load code or query
// algorithms. The sole resource policy is a cap on reusable stream scratch.
apxinf_status_t apxinf_ultrafast_prepare(const apxinf_ultrafast_spec_t* spec,
                                         uint64_t workspace_limit, const uint8_t* image,
                                         uint64_t image_bytes, apxinf_cuda_stream_t stream,
                                         apxinf_ultrafast_t* execution);

// Device addresses may change between calls. No selection occurs here.
apxinf_status_t apxinf_ultrafast_enqueue(apxinf_ultrafast_t execution, void* const* args,
                                         uint32_t count, void* scratch, uint64_t bytes,
                                         apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_ultrafast_destroy(apxinf_ultrafast_t execution);

#ifdef __cplusplus
}
#endif
