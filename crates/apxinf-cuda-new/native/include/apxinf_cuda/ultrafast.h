// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include "status.h"
#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct apxinf_ultrafast_execution* apxinf_ultrafast_t;

// id, argument list and image are generated together from the kernel catalog.
// The image always comes from the linked library, never a checkpoint.
apxinf_status_t apxinf_ultrafast_prepare(uint32_t id, const uint8_t* image, size_t size,
                                         apxinf_cuda_stream_t stream,
                                         apxinf_ultrafast_t* execution);

apxinf_status_t apxinf_ultrafast_launch(apxinf_ultrafast_t execution, void* const* args,
                                        size_t count, void* scratch, size_t bytes,
                                        apxinf_cuda_stream_t stream);

apxinf_status_t apxinf_ultrafast_destroy(apxinf_ultrafast_t execution);

#ifdef __cplusplus
}
#endif
