#pragma once

#include <stddef.h>
#include "runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

apxinf_status_t apxinf_sha256_tree(apxinf_runtime_t runtime, void* stream,
                                  const void* input, size_t bytes, void* scratch,
                                  size_t scratch_bytes, void* digest);
apxinf_status_t apxinf_tensor_nonfinite_f16(apxinf_runtime_t runtime, void* stream,
                                          const void* input, size_t elements, void* flag);
apxinf_status_t apxinf_tensor_nonfinite(apxinf_runtime_t runtime, void* stream,
                                      const void* input, size_t elements,
                                      int element_bytes, void* flag);

#ifdef __cplusplus
}
#endif
