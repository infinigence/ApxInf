// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../include/apxinf_cuda/ultrafast.h"
#include <cuda_runtime_api.h>

namespace apxinf::ultrafast {

#include "ultrafast_ops.h"

using Spec = apxinf_ultrafast_spec_t;

struct Implementation {
  uint64_t id;
  uint32_t rows, argc;
  uint64_t workspace;
  Native op;
  uint32_t x, y, threads, shared;
  const char* symbol;
  uint64_t offset, size;
};

const Implementation& select(const Spec& spec, uint64_t workspace_limit);
void enqueue_fixed(const Implementation& e, void* const* args, cudaStream_t stream);

}  // namespace apxinf::ultrafast
