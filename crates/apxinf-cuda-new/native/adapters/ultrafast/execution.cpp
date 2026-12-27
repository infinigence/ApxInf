// SPDX-License-Identifier: Apache-2.0
#include "internal.h"
#include "providers/linear.h"
#include "../../framework/runtime_internal.h"
#include "ultrafast_build.h"

#include <cuda.h>
#include <memory>

namespace {
using apxinf::framework::abi_boundary;
using apxinf::framework::check_cuda;
using apxinf::framework::Failure;
using apxinf::ultrafast::Implementation;
using apxinf::ultrafast::Linear;
using apxinf::ultrafast::Native;

void driver(CUresult status) {
  if (status == CUDA_SUCCESS) return;
  const char* message = nullptr;
  cuGetErrorString(status, &message);
  throw Failure(APXINF_STATUS_CUDA_ERROR, message ? message : "UltraFast CUDA driver error");
}

void check(bool ok, const char* message) {
  if (!ok) throw Failure(APXINF_STATUS_INVALID_ARGUMENT, message);
}

}  // namespace

struct apxinf_ultrafast_execution {
  const Implementation* entry = nullptr;
  cudaStream_t stream = nullptr;
  std::unique_ptr<Linear> linear;
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  ~apxinf_ultrafast_execution() {
    if (module) cuModuleUnload(module);
  }
};

extern "C" apxinf_status_t apxinf_ultrafast_prepare(const apxinf_ultrafast_spec_t* spec,
                                                    uint64_t workspace_limit, const uint8_t* image,
                                                    uint64_t image_bytes,
                                                    apxinf_cuda_stream_t stream,
                                                    apxinf_ultrafast_t* execution) {
  return abi_boundary([&] {
    check(execution, "missing UltraFast execution output");
    *execution = nullptr;
    check(spec && image && image_bytes == kImageBytes, "invalid UltraFast specification or image");
    const auto& e = apxinf::ultrafast::select(*spec, workspace_limit);
    auto plan = std::make_unique<apxinf_ultrafast_execution>();
    plan->entry = &e;
    plan->stream = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture;
    check_cuda(cudaStreamIsCapturing(plan->stream, &capture));
    check(capture == cudaStreamCaptureStatusNone, "prepare UltraFast before capture");
    int device, major, minor;
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    if (major != 8 || minor != 9)
      throw Failure(APXINF_STATUS_UNSUPPORTED, "UltraFast requires SM89");
    if (e.op == Native::VisionDown || e.op == Native::MergeUp || e.op == Native::MergeDown) {
      plan->linear = std::make_unique<Linear>();
      int m = e.op == Native::VisionDown ? 512 : 128;
      int n = e.op == Native::VisionDown ? 1024 : (e.op == Native::MergeUp ? 4096 : 2048);
      plan->linear->prepare(m, n, 4096, e.workspace);
    } else if (e.op == Native::Cubin) {
      check(e.offset < image_bytes && e.size <= image_bytes - e.offset,
            "truncated UltraFast image");
      driver(cuModuleLoadData(&plan->module, image + e.offset));
      driver(cuModuleGetFunction(&plan->function, plan->module, e.symbol));
      if (e.shared > 48 * 1024)
        driver(cuFuncSetAttribute(plan->function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                  e.shared));
#if CUDA_VERSION >= 12040
      driver(cuFuncLoad(plan->function));
#endif
    }
    *execution = plan.release();
  });
}

extern "C" apxinf_status_t apxinf_ultrafast_enqueue(apxinf_ultrafast_t plan, void* const* args,
                                                    uint32_t count, void* scratch, uint64_t bytes,
                                                    apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    check(plan && plan->stream == stream && args && count <= 10 && count == plan->entry->argc,
          "invalid UltraFast launch");
    for (size_t i = 0; i < count; ++i)
      check(args[i] && !(reinterpret_cast<uintptr_t>(args[i]) & 15),
            "null or unaligned UltraFast argument");
    const auto& e = *plan->entry;
    if (e.workspace)
      check(scratch && !(reinterpret_cast<uintptr_t>(scratch) & 15) && bytes >= e.workspace,
            "invalid UltraFast workspace");
    if (plan->linear) {
      plan->linear->launch(args, scratch, bytes, plan->stream);
      return;
    }
    if (e.op != Native::Cubin) {
      apxinf::ultrafast::enqueue_fixed(e, args, plan->stream);
      return;
    }
    // Triton adds two unused scratch arguments. The compiler verifies the ABI.
    void* storage[12]{};
    void* params[12];
    for (size_t i = 0; i < count + 2; ++i) {
      if (i < count) storage[i] = args[i];
      params[i] = &storage[i];
    }
    driver(cuLaunchKernel(plan->function, e.x, e.y, 1, e.threads, 1, 1, e.shared, plan->stream,
                          params, nullptr));
  });
}

extern "C" apxinf_status_t apxinf_ultrafast_destroy(apxinf_ultrafast_t execution) {
  return abi_boundary([&] { delete execution; });
}
