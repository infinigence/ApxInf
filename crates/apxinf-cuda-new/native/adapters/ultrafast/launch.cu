// SPDX-License-Identifier: Apache-2.0
#include "../../include/apxinf_cuda/ultrafast.h"
#include "../../framework/runtime_internal.h"
#include "../../kernels/ultrafast/ipref.cuh"
#include "../../kernels/ultrafast/lex.cuh"
#include "../../kernels/ultrafast/preprocess.cuh"
#include "../../kernels/ultrafast/rotate.cuh"
#include "../../kernels/ultrafast/vision.cuh"
#include "../../kernels/ultrafast/warm.cuh"

#include "linear.cuh"
#include "../../kernels/ultrafast/affine_norm.cuh"
#include <cuda.h>
#include <iterator>
#include <memory>

namespace {
using apxinf::framework::abi_boundary;
using apxinf::framework::check_cuda;
using apxinf::framework::Failure;

#include "ultrafast.inc"

void driver(CUresult status) {
  if (status == CUDA_SUCCESS) return;
  const char* message = nullptr;
  cuGetErrorString(status, &message);
  throw Failure(APXINF_STATUS_CUDA_ERROR, message ? message : "UltraFast CUDA driver error");
}

void check(bool ok, const char* message) {
  if (!ok) throw Failure(APXINF_STATUS_INVALID_ARGUMENT, message);
}

void native(const Entry& e, void* const* a, cudaStream_t s) {
  using namespace uf;
  using bf = __nv_bfloat16;
  const auto v = [a](int i) { return static_cast<vision::V4*>(a[i]); };
  const auto w = [a](int i) { return static_cast<warm::V4*>(a[i]); };
  switch (e.op) {
    case Native::DeepNorm:
      affine_norm<4096><<<128, 128, 0, s>>>(static_cast<Quad*>(a[0]), static_cast<Quad*>(a[1]),
                                            static_cast<Quad*>(a[2]), static_cast<Quad*>(a[3]));
      break;
    case Native::VlNorm:
      affine_norm<2048><<<e.rows, 128, 0, s>>>(static_cast<Quad*>(a[0]), static_cast<Quad*>(a[1]),
                                               static_cast<Quad*>(a[2]), static_cast<Quad*>(a[3]));
      break;
    case Native::Image:
      io::image<<<1536, 256, 0, s>>>(static_cast<uint8_t*>(a[0]), static_cast<int2*>(a[1]),
                                     static_cast<bf*>(a[2]), static_cast<bf*>(a[3]));
      break;
    case Native::State:
      io::state<<<1, 132, 0, s>>>(static_cast<float*>(a[0]), static_cast<double*>(a[1]),
                                  static_cast<bf*>(a[2]));
      break;
    case Native::Decode:
      io::decode<<<1, 128, 0, s>>>(static_cast<bf*>(a[0]), static_cast<double*>(a[1]),
                                   static_cast<float*>(a[2]));
      break;
    case Native::VisionNorm:
      vision::resnorm(s, v(0), nullptr, v(1), v(2), nullptr, v(3));
      break;
    case Native::VisionResidual:
      vision::resnorm(s, v(0), v(1), v(2), v(3), v(4), v(5));
      break;
    case Native::VisionWarm:
      warm::run(s, w(0), w(1), w(2), w(3), w(4), w(5), static_cast<char*>(a[6]));
      break;
    case Native::QuantQkv:
    case Native::QuantUp:
    case Native::QuantOut:
    case Native::QuantGate: {
      const bool rms = e.op == Native::QuantQkv || e.op == Native::QuantUp;
      const int i = rms ? 2 : 1;
      const bool gate = e.op == Native::QuantGate;
      ipref::smpref(s, static_cast<ipref::Word*>(a[0]),
                    rms ? static_cast<ipref::Word*>(a[1]) : nullptr, static_cast<float4*>(a[i]),
                    static_cast<ipref::Bytes*>(a[i + 1]), static_cast<float*>(a[i + 2]), e.rows,
                    rms ? 0 : (gate ? 2 : 1), static_cast<char*>(a[i + 3]),
                    gate ? 96 : (e.op == Native::QuantQkv ? 64 : 32),
                    gate || e.op == Native::QuantUp);
      break;
    }
    case Native::QuantLayerNorm:
    case Native::QuantPlain:
    case Native::QuantGelu: {
      const bool norm = e.op == Native::QuantLayerNorm;
      const bool gelu = e.op == Native::QuantGelu;
      const int i = norm ? 2 : 1;
      lex::layers(s, static_cast<lex::Word*>(a[0]), norm ? static_cast<lex::Word*>(a[1]) : nullptr,
                  static_cast<float4*>(a[i]), static_cast<lex::Bytes*>(a[i + 1]),
                  static_cast<float*>(a[i + 2]), e.rows, norm ? 4 : (gelu ? 3 : 1),
                  norm ? static_cast<lex::Word*>(a[5]) : nullptr,
                  gelu ? static_cast<bf*>(a[4]) : nullptr, nullptr, 0);
      break;
    }
    case Native::Rotate:
      rotate::rotate(s, static_cast<rotate::Word*>(a[0]), nullptr, static_cast<float4*>(a[1]),
                     static_cast<rotate::Bytes*>(a[2]), static_cast<float*>(a[3]), e.rows, 1);
      break;
    default:
      throw Failure(APXINF_STATUS_INTERNAL_ERROR, "missing UltraFast adapter");
  }
  check_cuda(cudaGetLastError());
}
}  // namespace

struct apxinf_ultrafast_execution {
  const Entry* entry = nullptr;
  cudaStream_t stream = nullptr;
  std::unique_ptr<uf::Linear> linear;
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  ~apxinf_ultrafast_execution() {
    if (module) cuModuleUnload(module);
  }
};

extern "C" apxinf_status_t apxinf_ultrafast_prepare(uint32_t id, const uint8_t* image, size_t size,
                                                    apxinf_cuda_stream_t stream,
                                                    apxinf_ultrafast_t* execution) {
  return abi_boundary([&] {
    check(execution && image && id < std::size(entries), "invalid UltraFast plan");
    *execution = nullptr;
    const Entry& e = entries[id];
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
    if (e.op == Native::VisionDown || e.op == Native::MergeUp || e.op == Native::MergeDown ||
        e.op == Native::FirstDown) {
      plan->linear = std::make_unique<uf::Linear>();
      const bool text = e.op == Native::FirstDown;
      int m = text ? e.rows : (e.op == Native::VisionDown ? 512 : 128);
      int n = e.op == Native::VisionDown ? 1024 : (e.op == Native::MergeUp ? 4096 : 2048);
      plan->linear->prepare(m, n, text ? 6144 : 4096, !text);
    } else if (e.op == Native::Cubin) {
      check(e.offset < size && e.size <= size - e.offset, "truncated UltraFast image");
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

extern "C" apxinf_status_t apxinf_ultrafast_launch(apxinf_ultrafast_t plan, void* const* args,
                                                   size_t count, void* scratch, size_t bytes,
                                                   apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    check(plan && plan->stream == stream && args && count <= 10 &&
              count == static_cast<size_t>(plan->entry->argc),
          "invalid UltraFast launch");
    for (size_t i = 0; i < count; ++i)
      check(args[i] && !(reinterpret_cast<uintptr_t>(args[i]) & 15),
            "null or unaligned UltraFast argument");
    const Entry& e = *plan->entry;
    if (plan->linear) {
      plan->linear->launch(args, scratch, bytes, plan->stream);
      return;
    }
    if (e.op != Native::Cubin) {
      native(e, args, plan->stream);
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
