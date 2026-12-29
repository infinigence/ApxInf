// SPDX-License-Identifier: Apache-2.0
#include "../internal.h"
#include "../../../framework/runtime_internal.h"
#include "../../../kernels/ultrafast/affine_norm.cuh"
#include "../../../kernels/ultrafast/ipref.cuh"
#include "../../../kernels/ultrafast/lex.cuh"
#include "../../../kernels/ultrafast/preprocess.cuh"
#include "../../../kernels/ultrafast/rotate.cuh"
#include "../../../kernels/ultrafast/vision.cuh"
#include "../../../kernels/ultrafast/warm.cuh"

namespace apxinf::ultrafast {

using framework::check_cuda;
using framework::Failure;

void enqueue_fixed(const Implementation& e, void* const* a, cudaStream_t s) {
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
}  // namespace apxinf::ultrafast
