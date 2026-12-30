#include "../include/apxinf_cuda/tensor_metadata.h"
#include "../framework/runtime_internal.h"
#include "../kernels/custom/sha256.cuh"

#include <algorithm>
#include <limits>

namespace {
namespace kernels = apxinf::metadata::kernels;
using apxinf::framework::check_cuda;
using apxinf::framework::Failure;

void require(bool valid, const char* message) {
  if (!valid) throw Failure(APXINF_STATUS_INVALID_ARGUMENT, message);
}

size_t sha256_chunks(size_t bytes) {
  return (bytes - 1) / kernels::SHA256_CHUNK_BYTES + 1;
}
}  // namespace

extern "C" apxinf_status_t apxinf_sha256_tree(apxinf_runtime_t runtime, void* stream,
    const void* input, size_t bytes, void* scratch, size_t scratch_bytes, void* digest) {
  return apxinf::framework::abi_boundary([&] {
    require(runtime && input && bytes && digest, "invalid SHA-256 tree binding");
    require((reinterpret_cast<uintptr_t>(digest) |
             reinterpret_cast<uintptr_t>(scratch)) % alignof(uint32_t) == 0,
            "SHA-256 tree requires word alignment");
    check_cuda(cudaSetDevice(runtime->device));
    auto* src = static_cast<const uint8_t*>(input);
    const size_t first_level = sha256_chunks(bytes);
    const size_t plane_bytes = first_level * kernels::SHA256_BYTES;
    if (first_level > 1) {
      require(scratch && scratch_bytes / 2 >= plane_bytes, "SHA-256 tree scratch is too small");
    }
    auto* plane = static_cast<uint8_t*>(scratch);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    constexpr unsigned threads = 128;
    for (size_t chunks = first_level;; chunks = sha256_chunks(bytes)) {
      const size_t blocks = (chunks - 1) / threads + 1;
      require(blocks <= size_t(std::numeric_limits<int>::max()), "SHA-256 tree extent is too large");
      auto* dst = chunks == 1 ? digest : plane;
      kernels::sha256_chunks<<<static_cast<int>(blocks), threads, 0, cuda_stream>>>(
          src, bytes, static_cast<uint32_t*>(dst));
      check_cuda(cudaGetLastError());
      if (chunks == 1) break;
      bytes = chunks * kernels::SHA256_BYTES;
      src = plane;
      plane = plane == scratch ? plane + plane_bytes : static_cast<uint8_t*>(scratch);
    }
  });
}

static apxinf_status_t check_nonfinite(bool fp16, apxinf_runtime_t runtime, void* stream,
    const void* input, size_t elements, int element_bytes, void* flag) {
  return apxinf::framework::abi_boundary([&] {
    require(runtime && input && elements && flag && (element_bytes == 2 || element_bytes == 4),
            "invalid tensor finite check binding");
    require(reinterpret_cast<uintptr_t>(flag) % alignof(uint32_t) == 0, "unaligned finite check");
    check_cuda(cudaSetDevice(runtime->device));
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    check_cuda(cudaMemsetAsync(flag, 0, sizeof(uint32_t), cuda_stream));
    constexpr size_t threads = 256;
    const int blocks = static_cast<int>(std::min<size_t>((elements - 1) / threads + 1, 1024));
    if (fp16) {
      kernels::flag_nonfinite<2, true><<<blocks, threads, 0, cuda_stream>>>(
          static_cast<const uint8_t*>(input), elements, static_cast<uint32_t*>(flag));
    } else if (element_bytes == 2) {
      kernels::flag_nonfinite<2><<<blocks, threads, 0, cuda_stream>>>(
          static_cast<const uint8_t*>(input), elements, static_cast<uint32_t*>(flag));
    } else {
      kernels::flag_nonfinite<4><<<blocks, threads, 0, cuda_stream>>>(
          static_cast<const uint8_t*>(input), elements, static_cast<uint32_t*>(flag));
    }
    check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_tensor_nonfinite(apxinf_runtime_t runtime, void* stream,
    const void* input, size_t elements, int element_bytes, void* flag) {
  return check_nonfinite(false, runtime, stream, input, elements, element_bytes, flag);
}

extern "C" apxinf_status_t apxinf_tensor_nonfinite_f16(apxinf_runtime_t runtime, void* stream,
    const void* input, size_t elements, void* flag) {
  return check_nonfinite(true, runtime, stream, input, elements, 2, flag);
}
