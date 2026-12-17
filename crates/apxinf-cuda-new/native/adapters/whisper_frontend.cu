// Log-mel frontend launch adapters; the kernels live in
// kernels/custom/whisper_frontend.cuh.

#include "../include/apxinf_cuda/whisper_frontend.h"

#include "../framework/runtime_internal.h"
#include "../kernels/custom/whisper_frontend.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace {

namespace kernels = apxinf::whisper_frontend::kernels;

constexpr int64_t kMaxF32Elements = INT64_MAX / sizeof(float);

int blocks_for(int64_t count) {
  const int64_t blocks = (count + kernels::kThreads - 1) / kernels::kThreads;
  if (blocks > 4096) return 4096;
  return static_cast<int>(blocks == 0 ? 1 : blocks);
}

// Every frame row reads waveform[reflect(f * hop - pad + j)] for j < n_fft.
// Reflect padding spans raw indices [-pad, n_samples - 1 + pad], and the
// one-fold reflect mapping stays valid for any index inside that span when
// pad < n_samples, so the whole geometry is admissible iff the last access
// lands inside it. The launch limits bound n_samples and pad, so the
// padded endpoint fits in int64_t. Divide the remaining range by hop
// before comparing to avoid overflowing the last frame's offset.
bool frames_range_valid(int64_t n_samples, int64_t n_fft, int64_t hop,
                        int64_t pad, int64_t frames) {
  const int64_t last_padded_index = n_samples - 1 + pad;
  const int64_t last_first_frame_index = n_fft - 1 - pad;
  const int64_t remaining = last_padded_index - last_first_frame_index;
  return remaining >= 0 && frames - 1 <= remaining / hop;
}

}  // namespace

extern "C" apxinf_status_t apxinf_whisper_frames_launch(
    apxinf_runtime_t runtime, int64_t n_samples, int64_t n_fft, int64_t hop,
    int64_t pad, int64_t frames,
    const apxinf_whisper_frames_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null log-mel frames argument");
    }
    if (n_samples <= 0 || n_fft <= 0 || hop <= 0 || frames <= 0 || pad < 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid log-mel frames geometry");
    }
    if (pad >= n_samples || pad >= n_fft) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "log-mel frames pad exceeds reflect range");
    }
    if (frames > INT_MAX || n_samples > kMaxF32Elements ||
        frames > kMaxF32Elements / n_fft) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "log-mel frames geometry exceeds launch limits");
    }
    if (!frames_range_valid(n_samples, n_fft, hop, pad, frames)) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "log-mel frames range exceeds the padded signal");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    kernels::frames_kernel<<<static_cast<int>(frames), kernels::kThreads, 0,
                             stream>>>(
        static_cast<const float*>(bindings->waveform),
        static_cast<const float*>(bindings->hann),
        static_cast<float*>(bindings->frames), n_samples, n_fft, hop, pad,
        frames);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_power_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_power_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null log-mel power argument");
    }
    if (count < 0 || count > kMaxF32Elements) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid log-mel power count");
    }
    if (count == 0) return;
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const int blocks = blocks_for(count);
    kernels::power_kernel<<<blocks, kernels::kThreads, 0, stream>>>(
        static_cast<const float*>(bindings->re),
        static_cast<const float*>(bindings->im),
        static_cast<float*>(bindings->power), count);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_log_mel_launch(
    apxinf_runtime_t runtime, int64_t rows, int64_t cols,
    const apxinf_whisper_log_mel_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null log-mel argument");
    }
    if (rows <= 0 || cols <= 0 || rows > kMaxF32Elements / cols) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid log-mel geometry");
    }
    const int64_t count = rows * cols;
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const int blocks = blocks_for(count);
    kernels::block_max_kernel<<<blocks, kernels::kThreads, 0, stream>>>(
        static_cast<const float*>(bindings->spec),
        static_cast<float*>(bindings->max_scratch), count);
    apxinf::framework::check_cuda(cudaGetLastError());
    float* global_max_out = static_cast<float*>(bindings->max_scratch) + blocks;
    kernels::log_mel_kernel<<<blocks, kernels::kThreads, 0, stream>>>(
        static_cast<const float*>(bindings->spec), global_max_out,
        static_cast<const float*>(bindings->max_scratch), blocks,
        static_cast<__half*>(bindings->out_f16), count);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}
