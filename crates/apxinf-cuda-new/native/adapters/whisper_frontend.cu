// Whisper log-mel frontend and decode-step launches.
//
// The DFT projections and the mel filterbank run through the shared GEMM
// operator; the frontend launches cover the reflect-padded framing pass,
// power (re^2 + im^2) and the log-mel transform (clamp 1e-10, log10, floor
// global_max - 8, (x+4)/4, cast f16) with the global max reduced on device.
// The decode launches drive the step-wise micro-fusions.
//
// Device code lives in ../kernels/custom/whisper_frontend.cuh and
// ../kernels/custom/whisper_stages.cuh.

#include "../include/apxinf_cuda/whisper_frontend.h"

#include "../framework/runtime_internal.h"

#include "../kernels/custom/whisper_frontend.cuh"
#include "../kernels/custom/whisper_stages.cuh"
#include "../include/apxinf_cuda/whisper_shape.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

#include <cmath>
#include <cstdlib>

namespace {

namespace kernels = apxinf::whisper_frontend::kernels;
namespace stages = apxinf::whisper_stages::kernels;

using stages::F16x4;
using stages::kGemvCols;
using stages::kGemvSplitMaxN;
using stages::kWarpCount;

constexpr int kThreads = 256;

constexpr int64_t kMaxF32Elements = INT64_MAX / sizeof(float);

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


bool pack_f16() {
  static const bool enabled = [] {
    const char* value = std::getenv("APXINF_WHISPER_PACK_F16");
    if (value == nullptr) return true;
    return !(value[0] == '0' && value[1] == '\0');
  }();
  return enabled;
}

bool ln_vec() {
  static const bool enabled = [] {
    const char* value = std::getenv("APXINF_WHISPER_LN_VEC");
    if (value == nullptr) return true;
    return !(value[0] == '0' && value[1] == '\0');
  }();
  return enabled;
}

bool aligned16(const void* pointer) {
  return reinterpret_cast<uintptr_t>(pointer) % 16 == 0;
}

bool gemvWideEnabled() {
  const char* flag = std::getenv("APXINF_WHISPER_GEMV_WIDE");
  return flag == nullptr || !(flag[0] == '0' && flag[1] == '\0');
}

bool gemvSplitEnabled(int64_t n) {
  const char* flag = std::getenv("APXINF_WHISPER_GEMV_SPLIT");
  if (flag != nullptr && flag[0] == '0' && flag[1] == '\0') return false;
  return n >= kGemvCols && n <= kGemvSplitMaxN;
}

int gemvWideThreads() {
  const char* flag = std::getenv("APXINF_WHISPER_GEMV_WIDE_T");
  if (flag != nullptr) {
    const int value = std::atoi(flag);
    if (value >= 32 && value <= 1024) return value;
  }
  return 128;
}

int blocks_for(int64_t count) {
  const int64_t blocks = (count + kThreads - 1) / kThreads;
  if (blocks > 4096) return 4096;
  return static_cast<int>(blocks == 0 ? 1 : blocks);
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
    if (bindings->waveform == nullptr || bindings->hann == nullptr ||
        bindings->frames == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null log-mel frames buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    kernels::frames_kernel<<<static_cast<int>(frames), kThreads, 0, stream>>>(
        static_cast<const float*>(bindings->waveform),
        static_cast<const float*>(bindings->hann),
        static_cast<float*>(bindings->frames), n_samples, n_fft, hop, pad,
        frames);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

template <bool Magnitude>
static apxinf_status_t launch_spectrum(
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
    if (bindings->re == nullptr || bindings->im == nullptr ||
        bindings->power == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null log-mel power buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const int blocks = blocks_for(count);
    kernels::power_kernel<Magnitude><<<blocks, kernels::kThreads, 0, stream>>>(
        static_cast<const float*>(bindings->re),
        static_cast<const float*>(bindings->im),
        static_cast<float*>(bindings->power), count);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_power_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_power_bindings_t* bindings) {
  return launch_spectrum<false>(runtime, count, bindings);
}

extern "C" apxinf_status_t apxinf_magnitude_spectrum_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_power_bindings_t* bindings) {
  return launch_spectrum<true>(runtime, count, bindings);
}

extern "C" apxinf_status_t apxinf_log_clamp_f32_launch(
    apxinf_runtime_t runtime, int64_t count, float floor_value,
    const apxinf_whisper_power_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr || count < 0 ||
        count > kMaxF32Elements || !std::isfinite(floor_value) || floor_value <= 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid log-clamp arguments");
    }
    if (count == 0) return;
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    kernels::log_clamp_kernel<<<blocks_for(count), kernels::kThreads, 0, stream>>>(
        static_cast<const float*>(bindings->re),
        static_cast<float*>(bindings->power), count, floor_value);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_tanh_bf16_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_power_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (!runtime || !bindings || count <= 0 || count > kMaxF32Elements) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid tanh geometry");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    kernels::tanh_bf16_kernel<<<blocks_for(count), kernels::kThreads, 0,
                              static_cast<cudaStream_t>(bindings->stream)>>>(
        static_cast<const __nv_bfloat16*>(bindings->re),
        static_cast<__nv_bfloat16*>(bindings->power), count);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_temporal_statistics_bf16_launch(
    apxinf_runtime_t runtime, int64_t rows, int64_t cols,
    const apxinf_whisper_power_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (!runtime || !bindings || rows <= 0 || cols <= 0 || cols > INT_MAX ||
        rows > kMaxF32Elements / cols) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid temporal statistics geometry");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto blocks = static_cast<int>((cols + kernels::kThreads - 1) / kernels::kThreads);
    kernels::temporal_statistics_bf16_kernel<<<blocks, kernels::kThreads, 0,
                                             static_cast<cudaStream_t>(bindings->stream)>>>(
        static_cast<const __nv_bfloat16*>(bindings->re),
        static_cast<const __nv_bfloat16*>(bindings->im),
        static_cast<__nv_bfloat16*>(bindings->power), rows, cols);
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
    if (bindings->spec == nullptr || bindings->max_scratch == nullptr ||
        bindings->out_f16 == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null log-mel buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const int blocks = blocks_for(count);
    kernels::block_max_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(bindings->spec),
        static_cast<float*>(bindings->max_scratch), count);
    apxinf::framework::check_cuda(cudaGetLastError());
    float* global_max_out = static_cast<float*>(bindings->max_scratch) + blocks;
    kernels::log_mel_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(bindings->spec), global_max_out,
        static_cast<const float*>(bindings->max_scratch), blocks,
        static_cast<__half*>(bindings->out_f16), count);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_add_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_add_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper add argument");
    }
    if (count < 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "negative Whisper add count");
    }
    if (count == 0) return;
    if (bindings->a == nullptr || bindings->b == nullptr ||
        bindings->out == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper add buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const bool aligned4 =
        count % 4 == 0 &&
        reinterpret_cast<uintptr_t>(bindings->a) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->b) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->out) % alignof(F16x4) == 0;
    if (aligned4 && pack_f16()) {
      stages::add_clamp_kernel_v4<<<blocks_for(count / 4), kThreads, 0, stream>>>(
          static_cast<const __half*>(bindings->a),
          static_cast<const __half*>(bindings->b),
          static_cast<__half*>(bindings->out), count / 4);
    } else {
      stages::add_clamp_kernel<<<blocks_for(count), kThreads, 0, stream>>>(
          static_cast<const __half*>(bindings->a),
          static_cast<const __half*>(bindings->b),
          static_cast<__half*>(bindings->out), count);
    }
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_scale_launch(
    apxinf_runtime_t runtime, int64_t count, float scale,
    const apxinf_whisper_scale_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper scale argument");
    }
    if (count < 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "negative Whisper scale count");
    }
    if (count == 0) return;
    if (!std::isfinite(scale) || scale == 0.0f) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper scale");
    }
    if (bindings->x == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper scale buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const bool aligned4 =
        count % 4 == 0 &&
        reinterpret_cast<uintptr_t>(bindings->x) % alignof(F16x4) == 0;
    if (aligned4 && pack_f16()) {
      stages::scale_kernel_v4<<<blocks_for(count / 4), kThreads, 0, stream>>>(
          static_cast<__half*>(bindings->x), scale, count / 4);
    } else {
      stages::scale_kernel<<<blocks_for(count), kThreads, 0, stream>>>(
          static_cast<__half*>(bindings->x), scale, count);
    }
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_qkv_split_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t embed,
    const apxinf_whisper_qkv_split_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper qkv split argument");
    }
    if (tokens <= 0 || embed <= 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper qkv split geometry");
    }
    if (embed > INT32_MAX || tokens > (INT64_MAX / 3) / embed) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "Whisper qkv split geometry exceeds limits");
    }
    if (bindings->qkv == nullptr || bindings->q == nullptr ||
        bindings->k == nullptr || bindings->v == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper qkv split buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const bool aligned4 =
        embed % 4 == 0 &&
        reinterpret_cast<uintptr_t>(bindings->qkv) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->q) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->k) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->v) % alignof(F16x4) == 0;
    if (aligned4 && pack_f16()) {
      stages::qkv_split_kernel_v4<<<blocks_for(tokens * embed / 4), kThreads, 0,
                            stream>>>(
          static_cast<const __half*>(bindings->qkv),
          static_cast<__half*>(bindings->q),
          static_cast<__half*>(bindings->k),
          static_cast<__half*>(bindings->v), tokens, embed);
    } else {
      stages::qkv_split_kernel<<<blocks_for(tokens * embed), kThreads, 0, stream>>>(
          static_cast<const __half*>(bindings->qkv),
          static_cast<__half*>(bindings->q),
          static_cast<__half*>(bindings->k),
          static_cast<__half*>(bindings->v), tokens, embed);
    }
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_gather_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t hidden, int64_t vocab,
    const apxinf_whisper_gather_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper gather argument");
    }
    if (tokens < 0 || hidden <= 0 || vocab <= 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper gather geometry");
    }
    if (tokens == 0) return;
    if (bindings->table == nullptr || bindings->ids == nullptr ||
        bindings->out == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper gather buffer");
    }
    if (hidden > INT64_MAX / tokens) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "Whisper gather geometry exceeds limits");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    stages::gather_f16_kernel<<<blocks_for(tokens * hidden), kThreads, 0, stream>>>(
        static_cast<const __half*>(bindings->table),
        static_cast<const int*>(bindings->ids),
        static_cast<__half*>(bindings->out), tokens, hidden, vocab);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_argmax_launch(
    apxinf_runtime_t runtime, int64_t count,
    const apxinf_whisper_argmax_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper argmax argument");
    }
    if (count <= 0 || count > INT32_MAX) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper argmax count");
    }
    if (bindings->logits == nullptr || bindings->index == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper argmax buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    stages::argmax_f16_kernel<<<1, 1024, 0, stream>>>(
        static_cast<const __half*>(bindings->logits),
        static_cast<int*>(bindings->index), count);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_qkv_split_scale_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t embed, float q_scale,
    const apxinf_whisper_qkv_split_scale_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper qkv split scale argument");
    }
    if (tokens <= 0 || embed <= 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper qkv split scale geometry");
    }
    if (embed > INT32_MAX || tokens > (INT64_MAX / 3) / embed) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "Whisper qkv split scale geometry exceeds limits");
    }
    if (bindings->qkv == nullptr || bindings->q == nullptr ||
        bindings->k == nullptr || bindings->v == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper qkv split scale buffer");
    }
    if (!std::isfinite(q_scale) || q_scale == 0.0f) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper qkv split scale");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const bool aligned4 =
        embed % 4 == 0 &&
        reinterpret_cast<uintptr_t>(bindings->qkv) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->q) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->k) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->v) % alignof(F16x4) == 0;
    if (aligned4 && pack_f16()) {
      stages::qkv_split_scale_kernel_v4<<<blocks_for(tokens * embed / 4), kThreads, 0,
                                  stream>>>(
          static_cast<const __half*>(bindings->qkv),
          static_cast<__half*>(bindings->q),
          static_cast<__half*>(bindings->k),
          static_cast<__half*>(bindings->v), tokens, embed, q_scale);
    } else {
      stages::qkv_split_scale_kernel<<<blocks_for(tokens * embed), kThreads, 0,
                               stream>>>(
          static_cast<const __half*>(bindings->qkv),
          static_cast<__half*>(bindings->q),
          static_cast<__half*>(bindings->k),
          static_cast<__half*>(bindings->v), tokens, embed, q_scale);
    }
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_qkv_split_scale_append_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t embed, float q_scale,
    int64_t row_elems, int64_t capacity,
    const apxinf_whisper_qkv_split_scale_append_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(
          APXINF_STATUS_INVALID_ARGUMENT,
          "null Whisper qkv split scale append argument");
    }
    if (tokens <= 0 || embed <= 0 || row_elems != tokens * embed ||
        capacity <= 0) {
      throw apxinf::framework::Failure(
          APXINF_STATUS_INVALID_ARGUMENT,
          "invalid Whisper qkv split scale append geometry");
    }
    if (embed > INT32_MAX || tokens > (INT64_MAX / 3) / embed ||
        row_elems > INT64_MAX / 4) {
      throw apxinf::framework::Failure(
          APXINF_STATUS_INVALID_ARGUMENT,
          "Whisper qkv split scale append geometry exceeds limits");
    }
    if (bindings->qkv == nullptr || bindings->q == nullptr ||
        bindings->k == nullptr || bindings->v == nullptr ||
        bindings->position == nullptr || bindings->cache_k == nullptr ||
        bindings->cache_v == nullptr) {
      throw apxinf::framework::Failure(
          APXINF_STATUS_INVALID_ARGUMENT,
          "null Whisper qkv split scale append buffer");
    }
    if (!std::isfinite(q_scale) || q_scale == 0.0f) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper qkv split scale append");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const bool aligned4 =
        embed % 4 == 0 &&
        reinterpret_cast<uintptr_t>(bindings->qkv) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->q) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->k) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->v) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->cache_k) % alignof(F16x4) == 0 &&
        reinterpret_cast<uintptr_t>(bindings->cache_v) % alignof(F16x4) == 0;
    if (aligned4 && pack_f16()) {
      stages::qkv_split_scale_append_kernel_v4<<<blocks_for(tokens * embed / 4),
                                         kThreads, 0, stream>>>(
          static_cast<const __half*>(bindings->qkv),
          static_cast<__half*>(bindings->q),
          static_cast<__half*>(bindings->k),
          static_cast<__half*>(bindings->v),
          static_cast<const int32_t*>(bindings->position),
          static_cast<__half*>(bindings->cache_k),
          static_cast<__half*>(bindings->cache_v), tokens, embed, q_scale,
          row_elems / 4, capacity);
    } else {
      stages::qkv_split_scale_append_kernel<<<blocks_for(tokens * embed), kThreads, 0,
                                      stream>>>(
          static_cast<const __half*>(bindings->qkv),
          static_cast<__half*>(bindings->q),
          static_cast<__half*>(bindings->k),
          static_cast<__half*>(bindings->v),
          static_cast<const int32_t*>(bindings->position),
          static_cast<__half*>(bindings->cache_k),
          static_cast<__half*>(bindings->cache_v), tokens, embed, q_scale,
          row_elems, capacity);
    }
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_add_layer_norm_launch(
    apxinf_runtime_t runtime, int64_t rows, int64_t cols, float eps,
    const apxinf_whisper_add_layer_norm_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper add layer norm argument");
    }
    if (rows <= 0 || cols <= 0 || rows > INT32_MAX || cols > INT32_MAX) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper add layer norm geometry");
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper add layer norm eps");
    }
    if (bindings->a == nullptr || bindings->b == nullptr ||
        bindings->weight == nullptr || bindings->bias == nullptr ||
        bindings->hidden == nullptr || bindings->normalized == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper add layer norm buffer");
    }
    const size_t shared_bytes = static_cast<size_t>(cols) * sizeof(__half);
    if (shared_bytes > 48000) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "Whisper add layer norm row too wide");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const bool vec8 =
        ln_vec() && cols % 8 == 0 && aligned16(bindings->a) &&
        aligned16(bindings->b) && aligned16(bindings->weight) &&
        aligned16(bindings->bias) && aligned16(bindings->hidden) &&
        aligned16(bindings->normalized);
    if (vec8) {
      const int vecs = static_cast<int>(cols / 8);
      const int threads =
          vecs < kThreads ? (vecs + 31) / 32 * 32 : kThreads;
      stages::add_layer_norm_kernel_v8<<<static_cast<int>(rows), threads, shared_bytes,
                                 stream>>>(
          static_cast<const __half*>(bindings->a),
          static_cast<const __half*>(bindings->b),
          static_cast<const __half*>(bindings->weight),
          static_cast<const __half*>(bindings->bias),
          static_cast<__half*>(bindings->hidden),
          static_cast<__half*>(bindings->normalized), rows, cols, eps);
    } else {
      stages::add_layer_norm_kernel<<<static_cast<int>(rows), kThreads, shared_bytes,
                              stream>>>(
          static_cast<const __half*>(bindings->a),
          static_cast<const __half*>(bindings->b),
          static_cast<const __half*>(bindings->weight),
          static_cast<const __half*>(bindings->bias),
          static_cast<__half*>(bindings->hidden),
          static_cast<__half*>(bindings->normalized), rows, cols, eps);
    }
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_gemv_launch(
    apxinf_runtime_t runtime, int64_t kdim, int64_t n,
    const apxinf_whisper_gemv_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper gemv argument");
    }
    if (kdim <= 0 || n <= 0 || n % 2 != 0 || kdim > stages::kGemvMaxK ||
        n > INT32_MAX - 16384 || kdim > INT32_MAX) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper gemv geometry");
    }
    if (bindings->w == nullptr || bindings->x == nullptr ||
        bindings->out == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "null Whisper gemv buffer");
    }
    if (reinterpret_cast<uintptr_t>(bindings->w) % alignof(__half2) != 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "misaligned Whisper gemv weight");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const size_t smem = static_cast<size_t>(kdim) * sizeof(__half);
    const auto* w = static_cast<const __half*>(bindings->w);
    const auto* x = static_cast<const __half*>(bindings->x);
    const auto* bias = static_cast<const __half*>(bindings->bias);
    auto* out = static_cast<__half*>(bindings->out);
    if (gemvSplitEnabled(n)) {
      const int64_t octs = (n + kGemvCols - 1) / kGemvCols;
      const int blocks =
          static_cast<int>((octs + kWarpCount - 1) / kWarpCount);
      stages::gemv_kn_split_kernel<<<blocks, kThreads, smem, stream>>>(
          w, x, bias, out, static_cast<int>(kdim), static_cast<int>(n));
    } else if (gemvWideEnabled() && n >= kGemvCols) {
      const int64_t octs = (n + kGemvCols - 1) / kGemvCols;
      const int wide_threads = gemvWideThreads();
      const int blocks = static_cast<int>((octs + wide_threads - 1) / wide_threads);
      stages::gemv_kn_wide_kernel<<<blocks, wide_threads, smem, stream>>>(
          w, x, bias, out, static_cast<int>(kdim), static_cast<int>(n));
    } else {
      const int64_t pairs = n / 2;
      const int blocks = static_cast<int>((pairs + kThreads - 1) / kThreads);
      stages::gemv_kn_kernel<<<blocks, kThreads, smem, stream>>>(
          w, x, bias, out, static_cast<int>(kdim), static_cast<int>(n));
    }
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_embed_add_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t hidden, int64_t vocab,
    int64_t position_rows,
    const apxinf_whisper_embed_add_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr ||
        bindings->table == nullptr || bindings->ids == nullptr ||
        bindings->positions == nullptr || bindings->pos_ids == nullptr ||
        bindings->out == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper embed add bindings");
    }
    if (tokens <= 0 || hidden <= 0 || hidden % 4 != 0 || vocab <= 0 ||
        position_rows <= 0 || hidden > INT32_MAX ||
        tokens > INT64_MAX / (hidden / 4)) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper embed add geometry");
    }
    if (!aligned16(bindings->table) || !aligned16(bindings->positions) ||
        !aligned16(bindings->out)) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "misaligned Whisper embed add buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    const int64_t quads_per_row = hidden >> 2;
    const int64_t quads = tokens * quads_per_row;
    stages::embed_add_kernel_v4<<<blocks_for(quads), kThreads, 0, stream>>>(
        static_cast<const __half*>(bindings->table),
        static_cast<const int*>(bindings->ids),
        static_cast<const __half*>(bindings->positions),
        static_cast<const int32_t*>(bindings->pos_ids),
        static_cast<__half*>(bindings->out), quads, quads_per_row, vocab,
        position_rows);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_embed_add_layer_norm_launch(
    apxinf_runtime_t runtime, int64_t tokens, int64_t hidden, int64_t vocab,
    int64_t position_rows, float eps,
    const apxinf_whisper_embed_add_layer_norm_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr ||
        bindings->table == nullptr || bindings->ids == nullptr ||
        bindings->positions == nullptr || bindings->pos_ids == nullptr ||
        bindings->weight == nullptr || bindings->bias == nullptr ||
        bindings->hidden == nullptr || bindings->normalized == nullptr) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper embed layer norm bindings");
    }
    if (tokens != 1 || hidden <= 0 || hidden > INT32_MAX || vocab <= 0 ||
        position_rows <= 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper embed layer norm geometry");
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper embed layer norm eps");
    }
    const size_t shared_bytes = static_cast<size_t>(hidden) * sizeof(__half);
    if (shared_bytes > 48000) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "Whisper embed layer norm row too wide");
    }
    if (!aligned16(bindings->table) || !aligned16(bindings->positions) ||
        !aligned16(bindings->weight) || !aligned16(bindings->bias) ||
        !aligned16(bindings->hidden) || !aligned16(bindings->normalized)) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "misaligned Whisper embed layer norm buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    stages::embed_add_layer_norm_kernel<<<1, kThreads, shared_bytes, stream>>>(
        static_cast<const __half*>(bindings->table),
        static_cast<const int*>(bindings->ids),
        static_cast<const __half*>(bindings->positions),
        static_cast<const int32_t*>(bindings->pos_ids),
        static_cast<const __half*>(bindings->weight),
        static_cast<const __half*>(bindings->bias),
        static_cast<__half*>(bindings->hidden),
        static_cast<__half*>(bindings->normalized), hidden, vocab,
        position_rows, eps);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

extern "C" apxinf_status_t apxinf_whisper_argmax_advance_launch(
    apxinf_runtime_t runtime, uint64_t handle, int32_t eos, int64_t count,
    const apxinf_whisper_argmax_advance_bindings_t* bindings) {
  return apxinf::framework::abi_boundary([&] {
    if (runtime == nullptr || bindings == nullptr ||
        bindings->logits == nullptr || bindings->bias == nullptr ||
        bindings->index == nullptr || bindings->pos_ids == nullptr ||
        bindings->ordered == nullptr || bindings->ctrl == nullptr ||
        bindings->layers <= 0 || bindings->layers > INT32_MAX) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper argmax advance bindings");
    }
    if (count <= 0 || count > INT32_MAX) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "invalid Whisper argmax advance count");
    }
    if (reinterpret_cast<uintptr_t>(bindings->logits) % alignof(__half) != 0 ||
        reinterpret_cast<uintptr_t>(bindings->bias) % alignof(__half) != 0 ||
        reinterpret_cast<uintptr_t>(bindings->index) % alignof(int) != 0 ||
        reinterpret_cast<uintptr_t>(bindings->pos_ids) % alignof(int32_t) != 0 ||
        reinterpret_cast<uintptr_t>(bindings->ordered) % alignof(int32_t*) != 0 ||
        reinterpret_cast<uintptr_t>(bindings->ctrl) % alignof(stages::DecodeCtrlWords) != 0) {
      throw apxinf::framework::Failure(APXINF_STATUS_INVALID_ARGUMENT,
                                       "misaligned Whisper argmax advance buffer");
    }
    apxinf::framework::check_cuda(cudaSetDevice(runtime->device));
    const auto stream = static_cast<cudaStream_t>(bindings->stream);
    stages::argmax_advance_kernel<<<1, 1024, 0, stream>>>(
        static_cast<const __half*>(bindings->logits),
        static_cast<const __half*>(bindings->bias),
        static_cast<int*>(bindings->index),
        count, static_cast<cudaGraphConditionalHandle>(handle),
        static_cast<int32_t*>(bindings->pos_ids),
        static_cast<int32_t* const*>(bindings->ordered),
        static_cast<int32_t>(bindings->layers),
        static_cast<stages::DecodeCtrlWords*>(bindings->ctrl), eos);
    apxinf::framework::check_cuda(cudaGetLastError());
  });
}

// Compiled kernel geometry, so the Rust loader can reject a checkpoint whose
// config.json disagrees with the kernels it actually linked against.
extern "C" apxinf_whisper_geometry_t apxinf_whisper_geometry(void) {
  apxinf_whisper_geometry_t geometry{};
  geometry.d_model = APXINF_WHISPER_D_MODEL;
  geometry.encoder_layers = APXINF_WHISPER_ENCODER_LAYERS;
  geometry.decoder_layers = APXINF_WHISPER_DECODER_LAYERS;
  geometry.heads = APXINF_WHISPER_HEADS;
  geometry.head_dim = APXINF_WHISPER_HEAD_DIM;
  geometry.enc_frames = APXINF_WHISPER_ENC_FRAMES;
  geometry.max_target_positions = APXINF_WHISPER_MAX_TARGET_POSITIONS;
  geometry.cross_splits = APXINF_WHISPER_CROSS_SPLITS;
  geometry.samples = APXINF_WHISPER_SAMPLES;
  geometry.n_fft = APXINF_WHISPER_N_FFT;
  geometry.hop = APXINF_WHISPER_HOP;
  geometry.mels = APXINF_WHISPER_MELS;
  geometry.frames = APXINF_WHISPER_FRAMES;
  geometry.vocab = APXINF_WHISPER_VOCAB;
  geometry.frontend_version = APXINF_WHISPER_FRONTEND_VERSION;
  return geometry;
}
