#include "../../include/apxinf_cuda/sampling.h"

#include "../../framework/runtime_internal.h"
#include "../../kernels/custom/sampling_argmax.h"

#include <cstdint>
#include <string>

namespace {
using apxinf::framework::Failure;
using apxinf::framework::abi_boundary;
bool extent(int64_t value) { return value > 0 && value <= INT32_MAX; }
void check(int status, const char* what) {
  if (status != 0)
    throw Failure(APXINF_STATUS_PROVIDER_ERROR,
                  std::string(what) + " failed with status " +
                      std::to_string(status));
}
}  // namespace

extern "C" apxinf_status_t apxinf_sampling_argmax(
    const void* logits, void* index, int64_t count,
    apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (logits == nullptr || index == nullptr || !extent(count))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid argmax arguments");
    check(apxinf::cuda_new::sampling::argmax_bf16(
              logits, static_cast<int32_t*>(index), static_cast<int>(count),
              static_cast<cudaStream_t>(stream)),
          "argmax");
  });
}

extern "C" apxinf_status_t apxinf_sampling_argmax_f16(const void* logits, void* index, int64_t count, const void* remap, apxinf_cuda_stream_t stream) {
 return abi_boundary([&] {
  if(!logits || !index || !extent(count)) throw Failure(APXINF_STATUS_INVALID_ARGUMENT,"invalid half argmax");
  check(apxinf::cuda_new::sampling::argmax_f16(logits,static_cast<int32_t*>(index),static_cast<int>(count),static_cast<const int32_t*>(remap),static_cast<cudaStream_t>(stream)),"half argmax");
 });
}

extern "C" apxinf_status_t apxinf_sampling_argmax_f16_workspace_bytes(
    int32_t device, uint64_t* bytes) {
  return abi_boundary([&] {
    if (device < 0 || bytes == nullptr)
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid argmax workspace query");
    int major=0,minor=0,sms=0;
    apxinf::framework::check_cuda(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
    apxinf::framework::check_cuda(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device));
    apxinf::framework::check_cuda(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
    *bytes = major==10 && minor==1 && sms==14
        ? apxinf::cuda_new::sampling::argmax_f16_workspace_bytes() : 0;
  });
}
extern "C" apxinf_status_t apxinf_sampling_argmax_f16_with_workspace(
    const void* logits, void* index, int64_t count, const void* remap,
    void* workspace, uint64_t bytes, apxinf_cuda_stream_t stream) {
  return abi_boundary([&] {
    if (!logits || !index || !extent(count))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid half argmax");
    const bool parallel = (count==248320 || count==131712) &&
                          reinterpret_cast<uintptr_t>(logits)%16==0;
    if (parallel && (!workspace || bytes < apxinf::cuda_new::sampling::argmax_f16_workspace_bytes() ||
                     reinterpret_cast<uintptr_t>(workspace)%8!=0))
      throw Failure(APXINF_STATUS_INVALID_ARGUMENT, "invalid half argmax workspace");
    check(parallel ? apxinf::cuda_new::sampling::argmax_f16_parallel(
              logits,static_cast<int32_t*>(index),static_cast<int>(count),static_cast<const int32_t*>(remap),
              workspace,static_cast<cudaStream_t>(stream))
          : apxinf::cuda_new::sampling::argmax_f16(
              logits,static_cast<int32_t*>(index),static_cast<int>(count),static_cast<const int32_t*>(remap),
              static_cast<cudaStream_t>(stream)), "half argmax workspace");
  });
}
