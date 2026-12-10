#pragma once
namespace apxinf_native_bf16_detail {
CUTLASS_DEVICE uint32_t native_relu2_from_rounded(uint32_t q) {
  union PackedBits { uint32_t bits; __nv_bfloat162 value; CUTLASS_DEVICE PackedBits(uint32_t b):bits(b){} } input(q), zero(0), clamped(0);
  clamped.value = __hmax2(input.value, zero.value);
  uint32_t result;
  asm("mul.rn.bf16x2 %0, %1, %1;" : "=r"(result) : "r"(clamped.bits));
  return result;
}
}
