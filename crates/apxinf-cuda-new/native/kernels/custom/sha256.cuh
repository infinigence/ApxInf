#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace apxinf::metadata::kernels {

// SHA-256 round constants from FIPS 180-4, section 4.2.2.
static __device__ __constant__ uint32_t SHA256_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

constexpr size_t SHA256_CHUNK_BYTES = 1024;
constexpr size_t SHA256_BYTES = 32;

__device__ __forceinline__ uint32_t rotate_right(uint32_t x, unsigned bits) {
  return __funnelshift_r(x, x, bits);
}

__device__ __forceinline__ void sha256_compress(uint32_t (&state)[8], uint32_t (&words)[16]) {
  uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  #pragma unroll 64
  for (int i = 0; i < 64; ++i) {
    const int slot = i % 16;
    if (i >= 16) {
      const auto x = words[(i - 15) % 16];
      const auto y = words[(i - 2) % 16];
      words[slot] += words[(i - 7) % 16] +
          (rotate_right(x, 7) ^ rotate_right(x, 18) ^ (x >> 3)) +
          (rotate_right(y, 17) ^ rotate_right(y, 19) ^ (y >> 10));
    }
    const uint32_t t1 = h + (rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25)) +
        ((e & f) ^ (~e & g)) + SHA256_K[i] + words[slot];
    const uint32_t t2 = (rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22)) +
        ((a & b) ^ (a & c) ^ (b & c));
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

__global__ void sha256_chunks(const uint8_t* input, size_t bytes, uint32_t* output) {
  const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t start = index * SHA256_CHUNK_BYTES;
  if (start >= bytes) return;
  const size_t remaining = bytes - start;
  const size_t size = remaining < SHA256_CHUNK_BYTES ? remaining : SHA256_CHUNK_BYTES;
  input += start;

  uint32_t state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                       0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  uint32_t words[16];
  const size_t full_blocks = size / 64;
  const bool aligned = reinterpret_cast<uintptr_t>(input) % alignof(uint32_t) == 0;
  for (size_t block = 0; block < full_blocks; ++block) {
    #pragma unroll
    for (int word = 0; word < 16; ++word) {
      const auto* p = input + 64 * block + 4 * word;
      words[word] = aligned ? __byte_perm(*reinterpret_cast<const uint32_t*>(p), 0, 0x0123) :
          (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
    }
    sha256_compress(state, words);
  }

  // Append the SHA-256 marker and bit length. A tail of 56–63 bytes
  // needs an additional block. Read only bytes within the logical extent.
  const size_t tail = size % 64;
  input += full_blocks * 64;
  #pragma unroll
  for (int word = 0; word < 16; ++word) {
    uint32_t value = 0;
    #pragma unroll
    for (int byte = 0; byte < 4; ++byte) {
      const size_t i = 4 * word + byte;
      value = (value << 8) | (i < tail ? input[i] : (i == tail ? 0x80 : 0));
    }
    words[word] = value;
  }
  if (tail >= 56) {
    sha256_compress(state, words);
    #pragma unroll
    for (int word = 0; word < 16; ++word) words[word] = 0;
  }
  words[15] = static_cast<uint32_t>(size * 8);
  sha256_compress(state, words);
  #pragma unroll
  for (int word = 0; word < 8; ++word) {
    output[8 * index + word] = __byte_perm(state[word], 0, 0x0123);
  }
}

template<int ElementBytes, bool Half = false>
__global__ void flag_nonfinite(const uint8_t* input, size_t elements, uint32_t* flag) {
  bool invalid = false;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elements; i += size_t(gridDim.x) * blockDim.x) {
    const auto* value = input + i * ElementBytes;
    if constexpr (Half) {
      invalid |= (value[1] & 0x7c) == 0x7c;
    } else {
      invalid |= (value[ElementBytes - 1] & 0x7f) == 0x7f &&
                 (value[ElementBytes - 2] & 0x80) != 0;
    }
  }
  if (__syncthreads_or(invalid) && threadIdx.x == 0) atomicOr(flag, 1u);
}

}  // namespace apxinf::metadata::kernels
