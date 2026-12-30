#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace apxinf::norm::kernels {

template <class T>
__device__ float to_float(T value);

template <>
__device__ inline float to_float(__half value) {
  return __half2float(value);
}

template <>
__device__ inline float to_float(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <class T>
__device__ T from_float(float value);

template <>
__device__ inline __half from_float(float value) {
  return __float2half(value);
}

template <>
__device__ inline __nv_bfloat16 from_float(float value) {
  return __float2bfloat16(value);
}

__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return value;
}

// One block per row; `scratch` must hold blockDim.x / 32 floats. The final
// barrier publishes scratch[0], but does not protect the reads that follow it.
// Callers must consume the result and synchronize all block threads before
// reusing the same scratch storage.
__device__ __forceinline__ float block_sum_parallel_unsafe(float value,
                                                            float* scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  value = warp_sum(value);
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  if (warp == 0) {
    value = lane < warps ? scratch[lane] : 0.0f;
    value = warp_sum(value);
    if (lane == 0) scratch[0] = value;
  }
  __syncthreads();
  return scratch[0];
}

// Every kernel below takes (rows, cols) in that order.  The legacy backend
// carries two same-named overloads that differ only by `int` versus
// `uint32_t`, with the row and column arguments swapped between them; the port
// deliberately keeps a single signature so that mistake cannot recur.

template <class T, bool Silu = false>
__global__ void channel_l2_norm(const T* input, const T* weight, T* output,
                               int rows, int cols, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  float sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float x = to_float(input[int64_t(row) * cols + col]);
    sum = __fadd_rn(sum, __fmul_rn(x, x));
  }
  sum = block_sum_parallel_unsafe(sum, scratch);
  const float norm = to_float(from_float<T>(__fsqrt_rn(sum)));
  const float denominator = to_float(from_float<T>(fmaxf(norm, eps)));
  const float scale = __fsqrt_rn(static_cast<float>(cols));
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t offset = int64_t(row) * cols + col;
    const float divided = to_float(from_float<T>(__fdiv_rn(to_float(input[offset]), denominator)));
    const float scaled = to_float(from_float<T>(__fmul_rn(divided, scale)));
    const T rounded = from_float<T>(__fmul_rn(scaled, to_float(weight[col])));
    if constexpr (Silu) {
      const float value = to_float(rounded);
      output[offset] = from_float<T>(value / (1.0f + expf(-value)));
    } else {
      output[offset] = rounded;
    }
  }
}

// Preserve the 256-thread channel-L2 reduction tree with one warp per row.
// Small row counts use the original kernel to avoid underfilling the GPU.
template <class T, int Cols, bool Silu = false>
__global__ void channel_l2_norm_warp(const T* input, const T* weight,
                                     T* output, int rows, float eps) {
  const int64_t row = int64_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float partial[8];
#pragma unroll
  for (int warp = 0; warp < 8; ++warp) {
    float sum = 0.0f;
    if (warp * 32 < Cols) {
      for (int c = warp * 32 + lane; c < Cols; c += 256) {
        const float x = to_float(input[row * Cols + c]);
        sum = __fadd_rn(sum, __fmul_rn(x, x));
      }
      partial[warp] = warp_sum(sum);
    } else {
      partial[warp] = 0.0f;
    }
  }
  float sum = __fadd_rn(
      __fadd_rn(__fadd_rn(partial[0], partial[4]), __fadd_rn(partial[2], partial[6])),
      __fadd_rn(__fadd_rn(partial[1], partial[5]), __fadd_rn(partial[3], partial[7])));
  sum = __shfl_sync(0xffffffff, sum, 0);
  const float norm = to_float(from_float<T>(__fsqrt_rn(sum)));
  const float denominator = to_float(from_float<T>(fmaxf(norm, eps)));
  const float scale = __fsqrt_rn(static_cast<float>(Cols));
  for (int c = lane; c < Cols; c += 32) {
    const int64_t index = row * Cols + c;
    const float divided = to_float(from_float<T>(__fdiv_rn(to_float(input[index]), denominator)));
    const float scaled = to_float(from_float<T>(__fmul_rn(divided, scale)));
    const T rounded = from_float<T>(__fmul_rn(scaled, to_float(weight[c])));
    if constexpr (Silu) {
      const float value = to_float(rounded);
      output[index] = from_float<T>(value / (1.0f + expf(-value)));
    } else {
      output[index] = rounded;
    }
  }
}

// Four lanes per 96/192-channel row. Packed high shuffle levels and local low
// levels preserve the original warp32 sum and every BF16 rounding boundary.
struct alignas(16) ChannelL2Pack8 { __nv_bfloat16 x[8]; };
template<int Cols>
__global__ void channel_l2_silu_packed_bf16(const __nv_bfloat16* input,const __nv_bfloat16* weight,__nv_bfloat16* output,int rows,float eps){
 static_assert(Cols == 96 || Cols == 192);
 const int64_t row=int64_t(blockIdx.x)*64+threadIdx.x/4;
 const int lane=threadIdx.x%4;
 const unsigned mask=__ballot_sync(0xffffffff,row<rows);
 if(row>=rows)return;
 float x[Cols/32][8],p[Cols/32][8];
 #pragma unroll
 for(int q=0;q<Cols/32;++q){
  auto a=*reinterpret_cast<const ChannelL2Pack8*>(input+row*Cols+q*32+lane*8);
  #pragma unroll
  for(int j=0;j<8;++j){x[q][j]=__bfloat162float(a.x[j]);p[q][j]=__fadd_rn(0.f,__fmul_rn(x[q][j],x[q][j]));}
  #pragma unroll
  for(int off=2;off>0;off/=2){
   #pragma unroll
   for(int j=0;j<8;++j)p[q][j]+=__shfl_down_sync(mask,p[q][j],off,4);
  }
  #pragma unroll
  for(int off=4;off>0;off/=2){
   #pragma unroll
   for(int j=0;j<8-off;++j)p[q][j]+=p[q][j+off];
  }
 }
 float sum;
 if constexpr (Cols == 96) {
  sum=__fadd_rn(__fadd_rn(__fadd_rn(p[0][0],0.f),__fadd_rn(p[2][0],0.f)),__fadd_rn(__fadd_rn(p[1][0],0.f),0.f));
 } else {
  sum=__fadd_rn(__fadd_rn(__fadd_rn(p[0][0],p[4][0]),__fadd_rn(p[2][0],0.f)),__fadd_rn(__fadd_rn(p[1][0],p[5][0]),__fadd_rn(p[3][0],0.f)));
 }
 sum=__shfl_sync(mask,sum,0,4);
 const float norm=__bfloat162float(__float2bfloat16(__fsqrt_rn(sum)));
 const float denominator=__bfloat162float(__float2bfloat16(fmaxf(norm,eps)));
 const float scale=__fsqrt_rn(float(Cols));
 #pragma unroll
 for(int q=0;q<Cols/32;++q){
  auto w=*reinterpret_cast<const ChannelL2Pack8*>(weight+q*32+lane*8);ChannelL2Pack8 out;
  #pragma unroll
  for(int j=0;j<8;++j){
   float divided=__bfloat162float(__float2bfloat16(__fdiv_rn(x[q][j],denominator)));
   float scaled=__bfloat162float(__float2bfloat16(__fmul_rn(divided,scale)));
   float value=__bfloat162float(__float2bfloat16(__fmul_rn(scaled,__bfloat162float(w.x[j]))));
   out.x[j]=__float2bfloat16(value/(1.f+expf(-value)));
  }
  *reinterpret_cast<ChannelL2Pack8*>(output+row*Cols+q*32+lane*8)=out;
 }
}

template<int Cols, bool Residual>
__global__ void channel_l2_silu_update_packed_bf16(const __nv_bfloat16* input,const __nv_bfloat16* bias,const __nv_bfloat16* residual,__nv_bfloat16* hidden,const __nv_bfloat16* weight,__nv_bfloat16* output,int rows,float eps){
 static_assert(Cols == 96 || Cols == 192);
 const int64_t row=int64_t(blockIdx.x)*64+threadIdx.x/4;
 const int lane=threadIdx.x%4;
 const unsigned mask=__ballot_sync(0xffffffff,row<rows);
 if(row>=rows)return;
 float x[Cols/32][8],p[Cols/32][8];
 #pragma unroll
 for(int q=0;q<Cols/32;++q){
  auto a=*reinterpret_cast<const ChannelL2Pack8*>(input+row*Cols+q*32+lane*8);
  ChannelL2Pack8 b{},rv{};
  if(bias)b=*reinterpret_cast<const ChannelL2Pack8*>(bias+q*32+lane*8);
  if constexpr(Residual)rv=*reinterpret_cast<const ChannelL2Pack8*>(residual+row*Cols+q*32+lane*8);
  #pragma unroll
  for(int j=0;j<8;++j){
   float value=__bfloat162float(a.x[j]);
   if(bias)value=__fadd_rn(value,__bfloat162float(b.x[j]));
   a.x[j]=__float2bfloat16_rn(value);
   if constexpr(Residual)a.x[j]=__float2bfloat16_rn(__fadd_rn(__bfloat162float(a.x[j]),__bfloat162float(rv.x[j])));
  }
  *reinterpret_cast<ChannelL2Pack8*>(hidden+row*Cols+q*32+lane*8)=a;
  #pragma unroll
  for(int j=0;j<8;++j){x[q][j]=__bfloat162float(a.x[j]);p[q][j]=__fadd_rn(0.f,__fmul_rn(x[q][j],x[q][j]));}
  #pragma unroll
  for(int off=2;off>0;off/=2){
   #pragma unroll
   for(int j=0;j<8;++j)p[q][j]+=__shfl_down_sync(mask,p[q][j],off,4);
  }
  #pragma unroll
  for(int off=4;off>0;off/=2){
   #pragma unroll
   for(int j=0;j<8-off;++j)p[q][j]+=p[q][j+off];
  }
 }
 float sum;
 if constexpr (Cols == 96) {
  sum=__fadd_rn(__fadd_rn(__fadd_rn(p[0][0],0.f),__fadd_rn(p[2][0],0.f)),__fadd_rn(__fadd_rn(p[1][0],0.f),0.f));
 } else {
  sum=__fadd_rn(__fadd_rn(__fadd_rn(p[0][0],p[4][0]),__fadd_rn(p[2][0],0.f)),__fadd_rn(__fadd_rn(p[1][0],p[5][0]),__fadd_rn(p[3][0],0.f)));
 }
 sum=__shfl_sync(mask,sum,0,4);
 const float norm=__bfloat162float(__float2bfloat16(__fsqrt_rn(sum)));
 const float denominator=__bfloat162float(__float2bfloat16(fmaxf(norm,eps)));
 const float scale=__fsqrt_rn(float(Cols));
 #pragma unroll
 for(int q=0;q<Cols/32;++q){
  auto w=*reinterpret_cast<const ChannelL2Pack8*>(weight+q*32+lane*8);ChannelL2Pack8 out;
  #pragma unroll
  for(int j=0;j<8;++j){
   float divided=__bfloat162float(__float2bfloat16(__fdiv_rn(x[q][j],denominator)));
   float scaled=__bfloat162float(__float2bfloat16(__fmul_rn(divided,scale)));
   float value=__bfloat162float(__float2bfloat16(__fmul_rn(scaled,__bfloat162float(w.x[j]))));
   out.x[j]=__float2bfloat16(value/(1.f+expf(-value)));
  }
  *reinterpret_cast<ChannelL2Pack8*>(output+row*Cols+q*32+lane*8)=out;
 }
}

// Bias-only materialization for the staged fallback; no scratch allocation.
__global__ void channel_bias_bf16(const __nv_bfloat16* input,const __nv_bfloat16* bias,
                                __nv_bfloat16* hidden,int64_t count,int cols) {
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=int64_t(gridDim.x)*blockDim.x) {
  float value=__bfloat162float(input[i]);
  if(bias)value=__fadd_rn(value,__bfloat162float(bias[i%cols]));
  hidden[i]=__float2bfloat16_rn(value);
 }
}
__global__ void channel_bias_packed_bf16(const ChannelL2Pack8* input,const ChannelL2Pack8* bias,
                                       ChannelL2Pack8* hidden,int64_t count,int cols) {
 for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=int64_t(gridDim.x)*blockDim.x) {
  auto a=input[i];ChannelL2Pack8 b{};if(bias)b=bias[i%cols];
  #pragma unroll
  for(int j=0;j<8;++j){float value=__bfloat162float(a.x[j]);if(bias)value=__fadd_rn(value,__bfloat162float(b.x[j]));a.x[j]=__float2bfloat16_rn(value);}
  hidden[i]=a;
 }
}

// One warp per row for the Wan2.2 VAE widths (160/320/640 channels), 16-byte
// packs held in registers across the reduction. With Update, the optional bias
// and residual are applied as `bf16(bf16(input + bias) + residual)` and
// published to `hidden` in the same pass. Normalization keeps every BF16
// rounding boundary of channel_l2_norm; only the FP32 sum order differs.
template <int Cols, bool Update, bool Residual, bool Silu>
__global__ void channel_l2_warp_packed_bf16(
    const __nv_bfloat16* input, const __nv_bfloat16* bias,
    const __nv_bfloat16* residual, __nv_bfloat16* hidden,
    const __nv_bfloat16* weight, __nv_bfloat16* output, int rows, float eps) {
  static_assert(Cols % 8 == 0, "16-byte packs");
  constexpr int P = Cols / 8;
  constexpr int N = (P + 31) / 32;
  const int64_t row = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (row >= rows) return;  // uniform per warp
  const auto* in = reinterpret_cast<const ChannelL2Pack8*>(input) + row * P;
  float x[N][8];
  float sum = 0.0f;
#pragma unroll
  for (int n = 0; n < N; ++n) {
    const int p = lane + n * 32;
#pragma unroll
    for (int j = 0; j < 8; ++j) x[n][j] = 0.0f;
    if (p < P) {
      ChannelL2Pack8 a = in[p];
      if constexpr (Update) {
        ChannelL2Pack8 b{}, r{};
        if (bias) b = reinterpret_cast<const ChannelL2Pack8*>(bias)[p];
        if constexpr (Residual) r = reinterpret_cast<const ChannelL2Pack8*>(residual)[row * P + p];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float v = __bfloat162float(a.x[j]);
          if (bias) v = __bfloat162float(__float2bfloat16_rn(__fadd_rn(v, __bfloat162float(b.x[j]))));
          if constexpr (Residual) v = __fadd_rn(v, __bfloat162float(r.x[j]));
          a.x[j] = __float2bfloat16_rn(v);
        }
        reinterpret_cast<ChannelL2Pack8*>(hidden)[row * P + p] = a;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        x[n][j] = __bfloat162float(a.x[j]);
        sum = __fadd_rn(sum, __fmul_rn(x[n][j], x[n][j]));
      }
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_xor_sync(0xffffffff, sum, offset);
  const float norm = __bfloat162float(__float2bfloat16(__fsqrt_rn(sum)));
  const float denominator = __bfloat162float(__float2bfloat16(fmaxf(norm, eps)));
  const float scale = __fsqrt_rn(static_cast<float>(Cols));
  auto* out = reinterpret_cast<ChannelL2Pack8*>(output) + row * P;
  const auto* w = reinterpret_cast<const ChannelL2Pack8*>(weight);
#pragma unroll
  for (int n = 0; n < N; ++n) {
    const int p = lane + n * 32;
    if (p >= P) continue;
    const ChannelL2Pack8 g = w[p];
    ChannelL2Pack8 o;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float divided = __bfloat162float(__float2bfloat16(__fdiv_rn(x[n][j], denominator)));
      const float scaled = __bfloat162float(__float2bfloat16(__fmul_rn(divided, scale)));
      float value = __bfloat162float(__float2bfloat16(__fmul_rn(scaled, __bfloat162float(g.x[j]))));
      if constexpr (Silu) value = value / (1.0f + expf(-value));
      o.x[j] = __float2bfloat16(value);
    }
    out[p] = o;
  }
}

template <bool Update, bool Residual, bool Silu>
inline bool launch_channel_l2_warp_packed_bf16(
    const __nv_bfloat16* input, const __nv_bfloat16* bias,
    const __nv_bfloat16* residual, __nv_bfloat16* hidden,
    const __nv_bfloat16* weight, __nv_bfloat16* output, int rows, int cols,
    float eps, cudaStream_t stream) {
  const int blocks = (rows - 1) / 8 + 1;
#define APXINF_CHANNEL_L2_WARP(C)                                                   \
  case C:                                                                           \
    channel_l2_warp_packed_bf16<C, Update, Residual, Silu><<<blocks, 256, 0, stream>>>( \
        input, bias, residual, hidden, weight, output, rows, eps);                  \
    return true;
  switch (cols) {
    APXINF_CHANNEL_L2_WARP(160)
    APXINF_CHANNEL_L2_WARP(320)
    APXINF_CHANNEL_L2_WARP(640)
    default:
      return false;
  }
#undef APXINF_CHANNEL_L2_WARP
}

template <class T>
__global__ void rms_norm(const T* input, const T* weight, T* output, int rows,
                         int cols, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float value = to_float(input[static_cast<int64_t>(row) * cols + col]);
    square_sum += value * value;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    output[index] =
        from_float<T>(to_float(input[index]) * inverse_rms * to_float(weight[col]));
  }
}

template <class T, int kPerThread>
__global__ void rms_norm_registered(const T* input, const T* weight, T* output,
                                    int rows, int cols, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int64_t base = static_cast<int64_t>(row) * cols;
  float cached[kPerThread];
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    cached[i] = to_float(input[base + threadIdx.x + i * blockDim.x]);
  }
  float square_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    square_sum += cached[i] * cached[i];
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int64_t index = base + threadIdx.x + i * blockDim.x;
    output[index] = from_float<T>(cached[i] * inverse_rms *
                                  to_float(weight[threadIdx.x + i * blockDim.x]));
  }
}

// Eight independent rows per CTA. Keep the four 32-element partial sums
// and their combination in the same order as the 256-thread RMS kernel.
// Eight BF16 values per lane; preserve the scalar 128-column reduction tree.
// Call only with 16-byte aligned input, weight, and output.
template<int V> struct alignas(V*2) PlainRmsPack { __nv_bfloat16 x[V]; };
template<int V> __global__ void rms_norm_128_packed(const __nv_bfloat16* input,const __nv_bfloat16* weight,__nv_bfloat16* output,int rows,float eps){
 constexpr int W=32/V;
 const int64_t row=int64_t(blockIdx.x)*(256/W)+threadIdx.x/W;
 const int lane=threadIdx.x%W;
 const unsigned mask=__ballot_sync(0xffffffff,row<rows);
 if(row>=rows)return;
 float x[4][V],p[4][V],y[4][V];
 #pragma unroll
 for(int q=0;q<4;++q){
  auto a=*reinterpret_cast<const PlainRmsPack<V>*>(input+row*128+q*32+lane*V);
  #pragma unroll
  for(int j=0;j<V;++j){x[q][j]=__bfloat162float(a.x[j]);p[q][j]=x[q][j]*x[q][j];}
  #pragma unroll
  for(int off=W/2;off>0;off/=2){
   #pragma unroll
   for(int j=0;j<V;++j)p[q][j]+=__shfl_down_sync(mask,p[q][j],off,W);
  }
  #pragma unroll
  for(int off=V/2;off>0;off/=2){
   #pragma unroll
   for(int j=0;j<V-off;++j)p[q][j]+=p[q][j+off];
  }
 }
 float sum=__fadd_rn(__fadd_rn(p[0][0],p[2][0]),__fadd_rn(p[1][0],p[3][0]));
 sum=__shfl_sync(mask,sum,0,W);
 const float inv=rsqrtf(sum/128+eps);
 #pragma unroll
 for(int q=0;q<4;++q){
  auto w=*reinterpret_cast<const PlainRmsPack<V>*>(weight+q*32+lane*V);
  #pragma unroll
  for(int j=0;j<V;++j)y[q][j]=__bfloat162float(__float2bfloat16(x[q][j]*inv*__bfloat162float(w.x[j])));
 }
 #pragma unroll
 for(int q=0;q<4;++q){PlainRmsPack<V> out;
  #pragma unroll
  for(int j=0;j<V;++j)out.x[j]=__float2bfloat16(y[q][j]);
  *reinterpret_cast<PlainRmsPack<V>*>(output+row*128+q*32+lane*V)=out;
 }
}

template <class T>
__global__ void rms_norm_128(const T* input, const T* weight, T* output,
                             int rows, float eps) {
  const int64_t row = int64_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int64_t base = row * 128 + lane;
  const float x0 = to_float(input[base]);
  const float x1 = to_float(input[base + 32]);
  const float x2 = to_float(input[base + 64]);
  const float x3 = to_float(input[base + 96]);
  const float p0 = warp_sum(x0 * x0);
  const float p1 = warp_sum(x1 * x1);
  const float p2 = warp_sum(x2 * x2);
  const float p3 = warp_sum(x3 * x3);
  float sum = __fadd_rn(__fadd_rn(p0, p2), __fadd_rn(p1, p3));
  sum = __shfl_sync(0xffffffff, sum, 0);
  const float inverse_rms = rsqrtf(sum / 128 + eps);
  output[base] = from_float<T>(x0 * inverse_rms * to_float(weight[lane]));
  output[base + 32] = from_float<T>(x1 * inverse_rms * to_float(weight[lane + 32]));
  output[base + 64] = from_float<T>(x2 * inverse_rms * to_float(weight[lane + 64]));
  output[base + 96] = from_float<T>(x3 * inverse_rms * to_float(weight[lane + 96]));
}

template <class T>
__global__ void layer_norm(const T* input, const T* weight, const T* bias,
                           T* output, int rows, int cols, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  float sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x)
    sum += to_float(input[static_cast<int64_t>(row) * cols + col]);
  const float mean = block_sum_parallel_unsafe(sum, scratch) / cols;
  float variance_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float centered =
        to_float(input[static_cast<int64_t>(row) * cols + col]) - mean;
    variance_sum += centered * centered;
  }
  // Finish reading the mean before the variance reduction overwrites scratch.
  __syncthreads();
  const float inverse_std = rsqrtf(
      block_sum_parallel_unsafe(variance_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    output[index] = from_float<T>(
        (to_float(input[index]) - mean) * inverse_std * to_float(weight[col]) +
        to_float(bias[col]));
  }
}

// Grouped gate: retain the BF16 product boundary before residual addition.
__global__ void grouped_gate_residual_bf16(
    const __nv_bfloat16* input, const __nv_bfloat16* residual,
    const __nv_bfloat16* style, __nv_bfloat16* output,
    int64_t count, int cols, int group_rows) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t offset = (i / cols / group_rows * 3 + 2) * cols + i % cols;
    const auto product = __float2bfloat16(__fmul_rn(to_float(input[i]), to_float(style[offset])));
    output[i] = __float2bfloat16(to_float(residual[i]) + to_float(product));
  }
}

__global__ void grouped_gate_residual_bf16_vec8(
    const uint4* input, const uint4* residual, const uint4* style, uint4* output,
    uint32_t vectors, uint32_t cols, uint32_t group_rows) {
  union Pack { uint4 words; unsigned short lanes[8]; };
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < vectors; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint32_t index = static_cast<uint32_t>(i);
    const uint32_t row = index / cols;
    const int64_t offset = (static_cast<int64_t>(row / group_rows) * 3 + 2) * cols + index % cols;
    Pack x, r, g, result;
    // All inputs loaded before storing, including exact in-place aliases.
    x.words = input[i]; r.words = residual[i]; g.words = style[offset];
#pragma unroll
    for (int lane = 0; lane < 8; ++lane) {
      const auto product = __float2bfloat16(__fmul_rn(
          __bfloat162float(__ushort_as_bfloat16(x.lanes[lane])),
          __bfloat162float(__ushort_as_bfloat16(g.lanes[lane]))));
      const auto value = __float2bfloat16(
          __bfloat162float(__ushort_as_bfloat16(r.lanes[lane])) + __bfloat162float(product));
      result.lanes[lane] = __bfloat16_as_ushort(value);
    }
    output[i] = result.words;
  }
}

// Same reduction order as layer_norm, with explicit BF16 affine boundaries.
// Each consecutive group_rows rows reads one [parts, cols] style group.
__global__ void grouped_adaptive_layer_norm_bf16(
    const __nv_bfloat16* input, const __nv_bfloat16* style,
    __nv_bfloat16* output, int rows, int cols, int group_rows, int parts,
    bool shift_first, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int64_t base = static_cast<int64_t>(row) * cols;
  const int64_t style_base = static_cast<int64_t>(row / group_rows) * parts * cols;
  float sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x)
    sum += to_float(input[base + col]);
  const float mean = block_sum_parallel_unsafe(sum, scratch) / cols;
  float variance_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float centered = to_float(input[base + col]) - mean;
    variance_sum += centered * centered;
  }
  __syncthreads();
  const float inverse_std = rsqrtf(
      block_sum_parallel_unsafe(variance_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    // The original unit affine adds +0 after normalization, including signed zero.
    const auto normalized = __float2bfloat16(__fadd_rn(
        (to_float(input[base + col]) - mean) * inverse_std, 0.0f));
    const auto scale = __float2bfloat16(
        to_float(style[style_base + (shift_first ? cols : 0) + col]) + 1.0f);
    const auto product = __float2bfloat16(__fmul_rn(to_float(normalized), to_float(scale)));
    output[base + col] = __float2bfloat16(
        to_float(product) + to_float(style[style_base + (shift_first ? 0 : cols) + col]));
  }
}

template <int V> struct GroupedNormWords;
template <> struct GroupedNormWords<2> { using T = unsigned; };
template <> struct GroupedNormWords<8> { using T = uint4; };
template <int V> union GroupedNormPack {
  typename GroupedNormWords<V>::T words;
  unsigned short lanes[V];
};

template <int V>
__device__ float grouped_norm_packed_reduce(float (&sums)[V], float* scratch) {
#pragma unroll
  for (int delta = 16; delta >= V; delta /= 2) {
#pragma unroll
    for (int j = 0; j < V; ++j)
      sums[j] += __shfl_down_sync(0xffffffff, sums[j], delta / V, 32 / V);
  }
#pragma unroll
  for (int delta = V / 2; delta; delta /= 2) {
#pragma unroll
    for (int j = 0; j < delta; ++j) sums[j] += sums[j + delta];
  }
  if (threadIdx.x % (32 / V) == 0)
    scratch[threadIdx.x / (32 / V)] = sums[0];
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < 8 ? scratch[threadIdx.x] : 0.f;
    v = warp_sum(v);
    if (threadIdx.x == 0) scratch[0] = v;
  }
  __syncthreads();
  return scratch[0];
}

// Two adjacent logical lanes share one thread. Preserve the original 256-lane
// reduction tree while using aligned BF16-pair loads and stores.
__global__ void grouped_gate_residual_layer_norm_packed_bf16(
    const __nv_bfloat16* input, const __nv_bfloat16* residual,
    const __nv_bfloat16* gate, __nv_bfloat16* hidden,
    const __nv_bfloat16* style, __nv_bfloat16* output,
    int group_rows, int parts, bool shift_first, float eps) {
  using B = __nv_bfloat16;
  constexpr int V = 2;
  constexpr int cols = 2048;
  const int row = blockIdx.x, group = row / group_rows;
  const int64_t base = int64_t(row) * cols, style_base = int64_t(group) * parts * cols;
  __shared__ float scratch[8];
  float values[8][V], sums[V] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int col = threadIdx.x * V + i * 256;
    GroupedNormPack<V> x, r, g, h;
    x.words = *reinterpret_cast<const typename GroupedNormWords<V>::T*>(input + base + col);
    r.words = *reinterpret_cast<const typename GroupedNormWords<V>::T*>(residual + base + col);
    g.words = *reinterpret_cast<const typename GroupedNormWords<V>::T*>(gate + (int64_t(group) * 3 + 2) * cols + col);
#pragma unroll
    for (int j = 0; j < V; ++j) {
      B prod = __float2bfloat16(__fmul_rn(
          __bfloat162float(__ushort_as_bfloat16(x.lanes[j])),
          __bfloat162float(__ushort_as_bfloat16(g.lanes[j]))));
      B val = __float2bfloat16(
          __bfloat162float(__ushort_as_bfloat16(r.lanes[j])) + __bfloat162float(prod));
      h.lanes[j] = __bfloat16_as_ushort(val);
      values[i][j] = __bfloat162float(val);
      sums[j] += values[i][j];
    }
    *reinterpret_cast<typename GroupedNormWords<V>::T*>(hidden + base + col) = h.words;
  }
  float mean = grouped_norm_packed_reduce<V>(sums, scratch) / cols;
#pragma unroll
  for (int j = 0; j < V; ++j) sums[j] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int j = 0; j < V; ++j) {
      float x = values[i][j] - mean;
      sums[j] += x * x;
    }
  }
  __syncthreads();
  float inv = rsqrtf(grouped_norm_packed_reduce<V>(sums, scratch) / cols + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int col = threadIdx.x * V + i * 256;
    GroupedNormPack<V> s, b, o;
    s.words = *reinterpret_cast<const typename GroupedNormWords<V>::T*>(style + style_base + (shift_first ? cols : 0) + col);
    b.words = *reinterpret_cast<const typename GroupedNormWords<V>::T*>(style + style_base + (shift_first ? 0 : cols) + col);
#pragma unroll
    for (int j = 0; j < V; ++j) {
      B norm = __float2bfloat16(__fadd_rn((values[i][j] - mean) * inv, 0.f));
      B scale = __float2bfloat16(__bfloat162float(__ushort_as_bfloat16(s.lanes[j])) + 1.f);
      B prod = __float2bfloat16(__fmul_rn(__bfloat162float(norm), __bfloat162float(scale)));
      o.lanes[j] = __bfloat16_as_ushort(__float2bfloat16(
          __bfloat162float(prod) + __bfloat162float(__ushort_as_bfloat16(b.lanes[j]))));
    }
    *reinterpret_cast<typename GroupedNormWords<V>::T*>(output + base + col) = o.words;
  }
}

// Four independent rows per CTA; each warp preserves the original reduction
// tree. Save only the already-rounded BF16 hidden values between passes.
__device__ __forceinline__ float grouped_norm_warp_reduce(float (&sums)[8]) {
#pragma unroll
 for(int delta=16;delta>=8;delta/=2) {
#pragma unroll
  for(int j=0;j<8;++j)sums[j]+=__shfl_down_sync(0xffffffff,sums[j],delta/8,4);
 }
#pragma unroll
 for(int delta=4;delta;delta/=2) {
#pragma unroll
  for(int j=0;j<delta;++j)sums[j]+=sums[j+delta];
 }
 float value=sums[0];
 // The eight original warp leaders occupy lanes0,4,...,28.
#pragma unroll
 for(int delta=16;delta>=4;delta/=2)value+=__shfl_down_sync(0xffffffff,value,delta);
 return __shfl_sync(0xffffffff,value,0);
}
__global__ void grouped_gate_residual_layer_norm_warp_bf16(
    const __nv_bfloat16* input, const __nv_bfloat16* residual,
    const __nv_bfloat16* gate, __nv_bfloat16* hidden,
    const __nv_bfloat16* style, __nv_bfloat16* output,
    int group_rows, int parts, bool shift_first, float eps, int rows) {
  using B = __nv_bfloat16;
  union WarpNormPairPack { uint4 words; unsigned short lanes[8]; __nv_bfloat162 pairs[4]; };
  constexpr int V = 8;
  constexpr int cols = 2048;
  const int lane = threadIdx.x & 31;
  const int64_t row_index = int64_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
  if (row_index >= rows) return;
  const int row = static_cast<int>(row_index), group = row / group_rows;
  const int64_t base = int64_t(row) * cols, style_base = int64_t(group) * parts * cols;

  WarpNormPairPack values[8];
  float sums[V] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int col = lane * V + i * 256;
    WarpNormPairPack x, r, g, h;
    x.words = *reinterpret_cast<const typename GroupedNormWords<V>::T*>(input + base + col);
    r.words = *reinterpret_cast<const typename GroupedNormWords<V>::T*>(residual + base + col);
    g.words = *reinterpret_cast<const typename GroupedNormWords<V>::T*>(gate + (int64_t(group) * 3 + 2) * cols + col);
#pragma unroll
    for (int j = 0; j < V; j += 2) {
      h.pairs[j/2] = __hadd2_rn(r.pairs[j/2], __hmul2_rn(x.pairs[j/2], g.pairs[j/2]));
      sums[j] += __bfloat162float(__ushort_as_bfloat16(h.lanes[j]));
      sums[j+1] += __bfloat162float(__ushort_as_bfloat16(h.lanes[j+1]));
    }
    values[i].words = h.words;
    *reinterpret_cast<typename GroupedNormWords<V>::T*>(hidden + base + col) = h.words;
  }
  float mean = grouped_norm_warp_reduce(sums) / cols;
#pragma unroll
  for (int j = 0; j < V; ++j) sums[j] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int j = 0; j < V; ++j) {
      float x = __bfloat162float(__ushort_as_bfloat16(values[i].lanes[j])) - mean;
      sums[j] += x * x;
    }
  }

  float inv = rsqrtf(grouped_norm_warp_reduce(sums) / cols + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int col = lane * V + i * 256;
    WarpNormPairPack s, b, o;
    s.words = *reinterpret_cast<const typename GroupedNormWords<V>::T*>(style + style_base + (shift_first ? cols : 0) + col);
    b.words = *reinterpret_cast<const typename GroupedNormWords<V>::T*>(style + style_base + (shift_first ? 0 : cols) + col);
#pragma unroll
    for (int j = 0; j < V; j += 2) {
      B n0 = __float2bfloat16(__fadd_rn((__bfloat162float(__ushort_as_bfloat16(values[i].lanes[j])) - mean) * inv, 0.f));
      B n1 = __float2bfloat16(__fadd_rn((__bfloat162float(__ushort_as_bfloat16(values[i].lanes[j+1])) - mean) * inv, 0.f));
      auto norm = __halves2bfloat162(n0,n1);
      auto scale = __hadd2_rn(s.pairs[j/2],__float2bfloat162_rn(1.f));
      o.pairs[j/2] = __hadd2_rn(__hmul2_rn(norm,scale),b.pairs[j/2]);
    }
    *reinterpret_cast<typename GroupedNormWords<V>::T*>(output + base + col) = o.words;
  }
}

__global__ void grouped_adaptive_layer_norm_cached_bf16(
    const __nv_bfloat16* input, const __nv_bfloat16* style,
    __nv_bfloat16* output, int rows, int cols, int group_rows, int parts,
    bool shift_first, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int64_t base = static_cast<int64_t>(row) * cols;
  const int64_t style_base = static_cast<int64_t>(row / group_rows) * parts * cols;
  // Dispatch guarantees cols2048 and blockDim256. Keep the same per-thread
  // summation order as the generic kernel while loading each input only once.
  float values[8];
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    values[i] = to_float(input[base + threadIdx.x + i * 256]);
    sum += values[i];
  }
  const float mean = block_sum_parallel_unsafe(sum, scratch) / cols;
  float variance_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float centered = values[i] - mean;
    variance_sum += centered * centered;
  }
  __syncthreads();
  const float inverse_std = rsqrtf(
      block_sum_parallel_unsafe(variance_sum, scratch) / cols + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = threadIdx.x + i * 256;
    // The original unit affine adds +0 after normalization, including signed zero.
    const auto normalized = __float2bfloat16(__fadd_rn(
        (values[i] - mean) * inverse_std, 0.0f));
    const auto scale = __float2bfloat16(
        to_float(style[style_base + (shift_first ? cols : 0) + col]) + 1.0f);
    const auto product = __float2bfloat16(__fmul_rn(to_float(normalized), to_float(scale)));
    output[base + col] = __float2bfloat16(
        to_float(product) + to_float(style[style_base + (shift_first ? 0 : cols) + col]));
  }
}

// norm_style is [2 * cols]: scale in [0, cols), shift in [cols, 2 * cols).
template <class T>
__global__ void ada_rms_norm(const T* input, const T* norm_style, T* output,
                             int rows, int cols, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float value = to_float(input[static_cast<int64_t>(row) * cols + col]);
    square_sum += value * value;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    const float normalized = to_float(input[index]) * inverse_rms;
    output[index] =
        from_float<T>(normalized * (1.0f + to_float(norm_style[col])) +
                      to_float(norm_style[cols + col]));
  }
}

template <class T>
__global__ void bias_residual(const T* projection, const T* bias,
                              const T* residual, T* output, int64_t count,
                              int cols) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    float value = to_float(projection[index]) + to_float(residual[index]);
    if (bias != nullptr) value += to_float(bias[index % cols]);
    output[index] = from_float<T>(value);
  }
}

// Preserve the observable result of two BF16 kernels (bias, then residual) in
// one launch. The explicit T round-trip is semantically required: folding all
// three operands into one float expression produces different BF16 values at
// rounding boundaries. The L3 contract only registers this kernel for BF16.
template <class T>
__global__ void bias_then_residual(const T* projection, const T* bias,
                                   const T* residual, T* output,
                                   int64_t count, int cols) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    float value = to_float(projection[index]);
    if (bias != nullptr) value += to_float(bias[index % cols]);
    const T biased = from_float<T>(value);
    output[index] =
        from_float<T>(to_float(biased) + to_float(residual[index]));
  }
}

// The combined value is rounded to T in `hidden` and read back before the
// reduction.  The legacy kernel does the same; keeping the round-trip is what
// makes this port bit-comparable against the old backend.
template <class T>
__global__ void bias_residual_rms_norm(const T* projection, const T* bias,
                                       const T* residual, const T* weight,
                                       T* hidden, T* normalized, int rows,
                                       int cols, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    float value = to_float(projection[index]) + to_float(residual[index]);
    if (bias != nullptr) value += to_float(bias[col]);
    const T rounded = from_float<T>(value);
    hidden[index] = rounded;
    const float stored = to_float(rounded);
    square_sum += stored * stored;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    normalized[index] = from_float<T>(to_float(hidden[index]) * inverse_rms *
                                      to_float(weight[col]));
  }
}

// BF16-only fast path for the 2048-wide fused residual-add + RMSNorm the
// Cosmos towers run twice per layer. One 16-byte (8-value) vector per thread:
// 16B vector loads/stores replace scalar BF16 accesses, and the rounded
// residual is kept in registers for the normalization pass instead of being
// re-read from `hidden`. The reduction reads a shared-memory copy of the row
// with the legacy thread->column assignment, so both `hidden` and `normalized`
// are bitwise identical to the generic kernel.
union Bf16Pack8 {
  uint4 vector;
  __nv_bfloat162 pair[4];
};

__global__ void bias_residual_rms_norm_bf16_packed8(
    const __nv_bfloat16* projection, const __nv_bfloat16* bias,
    const __nv_bfloat16* residual, const __nv_bfloat16* weight,
    __nv_bfloat16* hidden, __nv_bfloat16* normalized, int rows, int cols,
    float eps) {
  __shared__ float scratch[32];
  // Staging the rounded row in shared memory lets the reduction keep the
  // legacy thread->column assignment (and therefore the exact FP32 sum tree)
  // while the global traffic stays 16-byte vectorized.
  __shared__ __nv_bfloat16 staged[2048];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int vec = threadIdx.x;
  const int64_t base = static_cast<int64_t>(row) * cols + vec * 8;

  Bf16Pack8 packed_projection;
  Bf16Pack8 packed_residual;
  Bf16Pack8 packed_weight;
  Bf16Pack8 packed_bias;
  packed_projection.vector = *reinterpret_cast<const uint4*>(projection + base);
  packed_residual.vector = *reinterpret_cast<const uint4*>(residual + base);
  packed_weight.vector = *reinterpret_cast<const uint4*>(weight + vec * 8);
  if (bias != nullptr) {
    packed_bias.vector = *reinterpret_cast<const uint4*>(bias + vec * 8);
  }

  Bf16Pack8 rounded;
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    const float2 p = __bfloat1622float2(packed_projection.pair[pair]);
    const float2 r = __bfloat1622float2(packed_residual.pair[pair]);
    float x = p.x + r.x;
    float y = p.y + r.y;
    if (bias != nullptr) {
      const float2 b = __bfloat1622float2(packed_bias.pair[pair]);
      x += b.x;
      y += b.y;
    }
    rounded.pair[pair] = __floats2bfloat162_rn(x, y);
  }
  *reinterpret_cast<uint4*>(hidden + base) = rounded.vector;
  const __nv_bfloat16* rounded_values =
      reinterpret_cast<const __nv_bfloat16*>(&rounded);
#pragma unroll
  for (int i = 0; i < 8; ++i) staged[vec * 8 + i] = rounded_values[i];
  __syncthreads();

  // Same thread->column order as the scalar kernel, so the FP32 partials and
  // the block reduction tree are bitwise identical.
  float square_sum = 0.0f;
#pragma unroll
  for (int round = 0; round < 8; ++round) {
    const float stored =
        __bfloat162float(staged[threadIdx.x + round * blockDim.x]);
    square_sum += stored * stored;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    const float2 stored = __bfloat1622float2(rounded.pair[pair]);
    const float2 w = __bfloat1622float2(packed_weight.pair[pair]);
    rounded.pair[pair] = __floats2bfloat162_rn(
        stored.x * inverse_rms * w.x, stored.y * inverse_rms * w.y);
  }
  *reinterpret_cast<uint4*>(normalized + base) = rounded.vector;

}
// Vector form of the operator above for the decode shapes: one 16-byte load
// per operand per thread and the rounded row kept in registers, so `hidden` is
// written once and never read back.  Requires cols == blockDim.x * 8 and
// 16-byte aligned pointers; the caller checks both.  The squares are summed
// over each thread's eight adjacent columns rather than a strided set, so the
// reduction order differs from the scalar kernel by construction.
__global__ void bias_residual_rms_norm_vec8_bf16(
    const uint4* __restrict__ projection, const uint4* __restrict__ bias,
    const uint4* __restrict__ residual, const uint4* __restrict__ weight,
    uint4* __restrict__ hidden, uint4* __restrict__ normalized, int cols,
    float eps) {
  __shared__ float scratch[32];
  const int64_t base =
      static_cast<int64_t>(blockIdx.x) * (cols >> 3) + threadIdx.x;
  const bool has_bias = bias != nullptr;
  const uint4 packed_projection = projection[base];
  const uint4 packed_residual = residual[base];
  const uint4 packed_weight = weight[threadIdx.x];
  uint4 packed_bias = make_uint4(0, 0, 0, 0);
  if (has_bias) packed_bias = bias[threadIdx.x];
  const __nv_bfloat162* p2 =
      reinterpret_cast<const __nv_bfloat162*>(&packed_projection);
  const __nv_bfloat162* r2 =
      reinterpret_cast<const __nv_bfloat162*>(&packed_residual);
  const __nv_bfloat162* b2 =
      reinterpret_cast<const __nv_bfloat162*>(&packed_bias);
  const __nv_bfloat162* w2 =
      reinterpret_cast<const __nv_bfloat162*>(&packed_weight);
  float cached[8];
  float square_sum = 0.0f;
  uint4 packed_hidden;
  __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&packed_hidden);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 projected = __bfloat1622float2(p2[i]);
    const float2 residual_row = __bfloat1622float2(r2[i]);
    float lo = projected.x + residual_row.x;
    float hi = projected.y + residual_row.y;
    if (has_bias) {
      const float2 bias_row = __bfloat1622float2(b2[i]);
      lo += bias_row.x;
      hi += bias_row.y;
    }
    const __nv_bfloat162 rounded = __floats2bfloat162_rn(lo, hi);
    h2[i] = rounded;
    const float2 stored = __bfloat1622float2(rounded);
    cached[2 * i] = stored.x;
    cached[2 * i + 1] = stored.y;
    square_sum += stored.x * stored.x;
    square_sum += stored.y * stored.y;
  }
  hidden[base] = packed_hidden;
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  uint4 packed_normalized;
  __nv_bfloat162* n2 = reinterpret_cast<__nv_bfloat162*>(&packed_normalized);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 scaled = __bfloat1622float2(w2[i]);
    n2[i] = __floats2bfloat162_rn(cached[2 * i] * inverse_rms * scaled.x,
                                  cached[2 * i + 1] * inverse_rms * scaled.y);
  }
  normalized[base] = packed_normalized;
}

// Each thread owns adjacent even/odd lanes of the scalar kernel below.
// A 16-thread group reproduces one logical warp: offsets 16,8,4,2
// become 8,4,2,1 on each component, then offset 1 is a local add.
// Each warp finishes the same eight-part reduction. Separate scratch
// regions for mean and variance avoid a barrier before reusing storage.
__device__ __forceinline__ float vision_reduce_end(float *partial) {
  __syncthreads();
  const int lane = threadIdx.x & 31;
  float v = lane < 8 ? partial[lane] : 0.f;
  v = warp_sum(v);
  return __shfl_sync(0xffffffff, v, 0);
}

__device__ __forceinline__ float vision_reduce_pair(float2 v, float *partial) {
#pragma unroll
  for (int offset = 8; offset; offset /= 2) {
    v.x += __shfl_down_sync(0xffffffff, v.x, offset, 16);
    v.y += __shfl_down_sync(0xffffffff, v.y, offset, 16);
  }
  if ((threadIdx.x & 15) == 0) partial[threadIdx.x / 16] = v.x + v.y;
  return vision_reduce_end(partial);
}

__global__ void vision_bias_residual_layer_norm_half2(
    const half2* projection, const half2* bias, const half2* residual,
    const half2* weight, const half2* norm_bias, half2* hidden,
    half2* normalized, float eps) {
  constexpr int width = 1152;
  constexpr int threads = 128;
  constexpr int items = (width / 2 + threads - 1) / threads;
  __shared__ float scratch[16];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * (width / 2);
  float2 values[items];
  half2 result[items], scale[items], shift[items];
  float2 sum = {};
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * threads;
    if (col < width / 2) {
      const auto idx = base + col;
      const half2 biased = __hadd2(projection[idx], bias[col]);
      const half2 updated = __hadd2(biased, residual[idx]);
      result[i] = updated;
      scale[i] = weight[col];
      shift[i] = norm_bias[col];
      values[i] = __half22float2(updated);
      sum.x += values[i].x;
      sum.y += values[i].y;
    }
  }
  // Issue all input reads before storing hidden, which may alias residual.
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * threads;
    if (col < width / 2) hidden[base + col] = result[i];
  }
  const float mean = vision_reduce_pair(sum, scratch) / width;
  float2 variance = {};
#pragma unroll
  for (int i = 0; i < items; ++i) {
    if (threadIdx.x + i * threads < width / 2) {
      values[i].x -= mean;
      values[i].y -= mean;
      variance.x += values[i].x * values[i].x;
      variance.y += values[i].y * values[i].y;
    }
  }
  const float inv_std = rsqrtf(vision_reduce_pair(variance, scratch + 8) / width + eps);
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * threads;
    if (col < width / 2) {
      const float2 w = __half22float2(scale[i]);
      const float2 b = __half22float2(shift[i]);
      normalized[base + col] = __floats2half2_rn(
          values[i].x * inv_std * w.x + b.x, values[i].y * inv_std * w.y + b.y);
    }
  }
}

// The FP16 vision tower rounds both additions separately. Keep each
// thread's strided elements live across the original 256-thread reductions.
__global__ void vision_bias_residual_layer_norm_f16(
    const half* projection, const half* bias, const half* residual,
    const half* weight, const half* norm_bias, half* hidden,
    half* normalized, float eps) {
  constexpr int width = 1152;
  constexpr int threads = 256;
  constexpr int items = (width + threads - 1) / threads;
  __shared__ float scratch[threads / 32];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * width;
  float values[items];
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * threads;
    if (col < width) {
      const auto idx = base + col;
      const half biased = __hadd(projection[idx], bias[col]);
      const half updated = __hadd(biased, residual[idx]);
      hidden[idx] = updated;
      values[i] = __half2float(updated);
      sum += values[i];
    }
  }
  const float mean = block_sum_parallel_unsafe(sum, scratch) / width;
  float variance = 0.0f;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    if (threadIdx.x + i * threads < width) {
      values[i] -= mean;
      variance += values[i] * values[i];
    }
  }
  __syncthreads();
  const float inv_std =
      rsqrtf(block_sum_parallel_unsafe(variance, scratch) / width + eps);
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * threads;
    if (col < width) {
      normalized[base + col] = __float2half(
          values[i] * inv_std * __half2float(weight[col]) +
          __half2float(norm_bias[col]));
    }
  }
}

template <class T>
__global__ void bias_residual_layer_norm(const T* projection,
                                         const T* projection_bias,
                                         const T* residual,
                                         const T* norm_weight,
                                         const T* norm_bias, T* hidden,
                                         T* normalized, int rows, int cols,
                                         float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  float sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    float value = to_float(projection[index]) + to_float(residual[index]);
    if (projection_bias != nullptr) value += to_float(projection_bias[col]);
    const T rounded = from_float<T>(value);
    hidden[index] = rounded;
    sum += to_float(rounded);
  }
  const float mean = block_sum_parallel_unsafe(sum, scratch) / cols;
  float variance_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float centered =
        to_float(hidden[static_cast<int64_t>(row) * cols + col]) - mean;
    variance_sum += centered * centered;
  }
  // Finish reading the mean before the variance reduction overwrites scratch.
  __syncthreads();
  const float inverse_std = rsqrtf(
      block_sum_parallel_unsafe(variance_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    normalized[index] = from_float<T>(
        (to_float(hidden[index]) - mean) * inverse_std *
            to_float(norm_weight[col]) +
        to_float(norm_bias[col]));
  }
}

// gate_style is [3 * cols]; the gate is the third segment.
template <class T>
__global__ void ada_gate_residual(const T* projection, const T* residual,
                                  const T* gate_style, T* output,
                                  int64_t count, int cols) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    const int col = static_cast<int>(index % cols);
    output[index] = from_float<T>(
        to_float(residual[index]) +
        to_float(projection[index]) * to_float(gate_style[2 * cols + col]));
  }
}

// Reads the gate from this layer's gate_style and normalizes with the next
// layer's norm_style; see the semantic table in norm_types.h.
template <class T>
__global__ void ada_gate_residual_rms_norm(const T* projection,
                                           const T* residual,
                                           const T* gate_style,
                                           const T* norm_style, T* hidden,
                                           T* normalized, int rows, int cols,
                                           float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    const T rounded = from_float<T>(
        to_float(residual[index]) +
        to_float(projection[index]) * to_float(gate_style[2 * cols + col]));
    hidden[index] = rounded;
    const float value = to_float(rounded);
    square_sum += value * value;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    const float value = to_float(hidden[index]) * inverse_rms;
    normalized[index] =
        from_float<T>(value * (1.0f + to_float(norm_style[col])) +
                      to_float(norm_style[cols + col]));
  }
}

// FP8-output variants preserve the legacy PI0.5 contract: normalization is
// accumulated in FP32 and quantized directly, without materializing and then
// re-reading a full F16 normalized tensor.
__global__ void rms_norm_quant_f16_e4m3(
    const half* input, const half* weight, __nv_fp8_e4m3* output,
    int rows, int cols, float eps, float inverse_scale) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float value = __half2float(input[row * cols + col]);
    square_sum += value * value;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    float value = __half2float(input[row * cols + col]) * inverse_rms *
                  __half2float(weight[col]);
    value = fminf(448.0f, fmaxf(-448.0f, value * inverse_scale));
    output[row * cols + col] = static_cast<__nv_fp8_e4m3>(value);
  }
}

__global__ void layer_norm_quant_f16_e4m3(
    const half* input, const half* weight, const half* bias,
    __nv_fp8_e4m3* output, int rows, int cols, float eps,
    float inverse_scale) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  float sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x)
    sum += __half2float(input[row * cols + col]);
  const float mean = block_sum_parallel_unsafe(sum, scratch) / cols;
  float variance_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float centered = __half2float(input[row * cols + col]) - mean;
    variance_sum += centered * centered;
  }
  __syncthreads();
  const float inverse_std = rsqrtf(
      block_sum_parallel_unsafe(variance_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    float value = (__half2float(input[row * cols + col]) - mean) * inverse_std;
    value = value * __half2float(weight[col]) + __half2float(bias[col]);
    value = fminf(448.0f, fmaxf(-448.0f, value * inverse_scale));
    output[row * cols + col] = static_cast<__nv_fp8_e4m3>(value);
  }
}

__global__ void ada_rms_norm_quant_f16_e4m3(
    const half* input, const half* style, __nv_fp8_e4m3* output,
    int rows, int cols, float eps, float inverse_scale) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float value = __half2float(input[row * cols + col]);
    square_sum += value * value;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float normalized =
        __half2float(input[row * cols + col]) * inverse_rms;
    float value = normalized * (1.0f + __half2float(style[col])) +
                  __half2float(style[cols + col]);
    value = fminf(448.0f, fmaxf(-448.0f, value * inverse_scale));
    output[row * cols + col] = static_cast<__nv_fp8_e4m3>(value);
  }
}

__global__ void bias_residual_rms_norm_quant_f16_e4m3(
    const half* projection, const half* bias, const half* residual,
    const half* weight, half* hidden, __nv_fp8_e4m3* normalized,
    int rows, int cols, float eps, float inverse_scale) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    float value =
        __half2float(projection[index]) + __half2float(residual[index]);
    if (bias != nullptr) value += __half2float(bias[col]);
    const half rounded = __float2half(value);
    hidden[index] = rounded;
    value = __half2float(rounded);
    square_sum += value * value;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    float value = __half2float(hidden[index]) * inverse_rms *
                  __half2float(weight[col]);
    value = fminf(448.0f, fmaxf(-448.0f, value * inverse_scale));
    normalized[index] = static_cast<__nv_fp8_e4m3>(value);
  }
}

__global__ void bias_residual_layer_norm_quant_f16_e4m3(
    const half* projection, const half* projection_bias, const half* residual,
    const half* norm_weight, const half* norm_bias, half* hidden,
    __nv_fp8_e4m3* normalized, int rows, int cols, float eps,
    float inverse_scale) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  float sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    float value =
        __half2float(projection[index]) + __half2float(residual[index]);
    if (projection_bias != nullptr)
      value += __half2float(projection_bias[col]);
    const half rounded = __float2half(value);
    hidden[index] = rounded;
    sum += __half2float(rounded);
  }
  const float mean = block_sum_parallel_unsafe(sum, scratch) / cols;
  float variance_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float centered =
        __half2float(hidden[static_cast<int64_t>(row) * cols + col]) - mean;
    variance_sum += centered * centered;
  }
  __syncthreads();
  const float inverse_std = rsqrtf(
      block_sum_parallel_unsafe(variance_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    float value = (__half2float(hidden[index]) - mean) * inverse_std;
    value = value * __half2float(norm_weight[col]) +
            __half2float(norm_bias[col]);
    value = fminf(448.0f, fmaxf(-448.0f, value * inverse_scale));
    normalized[index] = static_cast<__nv_fp8_e4m3>(value);
  }
}

__global__ void ada_gate_residual_rms_norm_quant_f16_e4m3(
    const half* projection, const half* residual, const half* gate_style,
    const half* norm_style, half* hidden, __nv_fp8_e4m3* normalized,
    int rows, int cols, float eps, float inverse_scale) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    const float gate = __half2float(gate_style[2 * cols + col]);
    const half rounded = __float2half(
        __half2float(residual[index]) + __half2float(projection[index]) * gate);
    hidden[index] = rounded;
    const float value = __half2float(rounded);
    square_sum += value * value;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    float value = __half2float(hidden[index]) * inverse_rms;
    value = value * (1.0f + __half2float(norm_style[col])) +
            __half2float(norm_style[cols + col]);
    value = fminf(448.0f, fmaxf(-448.0f, value * inverse_scale));
    normalized[index] = static_cast<__nv_fp8_e4m3>(value);
  }
}

// Exact [10, 1024] action specialization from the legacy production path.
// It retains the same 256-lane reduction tree while caching rounded hidden
// values and storing four E4M3 outputs per thread.
__global__ void ada_gate_residual_rms_norm_quant_f16_e4m3_10x1024(
    const half* projection, const half* residual, const half* gate_style,
    const half* norm_style, half* hidden, __nv_fp8_e4m3* normalized,
    float eps, float inverse_scale) {
  constexpr int cols = 1024;
  __shared__ float scratch[32];
  __shared__ half cached[cols];
  const int row = blockIdx.x;
  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    const float gate = __half2float(gate_style[2 * cols + col]);
    const half rounded = __float2half(
        __half2float(residual[index]) + __half2float(projection[index]) * gate);
    hidden[index] = rounded;
    cached[col] = rounded;
    const float value = __half2float(rounded);
    square_sum += value * value;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);

  union Half4 {
    uint2 packed;
    half values[4];
  };
  union Bytes4 {
    uint32_t packed;
    uint8_t values[4];
  };
  const int col = threadIdx.x * 4;
  Half4 h;
  Half4 scale;
  Half4 shift;
  h.packed = *reinterpret_cast<const uint2*>(cached + col);
  scale.packed = *reinterpret_cast<const uint2*>(norm_style + col);
  shift.packed = *reinterpret_cast<const uint2*>(norm_style + cols + col);
  Bytes4 output;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float value = __half2float(h.values[i]) * inverse_rms;
    value = value * (1.0f + __half2float(scale.values[i])) +
            __half2float(shift.values[i]);
    value = fminf(448.0f, fmaxf(-448.0f, value * inverse_scale));
    const __nv_fp8_e4m3 quantized = static_cast<__nv_fp8_e4m3>(value);
    output.values[i] = *reinterpret_cast<const uint8_t*>(&quantized);
  }
  *reinterpret_cast<uint32_t*>(normalized + row * cols + col) = output.packed;
}

/* Global response normalization. One block owns the whole [rows, cols]
 * activation (the speech models run batch size one). style holds gamma then
 * beta. Each intermediate is rounded to the input dtype, matching the
 * materialized reference tensor graph. The eps 1e-6f is part of the kernel's
 * arithmetic, not the spec eps binding. */

// Static shared-memory scratch used by the GRN kernel's block reduction
// below; `shared_total[32]` must be sized to match. CUDA counts static and
// dynamic shared memory against the same default 48 KiB per-block limit, so
// the dynamic `column_norm` allocation must reserve these bytes for it.
constexpr int64_t kGrnReductionSharedBytes =
    32 * static_cast<int64_t>(sizeof(float));
// Largest activation width whose dynamic `column_norm` buffer
// (`cols * sizeof(float)`) still fits the default per-block limit alongside
// the static scratch. Host-side guards must match this value.
constexpr int64_t kGrnMaxCols =
    (48 * 1024 - kGrnReductionSharedBytes) / static_cast<int64_t>(sizeof(float));

template <class T>
__global__ void grn(const T* input, const T* style, T* output, int64_t rows,
                    int cols) {
  extern __shared__ float column_norm[];
  float local_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    float lane_sum[4];
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int64_t base = lane; base < rows; base += 16) {
#pragma unroll
        for (int part = 0; part < 4; ++part) {
          const int64_t row = base + part * 4;
          if (row < rows) {
            const float value = to_float(input[row * cols + col]);
            partial[part] = __fadd_rn(partial[part], __fmul_rn(value, value));
          }
        }
      }
      lane_sum[lane] = __fadd_rn(
          __fadd_rn(__fadd_rn(partial[0], partial[1]), partial[2]), partial[3]);
    }
    const float sum = __fadd_rn(__fadd_rn(lane_sum[0], lane_sum[2]),
                                __fadd_rn(lane_sum[1], lane_sum[3]));
    const float norm = to_float(from_float<T>(sqrtf(sum)));
    column_norm[col] = norm;
    local_sum += norm;
  }

  __shared__ float shared_total[32];  // sized by kGrnReductionSharedBytes above
  float warp_sum = local_sum;
  for (int offset = 16; offset > 0; offset >>= 1) {
    warp_sum += __shfl_down_sync(0xFFFFFFFFu, warp_sum, offset);
  }
  const int warp = threadIdx.x >> 5;
  const int lanes = (blockDim.x + 31) >> 5;
  if ((threadIdx.x & 31) == 0) shared_total[warp] = warp_sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int i = 0; i < lanes; ++i) total += shared_total[i];
    shared_total[0] = total;
  }
  __syncthreads();
  const float mean = to_float(from_float<T>(to_float(from_float<T>(
      shared_total[0] / static_cast<float>(cols))) + 1e-6f));

  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float scale = to_float(from_float<T>(column_norm[col] / mean));
    const float gamma = to_float(style[col]);
    const float beta = to_float(style[cols + col]);
    for (int64_t row = 0; row < rows; ++row) {
      const int64_t index = row * cols + col;
      const float value = to_float(input[index]);
      const float normalized = to_float(from_float<T>(value * scale));
      const float weighted = to_float(from_float<T>(gamma * normalized));
      const float shifted = to_float(from_float<T>(weighted + beta));
      output[index] = from_float<T>(shifted + value);
    }
  }
}

struct ColumnMoments {
  float mean, m2, count;
};

__device__ inline ColumnMoments combine_column_moments(
    ColumnMoments a, ColumnMoments b) {
  if (a.count == 0.0f) return b;
  if (b.count == 0.0f) return a;
  const float delta = b.mean - a.mean;
  const float count = a.count + b.count;
  const float ratio = b.count / count;
  return {a.mean + delta * ratio,
          a.m2 + b.m2 + delta * delta * a.count * ratio, count};
}

__device__ inline ColumnMoments warp_column_moments(ColumnMoments value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    const ColumnMoments other = {
        __shfl_down_sync(0xFFFFFFFFu, value.mean, offset),
        __shfl_down_sync(0xFFFFFFFFu, value.m2, offset),
        __shfl_down_sync(0xFFFFFFFFu, value.count, offset)};
    value = combine_column_moments(value, other);
  }
  return value;
}

/* Per-column mean/variance over FP32 moments followed by an explicit
 * input-dtype statistics boundary. One block per column; style holds scale
 * then shift. */
template <class T>
__global__ void column_norm_input_statistics(
    const T* input, const T* style, T* output, int64_t rows, int cols, float eps) {
  __shared__ ColumnMoments partial[16];
  __shared__ float scale, shift;
  const int col = blockIdx.x;
  ColumnMoments value = {0.0f, 0.0f, 0.0f};
  int64_t count = 0;
  for (int64_t row = threadIdx.x; row < rows; row += blockDim.x) {
    const float x = to_float(input[row * cols + col]);
    const float delta = x - value.mean;
    ++count;
    const float mean = value.mean + delta / static_cast<float>(count);
    value = {mean, value.m2 + delta * (x - mean), static_cast<float>(count)};
  }
  value = warp_column_moments(value);
  if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = value;
  __syncthreads();
  if (blockDim.x > 32) {
    value = threadIdx.x < blockDim.x / 32
        ? partial[threadIdx.x] : ColumnMoments{0.0f, 0.0f, 0.0f};
    if (threadIdx.x < 32) value = warp_column_moments(value);
  }
  if (threadIdx.x == 0) {
    const float mean = to_float(from_float<T>(value.mean));
    const float rounded_eps = to_float(from_float<T>(eps));
    const float rstd = to_float(from_float<T>(
        rsqrtf(value.m2 / value.count + rounded_eps)));
    scale = rstd * to_float(style[col]);
    shift = -scale * mean + to_float(style[cols + col]);
  }
  __syncthreads();
  for (int64_t row = threadIdx.x; row < rows; row += blockDim.x) {
    const int64_t index = row * cols + col;
    output[index] = from_float<T>(scale * to_float(input[index]) + shift);
  }
}

// Warp-per-row FP8-output variants of the kernels above, for kernels
// launched with 256 threads per row, cols % 8 == 0, cols <= 8 * 32 *
// kVectors and 16-byte aligned rows. They are bitwise equal to the generic
// kernels.
//
// Lane L owns the 16-byte vectors L, L + 32, ... of the row, i.e. columns
// 8L + i + 256 j. Those are exactly the columns generic thread t = 8L + i
// visits (t, t + 256, ...), so the lane's eight per-i partial sums in
// ascending j are the generic threads' partial sums, and warp_row_sum
// replays the generic warp_sum / block_sum_parallel_unsafe tree over those
// 256 values addition by addition. Elementwise values use the generic
// expressions unchanged. One warp per row keeps many rows in flight per SM
// without block barriers.
namespace warp_row {

constexpr int kVectors = 8;  // most 16-byte vectors per lane (cols <= 2048)
constexpr int kRowsPerBlock = 4;
constexpr unsigned kFull = 0xffffffffu;

struct alignas(16) Half8 {
  half2 h[4];
};

__device__ __forceinline__ void to_float8(const Half8& in, float out[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i] = __low2float(in.h[i]);
    out[2 * i + 1] = __high2float(in.h[i]);
  }
}

// One 128-bit load / store per vector (a Half8 copy would split into four
// 32-bit accesses).
__device__ __forceinline__ Half8 load8(const half* row, int vector) {
  const uint4 bits = reinterpret_cast<const uint4*>(row)[vector];
  Half8 out;
  out.h[0] = *reinterpret_cast<const half2*>(&bits.x);
  out.h[1] = *reinterpret_cast<const half2*>(&bits.y);
  out.h[2] = *reinterpret_cast<const half2*>(&bits.z);
  out.h[3] = *reinterpret_cast<const half2*>(&bits.w);
  return out;
}

__device__ __forceinline__ void store8(half* row, int vector,
                                       const Half8& value) {
  uint4 bits;
  bits.x = *reinterpret_cast<const unsigned*>(&value.h[0]);
  bits.y = *reinterpret_cast<const unsigned*>(&value.h[1]);
  bits.z = *reinterpret_cast<const unsigned*>(&value.h[2]);
  bits.w = *reinterpret_cast<const unsigned*>(&value.h[3]);
  reinterpret_cast<uint4*>(row)[vector] = bits;
}

__device__ __forceinline__ __nv_fp8_e4m3 quantize(float value,
                                                  float inverse_scale) {
  value = fminf(448.0f, fmaxf(-448.0f, value * inverse_scale));
  return static_cast<__nv_fp8_e4m3>(value);
}

__device__ __forceinline__ void store_fp8x8(__nv_fp8_e4m3* row, int vector,
                                            const __nv_fp8_e4m3 value[8]) {
  uint2 packed;
  packed.x = value[0].__x | (value[1].__x << 8) | (value[2].__x << 16) |
             (static_cast<unsigned>(value[3].__x) << 24);
  packed.y = value[4].__x | (value[5].__x << 8) | (value[6].__x << 16) |
             (static_cast<unsigned>(value[7].__x) << 24);
  reinterpret_cast<uint2*>(row)[vector] = packed;
}

// The generic 256-thread block sum of the partials of threads 8L + i
// (partial[i] on lane L), returned on every lane.
__device__ __forceinline__ float warp_row_sum(const float partial[8]) {
  // warp_sum offset 16 and 8: generic lane x pairs with x + 16 (two lanes
  // up here) and then with x + 8 (one lane up).
  float b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float a = partial[i] + __shfl_down_sync(kFull, partial[i], 2);
    b[i] = a + __shfl_down_sync(kFull, a, 1);
  }
  // Offsets 4, 2, 1 stay within the lane; valid on lanes 4w (warp w).
  const float c0 = b[0] + b[4], c1 = b[1] + b[5];
  const float c2 = b[2] + b[6], c3 = b[3] + b[7];
  const float warp_total = (c0 + c2) + (c1 + c3);
  // Block level: warp 0 sums scratch[0..7] padded with zeros; adding the
  // zeros leaves each value unchanged, so the tree is (e_x + e_{x+4}), then
  // pairs two apart, then the last pair.
  float f = warp_total + __shfl_down_sync(kFull, warp_total, 16);
  f = f + __shfl_down_sync(kFull, f, 8);
  f = f + __shfl_down_sync(kFull, f, 4);
  return __shfl_sync(kFull, f, 0);
}

}  // namespace warp_row

// The kernels below are templated on V, the 16-byte vectors per lane
// (ceil(cols / 256)), and keep the row as packed halves: every cached value
// is an F16 (an input element or the rounded hidden value), so converting it
// to float on each use gives the same float as converting it once. Both keep
// the register count low enough for every row of a prefill to be resident in
// one wave.

template <int V>
__device__ __forceinline__ float warp_row_square_sum(const warp_row::Half8 (&row)[V],
                                                     int lane, int vectors) {
  using namespace warp_row;
  float partial[8] = {};
#pragma unroll
  for (int j = 0; j < V; ++j) {
    if (lane + 32 * j >= vectors) continue;
    float x[8];
    to_float8(row[j], x);
#pragma unroll
    for (int i = 0; i < 8; ++i) partial[i] += x[i] * x[i];
  }
  return warp_row_sum(partial);
}

// Mean and inverse standard deviation of the cached row, as the generic
// layer-norm kernels compute them.
template <int V>
__device__ __forceinline__ void warp_row_layer_stats(
    const warp_row::Half8 (&row)[V], int lane, int vectors, int cols,
    float eps, float& mean, float& inverse_std) {
  using namespace warp_row;
  float partial[8] = {};
#pragma unroll
  for (int j = 0; j < V; ++j) {
    if (lane + 32 * j >= vectors) continue;
    float x[8];
    to_float8(row[j], x);
#pragma unroll
    for (int i = 0; i < 8; ++i) partial[i] += x[i];
  }
  mean = warp_row_sum(partial) / cols;
#pragma unroll
  for (int i = 0; i < 8; ++i) partial[i] = 0.0f;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    if (lane + 32 * j >= vectors) continue;
    float x[8];
    to_float8(row[j], x);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float centered = x[i] - mean;
      partial[i] += centered * centered;
    }
  }
  inverse_std = rsqrtf(warp_row_sum(partial) / cols + eps);
}

template <int V>
__device__ __forceinline__ void warp_row_load(const half* row_ptr, int lane,
                                              int vectors,
                                              warp_row::Half8 (&row)[V]) {
  using namespace warp_row;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    const int vector = lane + 32 * j;
    if (vector < vectors) row[j] = load8(row_ptr, vector);
  }
}

// hidden = round_f16(projection + residual [+ bias]) as in the generic
// kernels; the rounded values become the cached row. The projection and
// residual loads of the row are issued before the first use so they are all
// in flight.
template <int V>
__device__ __forceinline__ void warp_row_bias_residual(
    const half* projection, const half* bias, const half* residual,
    half* hidden, int64_t offset, int lane, int vectors,
    warp_row::Half8 (&row)[V]) {
  using namespace warp_row;
  Half8 q[V];
  warp_row_load<V>(projection + offset, lane, vectors, row);
  warp_row_load<V>(residual + offset, lane, vectors, q);
#pragma unroll
  for (int j = 0; j < V; ++j) {
    const int vector = lane + 32 * j;
    if (vector >= vectors) continue;
    float pf[8], qf[8], bf[8];
    to_float8(row[j], pf);
    to_float8(q[j], qf);
    if (bias != nullptr) to_float8(load8(bias, vector), bf);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float lo = pf[2 * i] + qf[2 * i];
      float hi = pf[2 * i + 1] + qf[2 * i + 1];
      if (bias != nullptr) {
        lo += bf[2 * i];
        hi += bf[2 * i + 1];
      }
      row[j].h[i] = __halves2half2(__float2half(lo), __float2half(hi));
    }
    store8(hidden + offset, vector, row[j]);
  }
}

template <int V>
__device__ __forceinline__ void warp_row_store_rms(
    const warp_row::Half8 (&row)[V], const half* weight, float inverse_rms,
    float inverse_scale, __nv_fp8_e4m3* out_row, int lane, int vectors) {
  using namespace warp_row;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    const int vector = lane + 32 * j;
    if (vector >= vectors) continue;
    float x[8], w[8];
    to_float8(row[j], x);
    to_float8(load8(weight, vector), w);
    __nv_fp8_e4m3 q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      q[i] = quantize(x[i] * inverse_rms * w[i], inverse_scale);
    store_fp8x8(out_row, vector, q);
  }
}

template <int V>
__device__ __forceinline__ void warp_row_store_layer(
    const warp_row::Half8 (&row)[V], const half* weight, const half* bias,
    float mean, float inverse_std, float inverse_scale,
    __nv_fp8_e4m3* out_row, int lane, int vectors) {
  using namespace warp_row;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    const int vector = lane + 32 * j;
    if (vector >= vectors) continue;
    float x[8], w[8], b[8];
    to_float8(row[j], x);
    to_float8(load8(weight, vector), w);
    to_float8(load8(bias, vector), b);
    __nv_fp8_e4m3 q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float value = (x[i] - mean) * inverse_std;
      value = value * w[i] + b[i];
      q[i] = quantize(value, inverse_scale);
    }
    store_fp8x8(out_row, vector, q);
  }
}

template <int V>
__global__ void rms_norm_quant_f16_e4m3_warp(
    const half* input, const half* weight, __nv_fp8_e4m3* output,
    int rows, int cols, float eps, float inverse_scale) {
  using namespace warp_row;
  const int lane = threadIdx.x & 31;
  const int row_index = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row_index >= rows) return;
  const int vectors = cols / 8;
  const int64_t offset = static_cast<int64_t>(row_index) * cols;
  Half8 row[V];
  warp_row_load<V>(input + offset, lane, vectors, row);
  const float inverse_rms =
      rsqrtf(warp_row_square_sum<V>(row, lane, vectors) / cols + eps);
  warp_row_store_rms<V>(row, weight, inverse_rms, inverse_scale,
                        output + offset, lane, vectors);
}

template <int V>
__global__ void layer_norm_quant_f16_e4m3_warp(
    const half* input, const half* weight, const half* bias,
    __nv_fp8_e4m3* output, int rows, int cols, float eps,
    float inverse_scale) {
  using namespace warp_row;
  const int lane = threadIdx.x & 31;
  const int row_index = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row_index >= rows) return;
  const int vectors = cols / 8;
  const int64_t offset = static_cast<int64_t>(row_index) * cols;
  Half8 row[V];
  warp_row_load<V>(input + offset, lane, vectors, row);
  float mean, inverse_std;
  warp_row_layer_stats<V>(row, lane, vectors, cols, eps, mean, inverse_std);
  warp_row_store_layer<V>(row, weight, bias, mean, inverse_std, inverse_scale,
                          output + offset, lane, vectors);
}

template <int V>
__global__ void bias_residual_rms_norm_quant_f16_e4m3_warp(
    const half* projection, const half* bias, const half* residual,
    const half* weight, half* hidden, __nv_fp8_e4m3* normalized,
    int rows, int cols, float eps, float inverse_scale) {
  using namespace warp_row;
  const int lane = threadIdx.x & 31;
  const int row_index = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row_index >= rows) return;
  const int vectors = cols / 8;
  const int64_t offset = static_cast<int64_t>(row_index) * cols;
  Half8 row[V];
  warp_row_bias_residual<V>(projection, bias, residual, hidden, offset, lane,
                            vectors, row);
  const float inverse_rms =
      rsqrtf(warp_row_square_sum<V>(row, lane, vectors) / cols + eps);
  warp_row_store_rms<V>(row, weight, inverse_rms, inverse_scale,
                        normalized + offset, lane, vectors);
}

template <int V>
__global__ void bias_residual_layer_norm_quant_f16_e4m3_warp(
    const half* projection, const half* projection_bias, const half* residual,
    const half* norm_weight, const half* norm_bias, half* hidden,
    __nv_fp8_e4m3* normalized, int rows, int cols, float eps,
    float inverse_scale) {
  using namespace warp_row;
  const int lane = threadIdx.x & 31;
  const int row_index = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row_index >= rows) return;
  const int vectors = cols / 8;
  const int64_t offset = static_cast<int64_t>(row_index) * cols;
  Half8 row[V];
  warp_row_bias_residual<V>(projection, projection_bias, residual, hidden,
                            offset, lane, vectors, row);
  float mean, inverse_std;
  warp_row_layer_stats<V>(row, lane, vectors, cols, eps, mean, inverse_std);
  warp_row_store_layer<V>(row, norm_weight, norm_bias, mean, inverse_std,
                          inverse_scale, normalized + offset, lane, vectors);
}

struct alignas(16) NormBf16Pack8 {
  __nv_bfloat162 pairs[4];
};

__global__ void bias_residual_bf16_vec8(
    const NormBf16Pack8* projection, const NormBf16Pack8* bias,
    const NormBf16Pack8* residual, NormBf16Pack8* output,
    int64_t vec_count, int vec_cols) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  if (bias == nullptr) {
    for (; index < vec_count; index += stride) {
      const NormBf16Pack8 proj = projection[index];
      const NormBf16Pack8 res = residual[index];
      NormBf16Pack8 out;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 fp = __bfloat1622float2(proj.pairs[k]);
        const float2 fr = __bfloat1622float2(res.pairs[k]);
        out.pairs[k] = __floats2bfloat162_rn(fp.x + fr.x, fp.y + fr.y);
      }
      output[index] = out;
    }
  } else {
    for (; index < vec_count; index += stride) {
      const NormBf16Pack8 proj = projection[index];
      const NormBf16Pack8 res = residual[index];
      const NormBf16Pack8 b = bias[index % vec_cols];
      NormBf16Pack8 out;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 fp = __bfloat1622float2(proj.pairs[k]);
        const float2 fr = __bfloat1622float2(res.pairs[k]);
        const float2 fb = __bfloat1622float2(b.pairs[k]);
        out.pairs[k] = __floats2bfloat162_rn(
            fp.x + fr.x + fb.x, fp.y + fr.y + fb.y);
      }
      output[index] = out;
    }
  }
}

template <int kVecsPerThread, bool kFullRow>
__global__ void rms_norm_bf16_vec8_cached(
    const NormBf16Pack8* input, const NormBf16Pack8* weight,
    NormBf16Pack8* output, int rows, int vec_cols, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int cols = vec_cols * 8;
  const int64_t row_vec_base = static_cast<int64_t>(row) * vec_cols;
  float vals[kVecsPerThread * 8];
  float square_sum = 0.0f;
#pragma unroll
  for (int v = 0; v < kVecsPerThread; ++v) {
    const int vec_col = threadIdx.x + v * static_cast<int>(blockDim.x);
    if (kFullRow || vec_col < vec_cols) {
      const NormBf16Pack8 in_pack = input[row_vec_base + vec_col];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(in_pack.pairs[k]);
        vals[v * 8 + k * 2] = f.x;
        vals[v * 8 + k * 2 + 1] = f.y;
        square_sum += f.x * f.x + f.y * f.y;
      }
    }
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
#pragma unroll
  for (int v = 0; v < kVecsPerThread; ++v) {
    const int vec_col = threadIdx.x + v * static_cast<int>(blockDim.x);
    if (kFullRow || vec_col < vec_cols) {
      const NormBf16Pack8 w_pack = weight[vec_col];
      NormBf16Pack8 out_pack;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 fw = __bfloat1622float2(w_pack.pairs[k]);
        out_pack.pairs[k] = __floats2bfloat162_rn(
            vals[v * 8 + k * 2] * inverse_rms * fw.x,
            vals[v * 8 + k * 2 + 1] * inverse_rms * fw.y);
      }
      output[row_vec_base + vec_col] = out_pack;
    }
  }
}

__global__ void rms_norm_bf16_vec8_strided(
    const NormBf16Pack8* input, const NormBf16Pack8* weight,
    NormBf16Pack8* output, int rows, int vec_cols, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int cols = vec_cols * 8;
  const int64_t row_vec_base = static_cast<int64_t>(row) * vec_cols;
  float square_sum = 0.0f;
  for (int vec_col = threadIdx.x; vec_col < vec_cols; vec_col += blockDim.x) {
    const NormBf16Pack8 in_pack = input[row_vec_base + vec_col];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(in_pack.pairs[k]);
      square_sum += f.x * f.x + f.y * f.y;
    }
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  for (int vec_col = threadIdx.x; vec_col < vec_cols; vec_col += blockDim.x) {
    const NormBf16Pack8 in_pack = input[row_vec_base + vec_col];
    const NormBf16Pack8 w_pack = weight[vec_col];
    NormBf16Pack8 out_pack;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fi = __bfloat1622float2(in_pack.pairs[k]);
      const float2 fw = __bfloat1622float2(w_pack.pairs[k]);
      out_pack.pairs[k] = __floats2bfloat162_rn(
          fi.x * inverse_rms * fw.x, fi.y * inverse_rms * fw.y);
    }
    output[row_vec_base + vec_col] = out_pack;
  }
}

template <int kVecsPerThread, bool kFullRow>
__global__ void bias_residual_rms_norm_bf16_vec8_cached(
    const NormBf16Pack8* projection, const NormBf16Pack8* bias,
    const NormBf16Pack8* residual, const NormBf16Pack8* weight,
    NormBf16Pack8* hidden, NormBf16Pack8* normalized, int rows, int vec_cols,
    float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int cols = vec_cols * 8;
  const int64_t row_vec_base = static_cast<int64_t>(row) * vec_cols;
  float vals[kVecsPerThread * 8];
  float square_sum = 0.0f;
#pragma unroll
  for (int v = 0; v < kVecsPerThread; ++v) {
    const int vec_col = threadIdx.x + v * static_cast<int>(blockDim.x);
    if (kFullRow || vec_col < vec_cols) {
      const NormBf16Pack8 proj = projection[row_vec_base + vec_col];
      const NormBf16Pack8 res = residual[row_vec_base + vec_col];
      NormBf16Pack8 b{};
      if (bias != nullptr) b = bias[vec_col];
      NormBf16Pack8 h_pack;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 fp = __bfloat1622float2(proj.pairs[k]);
        const float2 fr = __bfloat1622float2(res.pairs[k]);
        float sum_x = fp.x + fr.x;
        float sum_y = fp.y + fr.y;
        if (bias != nullptr) {
          const float2 fb = __bfloat1622float2(b.pairs[k]);
          sum_x += fb.x;
          sum_y += fb.y;
        }
        const __nv_bfloat162 hp = __floats2bfloat162_rn(sum_x, sum_y);
        h_pack.pairs[k] = hp;
        const float2 fh = __bfloat1622float2(hp);
        vals[v * 8 + k * 2] = fh.x;
        vals[v * 8 + k * 2 + 1] = fh.y;
        square_sum += fh.x * fh.x + fh.y * fh.y;
      }
      hidden[row_vec_base + vec_col] = h_pack;
    }
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
#pragma unroll
  for (int v = 0; v < kVecsPerThread; ++v) {
    const int vec_col = threadIdx.x + v * static_cast<int>(blockDim.x);
    if (kFullRow || vec_col < vec_cols) {
      const NormBf16Pack8 w_pack = weight[vec_col];
      NormBf16Pack8 out_pack;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 fw = __bfloat1622float2(w_pack.pairs[k]);
        out_pack.pairs[k] = __floats2bfloat162_rn(
            vals[v * 8 + k * 2] * inverse_rms * fw.x,
            vals[v * 8 + k * 2 + 1] * inverse_rms * fw.y);
      }
      normalized[row_vec_base + vec_col] = out_pack;
    }
  }
}

__global__ void bias_residual_rms_norm_bf16_vec8_strided(
    const NormBf16Pack8* projection, const NormBf16Pack8* bias,
    const NormBf16Pack8* residual, const NormBf16Pack8* weight,
    NormBf16Pack8* hidden, NormBf16Pack8* normalized, int rows, int vec_cols,
    float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int cols = vec_cols * 8;
  const int64_t row_vec_base = static_cast<int64_t>(row) * vec_cols;
  float square_sum = 0.0f;
  for (int vec_col = threadIdx.x; vec_col < vec_cols; vec_col += blockDim.x) {
    const NormBf16Pack8 proj = projection[row_vec_base + vec_col];
    const NormBf16Pack8 res = residual[row_vec_base + vec_col];
    NormBf16Pack8 b{};
    if (bias != nullptr) b = bias[vec_col];
    NormBf16Pack8 h_pack;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fp = __bfloat1622float2(proj.pairs[k]);
      const float2 fr = __bfloat1622float2(res.pairs[k]);
      float sum_x = fp.x + fr.x;
      float sum_y = fp.y + fr.y;
      if (bias != nullptr) {
        const float2 fb = __bfloat1622float2(b.pairs[k]);
        sum_x += fb.x;
        sum_y += fb.y;
      }
      const __nv_bfloat162 hp = __floats2bfloat162_rn(sum_x, sum_y);
      h_pack.pairs[k] = hp;
      const float2 fh = __bfloat1622float2(hp);
      square_sum += fh.x * fh.x + fh.y * fh.y;
    }
    hidden[row_vec_base + vec_col] = h_pack;
  }
  const float inverse_rms =
      rsqrtf(block_sum_parallel_unsafe(square_sum, scratch) / cols + eps);
  for (int vec_col = threadIdx.x; vec_col < vec_cols; vec_col += blockDim.x) {
    const NormBf16Pack8 h_pack = hidden[row_vec_base + vec_col];
    const NormBf16Pack8 w_pack = weight[vec_col];
    NormBf16Pack8 out_pack;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fh = __bfloat1622float2(h_pack.pairs[k]);
      const float2 fw = __bfloat1622float2(w_pack.pairs[k]);
      out_pack.pairs[k] = __floats2bfloat162_rn(
          fh.x * inverse_rms * fw.x, fh.y * inverse_rms * fw.y);
    }
    normalized[row_vec_base + vec_col] = out_pack;
  }
}

}  // namespace apxinf::norm::kernels
