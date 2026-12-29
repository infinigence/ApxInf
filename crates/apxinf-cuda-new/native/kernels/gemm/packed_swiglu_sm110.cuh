#pragma once

// Bit-preserving BF16 packed gate/up and split down, derived from the
// R229 and R220 kernels. Down can predecode weights before gate/up completes.
// M10 N3072 K768; immutable B is stored in the actual warp-MMA lane order.
// Ten actual X rows and two compressed 12 KiB slots visit shared; decoded B stays in registers. Gate/up each retain a single ordered FP32 accumulator.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <new>
namespace packed_swiglu_gate {
using BF=__nv_bfloat16;
struct Plan { const BF* x; const uint4* w; const unsigned short* lut; };
constexpr int K=768,N=3072,M=10,W=4,G=8;
__device__ __forceinline__ unsigned sm(const void* x){return static_cast<unsigned>(__cvta_generic_to_shared(x));}
__device__ __forceinline__ void mma(float (&c)[4],const unsigned (&a)[4],unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
constexpr int SlotWords=G*W*96;
__device__ __forceinline__ void issue(unsigned* dst,const unsigned* src,unsigned long long* bar){
    unsigned b=sm(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(b),"r"(SlotWords*4) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" :: "r"(sm(dst)),"l"(src),"r"(SlotWords*4),"r"(b) : "memory");
}
__device__ __forceinline__ void await(unsigned long long* bar){
    unsigned ok;const auto since=clock64();do{ asm volatile("{ .reg .pred ready; mbarrier.try_wait.parity.shared::cta.b64 ready,[%1],0; selp.u32 %0,1,0,ready; }" : "=r"(ok) : "r"(sm(bar)) : "memory");if(!ok && clock64()-since>100000000ull)asm volatile("trap;");}while(!ok);
}
template<bool Mixed>
__device__ __forceinline__ void accum(const unsigned* stage,const uint4* raw,const BF (*sx)[K+8],const unsigned* zero8,int group,int w,int lane,unsigned hdr,float (&cg)[4],float (&cu)[4]){
        #pragma unroll
        for(int j=0;j<G;++j){
            const unsigned* slot=stage+(j*W+w)*96;
            uint2 lo;unsigned hi;
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lo.x),"=r"(lo.y) : "r"(sm(slot+lane*2)));
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(hi) : "r"(sm(slot+64+lane)));
            unsigned a[4];uint4 b;unsigned h=__shfl_sync(0xffffffffu,hdr,(group%4)*G+j);
            if(Mixed && (h&0x80000000u)){b=raw[(h&0x7fffffffu)*32+lane];}
            else {
                constexpr unsigned Msk=0x87878787u;
                const unsigned high0=(hi&Msk)+h;
                const unsigned high1=(__funnelshift_r(hi,hi,4)&Msk)+h;
                b=make_uint4(__byte_perm(lo.x,high0,0x5140),__byte_perm(lo.x,high0,0x7362),
                             __byte_perm(lo.y,high1,0x5140),__byte_perm(lo.y,high1,0x7362));
            }
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(((lane&15)<M?sm(&sx[lane&15][16*(group*G+j)+8*(lane>>4)]):sm(zero8))) : "memory");
            mma(cg,a,b.x,b.y);mma(cu,a,b.z,b.w);
        }
}
template<bool Mixed> __device__ __forceinline__ void decode_first(const unsigned* stage,const uint4* raw,int w,int lane,unsigned hdr,uint4 (&first_regs)[G]){
    #pragma unroll
    for(int j=0;j<G;++j){
            const unsigned* slot=stage+(j*W+w)*96;
            uint2 lo;unsigned hi;
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lo.x),"=r"(lo.y) : "r"(sm(slot+lane*2)));
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(hi) : "r"(sm(slot+64+lane)));
            uint4 b;unsigned h=__shfl_sync(0xffffffffu,hdr,j);
            if(Mixed && (h&0x80000000u)){b=raw[(h&0x7fffffffu)*32+lane];}
            else {
                constexpr unsigned Msk=0x87878787u;
                const unsigned high0=(hi&Msk)+h;
                const unsigned high1=(__funnelshift_r(hi,hi,4)&Msk)+h;
                b=make_uint4(__byte_perm(lo.x,high0,0x5140),__byte_perm(lo.x,high0,0x7362),
                             __byte_perm(lo.y,high1,0x5140),__byte_perm(lo.y,high1,0x7362));
            }
        asm volatile("" :: "r"(b.x),"r"(b.y),"r"(b.z),"r"(b.w):"memory"); first_regs[j]=b;
    }
}
__global__ void fill(unsigned short* lut){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    float g=__bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(i)));
    lut[i]=__bfloat16_as_ushort(__float2bfloat16_rn(g/(1.0f+expf(-g))));
}
template<bool Inspect>
__global__ __launch_bounds__(32*W) void gate_up_codec(Plan p,const BF* gb,const BF* ub,BF* y,BF* og,BF* ou){
    __shared__ __align__(16) BF sx[M][K+8];
    __shared__ __align__(16) unsigned zero8[4];
    int t=threadIdx.x, w=t>>5, lane=t&31;
    // Contiguous warp metadata is staged at the single existing X barrier.
    constexpr int Records=96*48*W;
    const auto* header=reinterpret_cast<const unsigned*>(p.w);
    const auto* slots=header+Records;
    __shared__ __align__(128) unsigned stage[2][SlotWords];
    __shared__ __align__(8) unsigned long long bar[48/G], xbar;
    const auto* first=slots+blockIdx.x*(48*W*96);
    if(!t){
        #pragma unroll
        for(int i=0;i<48/G;++i)asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(sm(bar+i)):"memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],10;" :: "r"(sm(&xbar)) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        issue(stage[0],first,bar);
        issue(stage[1],first+SlotWords,bar+1);
    }
    const auto* raw=reinterpret_cast<const uint4*>(slots+96*Records);
    // Lane k owns header k and (if present) k+32 for this output warp.
    const unsigned* wh=header+blockIdx.x*48*W+w;
    unsigned h0=wh[lane*W],h1=lane<16?wh[(32+lane)*W]:0;
    unsigned mask0=__ballot_sync(0xffffffffu,int(h0)<0),mask1=__ballot_sync(0xffffffffu,int(h1)<0);
    // ldmatrix uses an aligned zero vector for its six inactive row addresses, not six rows per K16.
    if(t<4)zero8[t]=0;
    // Header/LUT/packed weights belong to the immutable model; no X read before the dependency wait.
    __syncthreads(); await(bar);
    uint4 first_regs[G];
    if(mask0&255u)decode_first<true>(stage[0],raw,w,lane,h0,first_regs);
    else decode_first<false>(stage[0],raw,w,lane,h0,first_regs);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); __syncthreads();
    if(!t)issue(stage[0],first+2*SlotWords,bar+2);
    // Only packed weights were read above. The captured launch may start
    // before the previous modulation writes the ten input rows.
    cudaGridDependencySynchronize();
    // Each issuing lane contributes one arrival and its own expected byte count.
    if(t<M){
        constexpr unsigned bytes=K*sizeof(BF);const unsigned xb=sm(&xbar);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(xb),"r"(bytes):"memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" :: "r"(sm(&sx[t][0])),"l"(p.x+t*K),"r"(bytes),"r"(xb):"memory");
    }
    await(&xbar); // all ten arrivals AND completed transfers; phase zero -> one
    float cg[4]={},cu[4]={};

    #pragma unroll
    for(int j=0;j<G;++j){unsigned a[4];const uint4 b=first_regs[j];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(((lane&15)<M?sm(&sx[lane&15][16*j+8*(lane>>4)]):sm(zero8))) : "memory");
            mma(cg,a,b.x,b.y);mma(cu,a,b.z,b.w);
    }
    #pragma unroll 1
    for(int group=1;group<48/G;++group){
        await(bar+group);
        const unsigned hdr=group<4?h0:h1, mask=group<4?mask0:mask1;
        if((mask>>((group%4)*G))&255u)accum<true>(stage[group&1],raw,sx,zero8,group,w,lane,hdr,cg,cu);
        else accum<false>(stage[group&1],raw,sx,zero8,group,w,lane,hdr,cg,cu);
        // The other slot is already in flight/ready. No warp may read this one after the handoff.
        if(group+2<48/G){
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");__syncthreads();
            if(!t)issue(stage[group&1],first+(group+2)*SlotWords,bar+group+2);
        }
    }
    // Down may start predecoding its weights while this epilogue writes the product.
    cudaTriggerProgrammaticLaunchCompletion();
    const int n=blockIdx.x*(8*W)+w*8+(lane&3)*2;
    // Four consecutive lanes own the four adjacent pairs of one N8 row.
    unsigned bg,bu;
    asm("ld.global.u32 %0,[%1];":"=r"(bg):"l"(gb+n));
    asm("ld.global.u32 %0,[%1];":"=r"(bu):"l"(ub+n));
    const float gl=__bfloat162float(__ushort_as_bfloat16((unsigned short)bg));
    const float gh=__bfloat162float(__ushort_as_bfloat16((unsigned short)(bg>>16)));
    const float ul=__bfloat162float(__ushort_as_bfloat16((unsigned short)bu));
    const float uh=__bfloat162float(__ushort_as_bfloat16((unsigned short)(bu>>16)));
    #pragma unroll
    for(int i=0;i<2;++i){
        const int row=(lane>>2)+8*i;
        if(row<M){
            unsigned g,u,prod; const int j=2*i;
            // PTX packs its first FP32 operand into the high half. Bias additions stay FP32 RN.
            asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(g):"f"(__fadd_rn(cg[j],gl)),"f"(__fadd_rn(cg[j+1],gh)));
            asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(u):"f"(__fadd_rn(cu[j],ul)),"f"(__fadd_rn(cu[j+1],uh)));
            const unsigned sl=__ldg(p.lut+(g&65535)), sh=__ldg(p.lut+(g>>16));
            asm("mul.rn.bf16x2 %0,%1,%2;":"=r"(prod):"r"(sl|(sh<<16)),"r"(u));
            asm volatile("st.global.u32 [%0],%1;"::"l"(y+((n/8)*M+row)*8+(n%8)),"r"(prod):"memory");
            if constexpr(Inspect){int k=row*N+n;og[k]=__ushort_as_bfloat16((unsigned short)g);og[k+1]=__ushort_as_bfloat16((unsigned short)(g>>16));ou[k]=__ushort_as_bfloat16((unsigned short)u);ou[k+1]=__ushort_as_bfloat16((unsigned short)(u>>16));}
        }
    }
}
}
// Ordered FF-down K1024 split, two adjacent N8 per warp. Decoded B stays in registers.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <new>
namespace packed_swiglu_down {
using BF=__nv_bfloat16;
struct Plan { const BF* x; const uint4* w;  };
constexpr int K=1024,N=768,M=10,W=2,G=8;
__device__ __forceinline__ unsigned sm(const void* x){return static_cast<unsigned>(__cvta_generic_to_shared(x));}
__device__ __forceinline__ void mma(float (&c)[4],const unsigned (&a)[4],unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
constexpr int SlotWords=G*W*96;
__device__ __forceinline__ void issue(unsigned* dst,const unsigned* src,unsigned long long* bar){
    unsigned b=sm(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(b),"r"(SlotWords*4) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" :: "r"(sm(dst)),"l"(src),"r"(SlotWords*4),"r"(b) : "memory");
}
__device__ __forceinline__ void await(unsigned long long* bar){
    unsigned ok;const auto since=clock64();do{ asm volatile("{ .reg .pred ready; mbarrier.try_wait.parity.shared::cta.b64 ready,[%1],0; selp.u32 %0,1,0,ready; }" : "=r"(ok) : "r"(sm(bar)) : "memory");if(!ok && clock64()-since>100000000ull)asm volatile("trap;");}while(!ok);
}
__global__ __launch_bounds__(32*W) void down_codec(Plan p,float* partial){
    __shared__ __align__(16) BF sx[64][2][M][8];
    __shared__ __align__(16) unsigned zero8[4];
    int t=threadIdx.x, w=t>>5, lane=t&31;
    // Contiguous warp metadata is staged at the single existing X barrier.
    constexpr int Records=3*24*64*W;
    __shared__ unsigned meta[64*W];
    const auto* header=reinterpret_cast<const unsigned*>(p.w);
    const auto* slots=header+Records;
    __shared__ __align__(128) unsigned stage[2][SlotWords];
    __shared__ __align__(8) unsigned long long bar[64/G],xb;
    const auto* first=slots+(blockIdx.y*24+blockIdx.x)*(64*W*96);
    if(!t){
        #pragma unroll
        for(int i=0;i<64/G;++i)asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(sm(bar+i)):"memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(sm(&xb)):"memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        issue(stage[0],first,bar);
        issue(stage[1],first+SlotWords,bar+1);
    }
    const auto* raw=reinterpret_cast<const uint4*>(slots+96*Records);
    for(int i=t;i<64*W;i+=32*W)meta[i]=header[(blockIdx.y*24+blockIdx.x)*64*W+i];
    // ldmatrix uses an aligned zero vector for its six inactive row addresses, not six rows per K16.
    if(t<4)zero8[t]=0;
    // No read of the dynamic gate product here. Publish the weight barriers and CTA headers.
    __syncthreads(); await(bar);
    uint4 prefetched[G];
    #pragma unroll
    for(int j=0;j<G;++j){
            const unsigned* slot=stage[0]+(j*W+w)*96;
            uint2 lo;unsigned hi;
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lo.x),"=r"(lo.y) : "r"(sm(slot+lane*2)));
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(hi) : "r"(sm(slot+64+lane)));
            uint4 b;unsigned h=meta[j*W+w];
            if(h&0x80000000u){b=raw[(h&0x7fffffffu)*32+lane];}
            else {
                constexpr unsigned Msk=0x87878787u;
                const unsigned high0=(hi&Msk)+h;
                const unsigned high1=(__funnelshift_r(hi,hi,4)&Msk)+h;
                b=make_uint4(__byte_perm(lo.x,high0,0x5140),__byte_perm(lo.x,high0,0x7362),
                             __byte_perm(lo.y,high1,0x5140),__byte_perm(lo.y,high1,0x7362));
            }
        asm volatile("" :: "r"(b.x),"r"(b.y),"r"(b.z),"r"(b.w) : "memory");
        prefetched[j]=b;
    }
    // Both math warps now own group zero in registers. Recycle its shared slot for group two.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); __syncthreads();
    if(!t)issue(stage[0],first+2*SlotWords,bar+2);
    // Packed B is immutable. Wait for gate/up before the first product load.
    cudaGridDependencySynchronize();
    if(!t){
        constexpr unsigned bytes=M*K*sizeof(BF);const BF* source=p.x+blockIdx.y*(M*K);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(sm(&xb)),"r"(bytes):"memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" :: "r"(sm(sx)),"l"(source),"r"(bytes),"r"(sm(&xb)):"memory");
    }
    await(&xb); // xb already published by the first CTA barrier
    float cg[4]={},cu[4]={};

    #pragma unroll
    for(int j=0;j<G;++j){ unsigned a[4];const uint4 b=prefetched[j];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(((lane&15)<M?sm(&sx[j][lane>>4][lane&15][0]):sm(zero8))) : "memory");
            mma(cg,a,b.x,b.y);mma(cu,a,b.z,b.w);
    }
    #pragma unroll 1
    for(int group=1;group<64/G;++group){
        await(bar+group);
        #pragma unroll
        for(int j=0;j<G;++j){
            const unsigned* slot=stage[group&1]+(j*W+w)*96;
            uint2 lo;unsigned hi;
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lo.x),"=r"(lo.y) : "r"(sm(slot+lane*2)));
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(hi) : "r"(sm(slot+64+lane)));
            unsigned a[4];uint4 b;unsigned h=meta[(group*G+j)*W+w];
            if(h&0x80000000u){b=raw[(h&0x7fffffffu)*32+lane];}
            else {
                constexpr unsigned Msk=0x87878787u;
                const unsigned high0=(hi&Msk)+h;
                const unsigned high1=(__funnelshift_r(hi,hi,4)&Msk)+h;
                b=make_uint4(__byte_perm(lo.x,high0,0x5140),__byte_perm(lo.x,high0,0x7362),
                             __byte_perm(lo.y,high1,0x5140),__byte_perm(lo.y,high1,0x7362));
            }
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(((lane&15)<M?sm(&sx[group*G+j][lane>>4][lane&15][0]):sm(zero8))) : "memory");
            mma(cg,a,b.x,b.y);mma(cu,a,b.z,b.w);
        }
        // The other slot is already in flight/ready. No warp may read this one after the handoff.
        if(group+2<64/G){
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");__syncthreads();
            if(!t)issue(stage[group&1],first+(group+2)*SlotWords,bar+group+2);
        }
    }
    const int n=blockIdx.x*32+w*16+(lane&3)*2;
    #pragma unroll
    for(int j=0;j<4;++j){int row=(lane>>2)+(j>>1)*8,col=n+(j&1);
      if(row<M){int off=(blockIdx.y*M+row)*N+col;partial[off]=cg[j];partial[off+8]=cu[j];}
    }
}
}

namespace packed_swiglu_down {
namespace {

constexpr int kResidualRows = 10;
constexpr int kResidualWidth = 768;
constexpr int kResidualThreads = 128;
constexpr int kPairsPerThread = kResidualWidth / (2 * kResidualThreads);

// Pairing even and odd lanes preserves the original 256-thread RMS tree.
// Deltas 8, 4, 2, 1 within each half warp correspond to the scalar warp's
// deltas 16, 8, 4, 2. Add the odd lane to the even lane last.
__device__ __forceinline__ float reduce_paired_rms(float even, float odd) {
#pragma unroll
    for (int delta = 8; delta > 0; delta >>= 1) {
        even = __fadd_rn(even, __shfl_down_sync(0xffffffff, even, delta, 16));
        odd = __fadd_rn(odd, __shfl_down_sync(0xffffffff, odd, delta, 16));
    }
    return __fadd_rn(even, odd);
}

__device__ __forceinline__ float ordered_down_bias(
    const float* planes, int offset, __nv_bfloat16 bias) {
    constexpr int kPlane = kResidualRows * kResidualWidth;
    const float leading = __fadd_rn(planes[offset], planes[offset + kPlane]);
    const float sum = __fadd_rn(leading, planes[offset + 2 * kPlane]);
    return __fadd_rn(sum, __bfloat162float(bias));
}

// The dense branch and residual are read-only; the Rust launcher allocates
// two distinct outputs while all input leases are still held. Preserve that
// non-aliasing contract to let the compiler schedule the loads and stores.
__global__ void modulate_dense_residual(
    const __nv_bfloat162* __restrict__ residual,
    const __nv_bfloat162* __restrict__ branch,
    const __nv_bfloat162* __restrict__ gate,
    const __nv_bfloat162* __restrict__ scale,
    const __nv_bfloat162* __restrict__ shift,
    __nv_bfloat162* __restrict__ hidden,
    __nv_bfloat162* __restrict__ modulated,
    int cols, float eps) {
    __shared__ float roots[kResidualThreads / 16];
    const int thread = threadIdx.x;
    const int first = blockIdx.x * (cols / 2) + thread;
    float2 values[kPairsPerThread];
    float even = 0.0f, odd = 0.0f;
#pragma unroll
    for (int pair = 0; pair < kPairsPerThread; ++pair) {
        const int offset = first + pair * kResidualThreads;
        const int col = thread + pair * kResidualThreads;
        const auto update = __hmul2_rn(branch[offset], gate[col]);
        const auto next = __hadd2_rn(residual[offset], update);
        hidden[offset] = next;
        const auto value = __bfloat1622float2(next);
        values[pair] = value;
        even = __fmaf_rn(value.x, value.x, even);
        odd = __fmaf_rn(value.y, value.y, odd);
    }
    const float half_warp_sum = reduce_paired_rms(even, odd);
    if ((thread & 15) == 0) roots[thread / 16] = half_warp_sum;
    __syncthreads();

    const int lane = thread & 31;
    float sum = lane < kResidualThreads / 16 ? roots[lane] : 0.0f;
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, delta));
    }
    sum = __shfl_sync(0xffffffff, sum, 0);
    const float inv = rsqrtf(sum / cols + eps);
#pragma unroll
    for (int pair = 0; pair < kPairsPerThread; ++pair) {
        const int offset = first + pair * kResidualThreads;
        const int col = thread + pair * kResidualThreads;
        const auto value = values[pair];
        const auto unit = __float22bfloat162_rn(make_float2(value.x * inv, value.y * inv));
        const auto scaled = __hmul2_rn(unit, scale[col]);
        modulated[offset] = __hadd2_rn(scaled, shift[col]);
    }
}

// The launcher holds leases for all inputs and allocates distinct outputs.
__global__ void modulate_packed_down(
    const __nv_bfloat162* __restrict__ residual,
    const float* __restrict__ planes, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat162* __restrict__ gate,
    const __nv_bfloat162* __restrict__ scale,
    const __nv_bfloat162* __restrict__ shift,
    __nv_bfloat162* __restrict__ hidden,
    __nv_bfloat162* __restrict__ modulated,
    int cols, float eps) {
    __shared__ float roots[kResidualThreads / 16];
    const int thread = threadIdx.x;
    const int first = blockIdx.x * (cols / 2) + thread;
    cudaGridDependencySynchronize();
    float2 values[kPairsPerThread];
    float even = 0.0f, odd = 0.0f;
#pragma unroll
    for (int pair = 0; pair < kPairsPerThread; ++pair) {
        const int offset = first + pair * kResidualThreads;
        const int col = thread + pair * kResidualThreads;
        const float lo = ordered_down_bias(planes, 2 * offset, bias[2 * col]);
        const float hi = ordered_down_bias(planes, 2 * offset + 1, bias[2 * col + 1]);
        const auto branch = __float22bfloat162_rn(make_float2(lo, hi));
        const auto update = __hmul2_rn(branch, gate[col]);
        const auto next = __hadd2_rn(residual[offset], update);
        hidden[offset] = next;
        const auto value = __bfloat1622float2(next);
        values[pair] = value;
        even = __fmaf_rn(value.x, value.x, even);
        odd = __fmaf_rn(value.y, value.y, odd);
    }
    const float half_warp_sum = reduce_paired_rms(even, odd);
    if ((thread & 15) == 0) roots[thread / 16] = half_warp_sum;
    __syncthreads();

    const int lane = thread & 31;
    float sum = lane < kResidualThreads / 16 ? roots[lane] : 0.0f;
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, delta));
    }
    sum = __shfl_sync(0xffffffff, sum, 0);
    const float inv = rsqrtf(sum / cols + eps);
#pragma unroll
    for (int pair = 0; pair < kPairsPerThread; ++pair) {
        const int offset = first + pair * kResidualThreads;
        const int col = thread + pair * kResidualThreads;
        const auto value = values[pair];
        const auto unit = __float22bfloat162_rn(make_float2(value.x * inv, value.y * inv));
        const auto scaled = __hmul2_rn(unit, scale[col]);
        modulated[offset] = __hadd2_rn(scaled, shift[col]);
    }
}

}  // namespace
}  // namespace packed_swiglu_down
