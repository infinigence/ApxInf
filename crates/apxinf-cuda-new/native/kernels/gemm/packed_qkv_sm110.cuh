#pragma once

// Lossless BF16 QKV projection with packed weights and three separate outputs.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace apxinf::cuda_new::packed_qkv {
using BF=__nv_bfloat16;
struct Plan { const BF* x; const uint4* w; };
constexpr int K=768,M=10,W=2,G=8;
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
__device__ __forceinline__ void accum(const unsigned* stage,const uint4* raw,const BF (*sx)[2][M][8],const unsigned* zero8,int group,int w,int lane,unsigned hdr,float (&cg)[4],float (&cu)[4]){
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
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(((lane&15)<M?sm(&sx[group*G+j][lane>>4][lane&15][0]):sm(zero8))) : "memory");
            mma(cg,a,b.x,b.y);mma(cu,a,b.z,b.w);
        }
}
__global__ __launch_bounds__(32*W) void qkv_reg(Plan p,const BF* bias,BF* q,BF* key,BF* v){
    __shared__ __align__(16) BF sx[48][2][M][8];
    __shared__ __align__(16) unsigned zero8[4];
    int t=threadIdx.x, w=t>>5, lane=t&31;
    // Contiguous warp metadata is staged at the single existing X barrier.
    constexpr int Records=72*48*W;
    const auto* header=reinterpret_cast<const unsigned*>(p.w);
    const auto* slots=header+Records;
    __shared__ __align__(128) unsigned stage[2][SlotWords];
    __shared__ __align__(8) unsigned long long bar[48/G];
    const auto* first=slots+blockIdx.x*(48*W*96);
    if(!t){
        #pragma unroll
        for(int i=0;i<48/G;++i)asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(sm(bar+i)):"memory");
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
    for(int i=t;i<M*K/8;i+=32*W){
        int row=i/(K/8), v=i%(K/8);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm(&sx[v>>1][v&1][row][0])),"l"(p.x+row*K+v*8):"memory");
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float cg[4]={},cu[4]={};

    #pragma unroll 1
    for(int group=0;group<48/G;++group){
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
    // Two neighboring N8 fragments per warp; no packed QKV output or copy of V.
    int col0=blockIdx.x*32+w*16+(lane&3)*2;
    BF* dest=col0<768?q:(col0<1536?key:v);
    #pragma unroll
    for(int j=0;j<4;++j){int row=(lane>>2)+(j>>1)*8,col=col0+(j&1);
        if(row<M){int out=row*768+(col%768);
          dest[out]=__float2bfloat16_rn(__fadd_rn(cg[j],__bfloat162float(bias[col])));
          dest[out+8]=__float2bfloat16_rn(__fadd_rn(cu[j],__bfloat162float(bias[col+8])));
        }
    }
}
}
