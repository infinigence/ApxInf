// Copyright 2026 ApxInf contributors.
#pragma once
#include <cfloat>
namespace fused_route_producer {
__device__ void route_top8_single_warp(const __half* __restrict__ logits,int* __restrict__ ids,float* __restrict__ weights,int tokens,bool renormalize){
 constexpr int token=0; int lane=threadIdx.x%32;
 __shared__ float probabilities[1][256];
 constexpr int warp=0;float values[8],maximum=-FLT_MAX;uint32_t keys[8];
 #pragma unroll
 for(int piece=0;piece<8;piece++){
  int expert=piece*32+lane;float value=__half2float(logits[token*256+expert]);values[piece]=value;unsigned bits=__half_as_ushort(logits[token*256+expert]);
  if(value==0.f)bits=0;
  unsigned rank=isnan(value)?0u:((bits&0x8000u)?((~bits)&0xffffu):(bits^0x8000u));
  keys[piece]=(rank<<9)|(256-expert);
  float peak=fmaxf(value,-FLT_MAX);
  #pragma unroll
  for(int off=16;off>0;off>>=1)peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,off));
  peak=__shfl_sync(0xffffffffu,peak,0);maximum=piece==0?peak:fmaxf(maximum,peak);
 }
 #pragma unroll
 for(int piece=0;piece<8;piece++)probabilities[warp][piece*32+lane]=expf(values[piece]-maximum);
 __syncwarp();float denominator=0.f;if(lane==0){for(int i=0;i<256;i++)denominator+=probabilities[warp][i];}denominator=__shfl_sync(0xffffffffu,denominator,0);
 float selected[8],sum=0.f;int indices[8];
 #pragma unroll
 for(int slot=0;slot<8;slot++){
  uint32_t local=0;
  #pragma unroll
  for(int piece=0;piece<8;piece++)local=keys[piece]>local?keys[piece]:local;
  uint32_t best=__reduce_max_sync(0xffffffffu,local);int index=256-int(best&511u);
  #pragma unroll
  for(int piece=0;piece<8;piece++)if(keys[piece]==best)keys[piece]=0;
  if(lane==0){indices[slot]=index;selected[slot]=probabilities[warp][index]/denominator;sum+=selected[slot];}
 }
 if(lane==0){for(int slot=0;slot<8;slot++){ids[token*8+slot]=indices[slot];weights[token*8+slot]=renormalize?selected[slot]/sum:selected[slot];}}
}


__global__ void fused_route_setup_kernel(const __half* logits,int* expert_ids,float* expert_weights,int tokens,int experts,int top_k,bool renormalize,const Storage* input,const float* expert_scales,int* permuted_idx,int* tile_group,int* tile_limit,int* num_tiles,uint32_t* output_fp4,uint8_t* output_sf){
 const int expert=threadIdx.x;
 // A single CTA covers all 256 experts plus the top-k warp. Only
 // unconditional scale equality makes the packed input independent of IDs.
 __shared__ int selected[8];
 const float base_scale = expert_scales[0];
 const bool uniform = !__syncthreads_or(
     expert < 256 && __float_as_uint(expert_scales[expert]) != __float_as_uint(base_scale));
 if (expert >= 256) {
   route_top8_single_warp(logits,selected,expert_weights,1,renormalize);
 } else if (uniform) {
   quantize_row<8>(input,2048,base_scale,output_fp4,output_sf);
 }
 __syncthreads();
 if (expert >= 256) return;
  if(expert<8){
    const int id=selected[expert];expert_ids[expert]=id;int rank=0;
    #pragma unroll
    for(int slot=0;slot<8;slot++)rank+=selected[slot]<id;
    tile_group[rank]=id;tile_limit[rank]=rank*128+1;permuted_idx[rank*128]=expert;
    if(expert==0)num_tiles[0]=8;
  }
  if (uniform) return;
  const int lane=threadIdx.x&31;
  const float global=expert_scales[selected[lane&7]];
  const unsigned bits=__float_as_uint(global);
  const unsigned first=__shfl_sync(0xffffffff,bits,0);
  const bool same=__all_sync(0xffffffff,bits==first);
  if(same)quantize_row<8>(input,2048,__uint_as_float(first),output_fp4,output_sf);
  else {
    const int slot=threadIdx.x/32;
    const float global_scale=expert_scales[selected[slot]];
    const float inverse_global=1.f/fmaxf(global_scale,kSfScaleEpsilon);
    for(int column=lane;column<256;column+=32){
      const Bf16Vector vector=*reinterpret_cast<const Bf16Vector*>(input+column*8);
      StoragePair local=__habs2(vector.values[0]);
      #pragma unroll
      for(int i=1;i<4;i++)local=__hmax2(local,__habs2(vector.values[i]));
      local=__hmax2(local,__shfl_xor_sync(0xffffffff,local,1));
      const float maximum=Precision::load(__hmax(local.x,local.y));
      const float sf_value=inverse_global*(maximum*reciprocal_approx(6.f));
      const __nv_fp8_e4m3 sf(sf_value);const float sf_back=static_cast<float>(sf);
      const float scale=maximum!=0.f?reciprocal_approx(sf_back*global_scale):0.f;
      float2 values[4];
      #pragma unroll
      for(int i=0;i<4;i++){values[i]=Precision::pair(vector.values[i]);values[i].x*=scale;values[i].y*=scale;}
      output_fp4[slot*256+column]=pack_e2m1(values);
      if((column&1)==0)output_sf[slot*128+column/2]=sf.__x;
    }
  }

}


}
