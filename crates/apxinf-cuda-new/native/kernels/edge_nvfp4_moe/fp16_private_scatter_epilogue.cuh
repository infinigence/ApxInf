/***************************************************************************************************
 * Copyright (c) 2023 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#include "cutlass/epilogue/collective/sm100_epilogue_nosmem.hpp"
namespace cutlass::epilogue::collective {
template<class T> struct GroupScatterUnwrap;
template<class Tile,class C,class SC,class D,class SD,class Fn,class Copy,class AC,class AD>
struct GroupScatterUnwrap<CollectiveEpilogue<Sm100PtrArrayNoSmemWarpSpecialized,Tile,C,SC,D,SD,Fn,Copy,AC,AD>> {
 using Op=cutlass::epilogue::thread::LinearCombination<D,1,float,float,cutlass::epilogue::thread::ScaleType::OnlyAlphaScaling,cutlass::FloatRoundStyle::round_to_nearest,D>;
 using Type=CollectiveEpilogue<Sm100PtrArrayNoSmem,Tile,C,SC,D,SD,Op,Copy,AC,AD,void>;
};
template<class Base>struct GroupPrivateScatter:Base {
 struct SharedStorage:Base::SharedStorage {alignas(16) unsigned short tile[128*128];};
 using ElementAccumulator=typename Base::ElementAccumulator;
 using ElementD=typename Base::ElementD;
 using CopyOpT2R=typename Base::CopyOpT2R;
 using AlignmentD=typename Base::AlignmentD;
 struct Arguments:Base::Arguments {const int* permutation=nullptr;const float* route=nullptr;const float* alpha=nullptr;const float* down=nullptr;const int* tile_group=nullptr;};
 using Params=Arguments;
 Params const& sp;
 template<class Shape>static Params to_underlying_arguments(Shape const&,Arguments const&a,void*){return a;}
 CUTLASS_DEVICE GroupPrivateScatter(Params const&p,SharedStorage&s):Base(p,s),sp(p){}
 template<bool ReuseTmem=false,class Pipe,class State,class PShape,class Tile,class Coord,class AE,class AL>
 CUTLASS_DEVICE auto operator()(Pipe pipe,State state,PShape problem,Tile tile,Coord coord,cute::Tensor<AE,AL>const&acc,SharedStorage&ss){
  using namespace cute;
  if(get<2>(problem)>0)pipe.consumer_wait(state);
  const int group=get<3>(coord);
  auto pmnl=make_shape(get<0>(problem),get<1>(problem),1);auto cmnl=make_coord(get<0>(coord),get<1>(coord),0);auto ctiler=take<0,2>(tile);
  auto md=make_tensor(make_gmem_ptr(sp.ptr_D[group]),pmnl,append<3>(sp.dD[group],_0{}));
  auto gd=local_tile(md,ctiler,cmnl);
  auto t2r=make_tmem_copy(CopyOpT2R{},tensor<0>(acc));auto thread=t2r.get_slice(threadIdx.x%size(t2r));
  auto td=thread.partition_D(gd);auto ra=make_tensor<ElementAccumulator>(shape(td));
  auto id=make_identity_tensor(pmnl);auto ci=local_tile(id,ctiler,cmnl);auto tc=thread.partition_D(ci);
  constexpr auto common=decltype(max_common_layout(ra.layout(),td.layout())){};
  constexpr int V=cute::min(AlignmentD{},size(common));
  auto ta=acc(make_coord(_,_),_0{},_0{});auto tsa=thread.partition_S(ta);copy(t2r,tsa,ra);
  cutlass::arch::fence_view_async_tmem_load();pipe.consumer_release(state);++state;
  const int base_row=get<0>(coord)*128,base_col=get<1>(coord)*128;
  const int row0=get<0>(tc(0));const int map0=row0<get<0>(problem)?sp.permutation[group*128+row0]:-1;
  const int expert=sp.tile_group[group];
  const float alpha=map0>=0?__fmul_rn(__fmul_rn(sp.alpha[expert],sp.route[map0]),sp.down[expert]):0.f;
  CUTLASS_PRAGMA_UNROLL
  for(int i=0;i<size(ra);++i){
   auto cc=tc(i);int row=get<0>(cc)-base_row,col=get<1>(cc)-base_col;
   __half h=__float2half_rn(__fmul_rn(alpha,float(ra(i))));h=__hadd_rn(h,__float2half_rn(0.f));
   ss.tile[row*128+(col^((row&31)*2))]=__half_as_ushort(h);
  }
  asm volatile("bar.sync 15, 128;" ::: "memory");
  for(int v=int(threadIdx.x)%128;v<128*16;v+=128){
   int row=v/16,col=(v%16)*8,global_row=base_row+row;
   if(global_row<get<0>(problem)&&base_col+col<get<1>(problem)){
    int map=sp.permutation[group*128+global_row];if(map>=0){
     unsigned w[4];
     CUTLASS_PRAGMA_UNROLL
     for(int j=0;j<4;++j)w[j]=unsigned(ss.tile[row*128+((col+j*2)^((row&31)*2))])|(unsigned(ss.tile[row*128+((col+j*2+1)^((row&31)*2))])<<16);
     uint4 packed=make_uint4(w[0],w[1],w[2],w[3]);
     *reinterpret_cast<uint4*>(sp.ptr_D[group]+static_cast<long long>(map)*get<1>(problem)+base_col+col)=packed;
    }
   }
  }
  asm volatile("bar.sync 15, 128;" ::: "memory");
  return make_tuple(state);
 }
};
}
