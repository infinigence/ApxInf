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

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <vector>
#include <cstdint>
#include <algorithm>
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/util/packed_stride.hpp"

#define CK(x) do{auto ck_status_=(x);if(ck_status_!=cudaSuccess){printf("CUDAerror %d %s\n",__LINE__,cudaGetErrorString(ck_status_));exit(1);}}while(0)
#include "fp16_private_scatter_epilogue.cuh"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "fp16_private_scatter_adapter.cuh"
namespace apxinf_moe_fp16_private_scatter {
using namespace cute;

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementD = cutlass::half_t;
using ElementAcc = float;

// Both operands are K-contiguous: A is [M, K] row-major and B is the
// checkpoint's native [N, K], described to CUTLASS as a column-major [K, N].
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;

constexpr int kAlignA = 32;
constexpr int kAlignB = 32;
constexpr int kAlignD = 8;


using MmaTile=Shape<_128,_128,_256>;using Cluster=Shape<_1,_1,_1>;
using SeedEpilogue=typename cutlass::epilogue::collective::CollectiveBuilder<
 cutlass::arch::Sm100,cutlass::arch::OpClassTensorOp,MmaTile,Cluster,
 cutlass::epilogue::collective::EpilogueTileAuto,float,float,void,LayoutD*,8,ElementD,LayoutD*,8,
 cutlass::epilogue::PtrArrayNoSmemWarpSpecialized1Sm>::CollectiveOp;
using BaseEpilogue=typename cutlass::epilogue::collective::GroupScatterUnwrap<SeedEpilogue>::Type;
using Epilogue=cutlass::epilogue::collective::detail::PrivateScatterAdapter<cutlass::epilogue::collective::GroupPrivateScatter<BaseEpilogue>>;
using Mainloop=typename cutlass::gemm::collective::CollectiveBuilder<
 cutlass::arch::Sm100,cutlass::arch::OpClassBlockScaledTensorOp,ElementA,LayoutA*,32,ElementB,LayoutB*,32,
 float,MmaTile,Cluster,cutlass::gemm::collective::StageCount<3>,
 cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmBlockScaledSm100>::CollectiveOp;
using PS=cute::Shape<int,int,int>;
using Universal=cutlass::gemm::kernel::GemmUniversal<cutlass::gemm::GroupProblemShape<PS>,Mainloop,Epilogue>;
using Gemm=cutlass::gemm::device::GemmUniversalAdapter<Universal>;
using SA=typename Mainloop::InternalStrideA;using SB=typename Mainloop::InternalStrideB;
using SD=cute::remove_pointer_t<typename Epilogue::StrideD>;
using LA=typename Mainloop::InternalLayoutSFA;using LB=typename Mainloop::InternalLayoutSFB;
using SF=typename ElementA::ScaleFactorType;using FP4=typename ElementA::DataType;
struct Workspace {
 PS* shapes;SA* sa;SB* sb;SD* sd;LA* la;LB* lb;
 FP4 const** a;FP4 const** b;SF const** as;SF const** bs;ElementD** out;void* gemm;size_t used;
 Workspace(void*base,int groups){size_t off=0;
 #define SLOT(field,T) field=base?reinterpret_cast<T*>(static_cast<char*>(base)+off):nullptr;off=(off+size_t(groups)*sizeof(T)+255)/256*256
 SLOT(shapes,PS);SLOT(sa,SA);SLOT(sb,SB);SLOT(sd,SD);SLOT(la,LA);SLOT(lb,LB);
 SLOT(a,FP4 const*);SLOT(b,FP4 const*);SLOT(as,SF const*);SLOT(bs,SF const*);SLOT(out,ElementD*);
 #undef SLOT
 gemm=base?static_cast<char*>(base)+off:nullptr;used=off;
 }
};
__global__ void prepare(Workspace w,int groups,int n,int k,const int*nt,const int*tg,
 const uint8_t*a,const uint8_t*as,const uint8_t*b,const uint8_t*bs,ElementD*out,const int*ids,int routes,int experts){
 for(int g=blockIdx.x*blockDim.x+threadIdx.x;g<groups;g+=blockDim.x*gridDim.x){
  int e=g<*nt?tg[g]:0;w.shapes[g]=PS{g<*nt?128:0,n,k};
  w.sa[g]=cutlass::make_cute_packed_stride(SA{},Shape<int,int,int>{128,k,1});
  w.sb[g]=cutlass::make_cute_packed_stride(SB{},Shape<int,int,int>{n,k,1});
  w.sd[g]=cutlass::make_cute_packed_stride(SD{},Shape<int,int,int>{128,n,1});
  auto shape=cute::make_shape(128,n,k,1);
  w.la[g]=Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(shape);
  w.lb[g]=Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(shape);
  w.a[g]=reinterpret_cast<FP4 const*>(a+size_t(g)*128*k/2);
  w.as[g]=reinterpret_cast<SF const*>(as+size_t(g)*128*k/16);
  w.b[g]=reinterpret_cast<FP4 const*>(b+size_t(e)*n*k/2);
  w.bs[g]=reinterpret_cast<SF const*>(bs+size_t(e)*n*k/16);w.out[g]=out;
 }
 if(ids)for(int r=blockIdx.x*blockDim.x+threadIdx.x;r<routes;r+=blockDim.x*gridDim.x){
  if(ids[r]<0||ids[r]>=experts){for(int c=0;c<n;c+=8)*reinterpret_cast<uint4*>(out+static_cast<size_t>(r)*n+c)=make_uint4(0,0,0,0);}
 }

}
int launch(const void*a,const void*as,const void*b,const void*bs,void*out,void*scratch,size_t bytes,
 int groups,int n,int k,const float*alpha,const float*down,const int*tg,const int*nt,const int*map,const float*route,const int*ids,int routes,int experts,int device,int sms,cudaStream_t stream){
 Workspace w(scratch,groups);if(bytes<w.used)return -10;
 prepare<<<(groups+127)/128,128,0,stream>>>(w,groups,n,k,nt,tg,(const uint8_t*)a,(const uint8_t*)as,(const uint8_t*)b,(const uint8_t*)bs,(ElementD*)out,ids,routes,experts);
 Gemm::Arguments args{};args.mode=cutlass::gemm::GemmUniversalMode::kGrouped;args.problem_shape={groups,w.shapes,nullptr};
 args.mainloop={w.a,w.sa,w.b,w.sb,w.as,w.la,w.bs,w.lb};
 args.epilogue.ptr_D=w.out;args.epilogue.dD=w.sd;args.epilogue.ptr_C=nullptr;args.epilogue.dC=w.sd;
 args.epilogue.permutation=map;args.epilogue.route=route;args.epilogue.alpha=alpha;args.epilogue.down=down;args.epilogue.tile_group=tg;
 args.hw_info.device_id=device;args.hw_info.sm_count=sms;
 Gemm op;if(Gemm::get_workspace_size(args)>bytes-w.used)return -11;
 if(op.can_implement(args)!=cutlass::Status::kSuccess)return -12;
 if(op.initialize(args,w.gemm,stream)!=cutlass::Status::kSuccess)return -13;
 return op.run(stream)==cutlass::Status::kSuccess?0:-14;
}

}
extern "C" size_t apxinf_moe_fp16_private_scatter_workspace(int groups){
 return apxinf_moe_fp16_private_scatter::Workspace(nullptr,groups).used+(8u<<20);
}
extern "C" int apxinf_moe_fp16_private_scatter_launch(const void*a,const void*as,const void*b,const void*bs,void*out,void*scratch,size_t bytes,
 int groups,int n,int k,const float*alpha,const float*down,const int*tg,const int*nt,const int*map,const float*route,const int*ids,int routes,int experts,int device,int sms,cudaStream_t stream){
 return apxinf_moe_fp16_private_scatter::launch(a,as,b,bs,out,scratch,bytes,groups,n,k,alpha,down,tg,nt,map,route,ids,routes,experts,device,sms,stream);
}
