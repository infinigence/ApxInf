#define DEPTH_NAMESPACE kmajor_b_candidate
#define TASK_PREFIX task_k
#define TASK_LABEL "KMAJOR_B5"
#define TASK_DEPTH 1
#include "candidate-types.cuh"
namespace kmajor_b_candidate{using Tile=LogicalTile;using FixedEpiTile=Epilogue::EpilogueTile;static_assert(!apxinf_native_bf16_detail::Relu2Operation::IsSourceSupported);static_assert(Kernel::MaxThreadsPerBlock==256);static_assert(Kernel::NumEpilogueThreads==128);static_assert(std::is_same_v<Kernel::TmemAllocator,cute::TMEM::Allocator2Sm>);}
#include <cutlass/util/packed_stride.hpp>
#include <memory>
#include <stdexcept>
#include <cstring>
#define JOIN2_I(a,b) a##b
#define JOIN2(a,b) JOIN2_I(a,b)
#define API(name) JOIN2(TASK_PREFIX,name)
namespace DEPTH_NAMESPACE {
struct Plan {
 Device device; void*workspace=nullptr;
 ~Plan(){if(workspace)cudaFree(workspace);}
 static Kernel::Arguments arguments(const void*a,const void*b,void*d){
  auto sa=cutlass::make_cute_packed_stride(Kernel::StrideA{},make_shape(1971,2048,1));
  auto sb=cutlass::make_cute_packed_stride(Kernel::StrideB{},make_shape(9216,2048,1));
  auto sc=cutlass::make_cute_packed_stride(Kernel::StrideC{},make_shape(1971,9216,1));
  auto sd=cutlass::make_cute_packed_stride(Kernel::StrideD{},make_shape(1971,9216,1));
  cutlass::KernelHardwareInfo hw{};int id=0;
  if(cudaGetDevice(&id)!=cudaSuccess||cudaDeviceGetAttribute(&hw.sm_count,cudaDevAttrMultiProcessorCount,id)!=cudaSuccess||hw.sm_count!=20)throw std::runtime_error("real SM20 required");
  return {cutlass::gemm::GemmUniversalMode::kGemm,{1971,9216,2048,1},
   {static_cast<cutlass::bfloat16_t const*>(a),sa,static_cast<cutlass::bfloat16_t const*>(b),sb},
   {{},nullptr,sc,static_cast<cutlass::bfloat16_t*>(d),sd},hw,
   {0,cutlass::gemm::kernel::detail::RasterOrderOptions::AlongM}};
 }
 void initialize(const void*a,const void*b,void*d,size_t limit,cudaStream_t stream){
  // The caller owns the single NK copy; no second transpose or allocation here.
  auto args=arguments(a,b,d);auto status=device.can_implement(args);
  printf("DEPTH_CAN_IMPLEMENT arm=%s depth=%d status=%d actualSM20=1\n",TASK_LABEL,TASK_DEPTH,int(status));
  if(status!=cutlass::Status::kSuccess)throw std::runtime_error("depth can_implement failed");
  auto size=device.get_workspace_size(args);if(size>limit)throw std::runtime_error("workspace limit");
  if(size&&cudaMalloc(&workspace,size)!=cudaSuccess)throw std::runtime_error("workspace alloc");
  auto grid=Device::get_grid_shape(args,workspace);printf("DEPTH_PREPARER_GRID arm=%s depth=%d grid=%u,%u,%u workspace=%zu\n",TASK_LABEL,TASK_DEPTH,grid.x,grid.y,grid.z,size);
  if(grid.x!=20||grid.y!=1||grid.z!=1)throw std::runtime_error("stock depth grid20x1 required");
  if(device.initialize(args,workspace,stream)!=cutlass::Status::kSuccess)throw std::runtime_error("depth initialize failed");
 }
};
}
extern "C" void* API(_prepare)(const void*a,const void*b,void*d,size_t limit,cudaStream_t stream){auto p=std::make_unique<DEPTH_NAMESPACE::Plan>();p->initialize(a,b,d,limit,stream);return p.release();}
extern "C" int API(_run)(void*p,cudaStream_t stream){return static_cast<DEPTH_NAMESPACE::Plan*>(p)->device.run(stream)==cutlass::Status::kSuccess?0:-1;}
extern "C" void API(_destroy)(void*p){delete static_cast<DEPTH_NAMESPACE::Plan*>(p);}
extern "C" size_t API(_bytes)(){return 0;}
extern "C" const void* API(_plan_params)(void*p,size_t*bytes){*bytes=sizeof(DEPTH_NAMESPACE::Kernel::Params);return &static_cast<DEPTH_NAMESPACE::Plan*>(p)->device.params();}
extern "C" void API(_storage_receipt)(){
 using namespace cute;using namespace DEPTH_NAMESPACE;
 auto shape=partition_shape_C(F::TiledMma{},take<0,2>(DEPTH_NAMESPACE::Tile{}));
 auto acc=cutlass::detail::make_sm100_accumulator<TASK_DEPTH,false>(F::TiledMma{},shape,FixedEpiTile{});
 auto stridebits=uint64_t(stride<3>(acc));auto spanbits=uint64_t(cosize(recast<uint32_t>(acc).layout()));
 unsigned stridecols=unsigned(stridebits&cutlass::detail::TmemColMask),spancols=unsigned(spanbits&cutlass::detail::TmemColMask);
 printf("DEPTH_STORAGE arm=%s depth=%d kernel_shared=%d mainloop_tensor=%zu epi_tensor=%zu inputA_elements=%d inputB_elements=%d params=%zu tmem_stride_raw=%llu tmem_stride_cols=%u span_raw=%llu span_cols=%u allocator=%d hwN=%d epiM=%d epiN=%d fragment=%d subtiles=12\n",TASK_LABEL,TASK_DEPTH,Kernel::SharedStorageSize,sizeof(Mainloop::TensorStorage),sizeof(Epilogue::TensorStorage),int(cosize(Mainloop::SmemLayoutA{})),int(cosize(Mainloop::SmemLayoutB{})),sizeof(Kernel::Params),(unsigned long long)stridebits,stridecols,(unsigned long long)spanbits,spancols,int(Kernel::TmemAllocator::Sm100TmemCapacityColumns),int(size<1>(F::TiledMma::Shape_MNK{})),int(size<0>(FixedEpiTile{})),int(size<1>(FixedEpiTile{})),int(Epilogue::DispatchPolicy::FragmentSize));
 if(stridecols!=0||spancols!=384)throw std::runtime_error("compiled TMEM/Params layout mismatch");
 for(int tile=0;tile<6;++tile){int index=tile%TASK_DEPTH,phase=(tile/TASK_DEPTH)&1;printf("DEPTH_STAGE_SOURCE_MODEL arm=%s tile=%d index=%d phase=%d columns=%d..%d\n",TASK_LABEL,tile,index,phase,384*index,384*index+383);}
}

extern "C" void API(_param_layout)(void*plan,size_t*out){
 auto const&p=static_cast<DEPTH_NAMESPACE::Plan*>(plan)->device.params();auto base=reinterpret_cast<char const*>(&p);
 out[0]=reinterpret_cast<char const*>(p.mainloop.tma_load_a.get_tma_descriptor())-base;
 out[1]=reinterpret_cast<char const*>(p.mainloop.tma_load_b.get_tma_descriptor())-base;
 out[2]=reinterpret_cast<char const*>(p.epilogue.tma_load_c.get_tma_descriptor())-base;
 out[3]=reinterpret_cast<char const*>(p.epilogue.tma_store_d.get_tma_descriptor())-base;
 out[4]=reinterpret_cast<char const*>(&p.scheduler)-base;
 out[5]=sizeof(p.scheduler);out[6]=sizeof(p);out[7]=reinterpret_cast<char const*>(&p.hw_info)-base;
 printf("TYPED_PARAM_LAYOUT arm=%s descriptors=%zu,%zu,%zu,%zu scheduler=%zu/%zu params=%zu hw=%zu shape=%d,%d,%d,%d originalA_preparedB=1\n",TASK_LABEL,out[0],out[1],out[2],out[3],out[4],out[5],out[6],out[7],int(cute::get<0>(p.problem_shape)),int(cute::get<1>(p.problem_shape)),int(cute::get<2>(p.problem_shape)),int(cute::get<3>(p.problem_shape)));
 if(cute::get<0>(p.problem_shape)!=1971||cute::get<1>(p.problem_shape)!=9216||cute::get<2>(p.problem_shape)!=2048||cute::get<3>(p.problem_shape)!=1||p.hw_info.sm_count!=20)throw std::runtime_error("typed depth shape/hw mismatch");
}

extern "C" size_t API(_shared_bytes)(){return DEPTH_NAMESPACE::Kernel::SharedStorageSize;}

