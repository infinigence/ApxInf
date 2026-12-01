#include "native-type-prefix.cuh"
#include "read-lookahead-epilogue.cuh"
namespace kmajor_b_candidate {
using namespace cute;
using Frozen=apxinf_native_bf16::cuda_new::cutlass_ops::StagedRelu2Gemm<Shape<_256,_192,_64>,Shape<_2,_1,_1>,cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>;
using F=typename cutlass::gemm::collective::CollectiveBuilder<cutlass::arch::Sm100,cutlass::arch::OpClassTensorOp,cutlass::bfloat16_t,cutlass::layout::RowMajor,16,cutlass::bfloat16_t,cutlass::layout::ColumnMajor,16,float,Shape<_256,_192,_64>,Shape<_2,_1,_1>,cutlass::gemm::collective::StageCount<5>,cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
using LogicalTile=Shape<_256,Int<384>,_64>;
using Policy=cutlass::gemm::MainloopSm100TmaUmmaWarpSpecialized<5,2,1,Shape<_2,_1,_1>>;
using Mainloop=cutlass::gemm::collective::CollectiveMma<Policy,LogicalTile,F::ElementA,F::StrideA,F::ElementB,F::StrideB,F::TiledMma,F::GmemTiledCopyA,F::SmemLayoutAtomA,F::SmemCopyAtomA,F::TransformA,F::GmemTiledCopyB,F::SmemLayoutAtomB,F::SmemCopyAtomB,F::TransformB>;
template<class E>struct SingleStore;
template<class P,class T,class ET,class EC,class SC,class ED,class SD,class CB,class T2R,class G2S,class LC,class S2R,class S2G,class LD,class R2S,class R2R>
struct SingleStore<cutlass::epilogue::collective::CollectiveEpilogue<P,T,ET,EC,SC,ED,SD,CB,T2R,G2S,LC,S2R,S2G,LD,R2S,R2R>>{
using type=cutlass::epilogue::collective::ReadLookaheadCollectiveEpilogue<cutlass::epilogue::Sm100TmaWarpSpecialized<1,2,P::FragmentSize,false,false>,Shape<_128,Int<384>,_64>,ET,EC,SC,ED,SD,CB,T2R,G2S,LC,S2R,S2G,LD,R2S,R2R>;};
using Epilogue=SingleStore<Frozen::CollectiveEpilogue>::type;
using Kernel=cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>,Mainloop,Epilogue,cutlass::gemm::StaticPersistentScheduler>;
using Device=cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using Tile=LogicalTile;using FixedEpiTile=Epilogue::EpilogueTile;
static_assert(Policy::Stages==5&&Kernel::AccumulatorPipelineStageCount==1);
static_assert(size<1>(F::TiledMma::Shape_MNK{})==192);
static_assert(std::is_same_v<F::SmemLayoutAtomB,UMMA::Layout_K_SW128_Atom<cutlass::bfloat16_t>>);
static_assert(std::is_same_v<F::GmemTiledCopyB,SM100_TMA_2SM_LOAD>);
static_assert(std::is_same_v<Kernel::TmemAllocator,TMEM::Allocator2Sm>);
static_assert(!Kernel::IsSchedDynamicPersistent);
static_assert(Kernel::SharedStorageSize<=232448);
}
