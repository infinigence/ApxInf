#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {
constexpr int kQueryRows = 400;
constexpr int kCacheRows = 1024;
constexpr int kHeadDim = 256;
constexpr int kRowsPerCore = 80;
constexpr int kTileKeys = 64;

using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;

template <int KeysPerCore>
__aicore__ constexpr auto MakeTiling() {
    // The serial 20-block launch can reduce the whole head in one MMAD.
    // Keep the 10-block overlap launch on its existing reduction schedule.
    constexpr int StepK = KeysPerCore == 256 ? kHeadDim : 128;
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = kRowsPerCore;
    config.singleCoreN = KeysPerCore;
    config.singleCoreK = kHeadDim;
    config.basicM = kRowsPerCore;
    config.basicN = kTileKeys;
    config.basicK = StepK;
    using TileM = Std::integral_constant<int, kRowsPerCore>;
    using TileN = Std::integral_constant<int, kTileKeys>;
    using TileK = Std::integral_constant<int, StepK>;
    using FullK = Std::integral_constant<int, kHeadDim>;
    using Single = Std::tuple<TileM, Std::integral_constant<int, KeysPerCore>, FullK>;
    using L1 = Std::tuple<TileM, TileN, FullK, FullK>;
    using Base = Std::tuple<TileM, TileN, TileK>;
    auto tiling = GetMatmulApiTiling<A, B, C, C, Single, L1, Base>(config);
    // Keep the full query panel resident across this core's key tiles.
    tiling.depthA1 = tiling.stepKa;
    return tiling;
}
template <int KeysPerCore>
constexpr auto kTiling = MakeTiling<KeysPerCore>();

template <int KeysPerCore>
__aicore__ inline void ComputeQk(GM_ADDR query, GM_ADDR key, GM_ADDR logits) {
    constexpr int keyParts = (kCacheRows + KeysPerCore - 1) / KeysPerCore;
    const int block = GetBlockIdx();
    const int row = block / keyParts * kRowsPerCore;
    const int col = block % keyParts * KeysPerCore;
    const int keys = kCacheRows - col < KeysPerCore ? kCacheRows - col : KeysPerCore;

    GlobalTensor<bfloat16_t> q, k, scores;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(query) + row * kHeadDim);
    k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key) + col * kHeadDim);
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits) + row * kCacheRows + col);

    TPipe pipe;
    MatmulImpl<A, B, C, C, kTiling<KeysPerCore>> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(kQueryRows, kCacheRows, kHeadDim);
    matmul.SetSingleShape(kRowsPerCore, keys, kHeadDim);
    matmul.SetTensorA(q);
    matmul.SetTensorB(k, true);
    matmul.IterateAll(scores);
    matmul.End();
}

__aicore__ inline void ComputeSerialQk(GM_ADDR query, GM_ADDR key, GM_ADDR logits) {
    constexpr int kKeysPerCore = 256;
    constexpr int kKeyParts = kCacheRows / kKeysPerCore;
    constexpr int kL0Bytes = 64 * 1024;
    constexpr int kKeyTileElements = kTileKeys * kHeadDim;
    constexpr int kQueryElements = kRowsPerCore * kHeadDim;
    constexpr int kScoreTileElements = kRowsPerCore * kTileKeys;
    constexpr int kKeySlots = kL0Bytes / (kKeyTileElements * sizeof(bfloat16_t));
    constexpr int kScoreSlots = 2;
    constexpr int kTiles = kKeysPerCore / kTileKeys;
    static_assert((kQueryElements + kKeysPerCore * kHeadDim) * sizeof(bfloat16_t) <= 512 * 1024);
    static_assert(kQueryElements * sizeof(bfloat16_t) <= kL0Bytes);
    static_assert(kScoreSlots * kScoreTileElements * sizeof(float) <= 128 * 1024);

    const int block = GetBlockIdx();
    const int row = block / kKeyParts * kRowsPerCore;
    const int col = block % kKeyParts * kKeysPerCore;
    GlobalTensor<bfloat16_t> q, k, scores;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(query) + row * kHeadDim);
    k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key) + col * kHeadDim);
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits) + row * kCacheRows + col);

    InitSocState();
    const LocalTensor<bfloat16_t> q1(TPosition::A1, 0, kQueryElements);
    const LocalTensor<bfloat16_t> k1(TPosition::B1, kQueryElements * sizeof(bfloat16_t),
                                    kKeysPerCore * kHeadDim);
    const LocalTensor<bfloat16_t> q2(TPosition::A2, 0, kQueryElements);
    const LocalTensor<bfloat16_t> k2(TPosition::B2, 0, kKeySlots * kKeyTileElements);
    const LocalTensor<float> accumulators(TPosition::CO1, 0, kScoreSlots * kScoreTileElements);

    // Keep the query in L0A and stage disjoint key tiles in L1.
    DataCopy(q1, q, Nd2NzParams{1, kRowsPerCore, kHeadDim, 0, kHeadDim, kRowsPerCore, 1, 0});
    SetFlag<HardEvent::MTE2_MTE1>(0);
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
        DataCopy(k1[tile * kKeyTileElements], k[tile * kKeyTileElements],
                 Nd2NzParams{1, kTileKeys, kHeadDim, 0, kHeadDim, kTileKeys, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(tile + 1);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadData3DParamsV2<bfloat16_t> loadQ;
    loadQ.l1H = 1;
    loadQ.l1W = kRowsPerCore;
    loadQ.channelSize = kHeadDim;
    loadQ.kExtension = kHeadDim;
    loadQ.mExtension = kRowsPerCore;
    LoadData(q2, q1, loadQ);

#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
        const int keySlot = tile % kKeySlots;
        const int scoreSlot = tile % kScoreSlots;
        const auto keyTile = k2[keySlot * kKeyTileElements];
        const auto accumulator = accumulators[scoreSlot * kScoreTileElements];
        WaitFlag<HardEvent::MTE2_MTE1>(tile + 1);
        if (tile >= kKeySlots) {
            WaitFlag<HardEvent::M_MTE1>(keySlot);
        }
        // An NZ key tile already has the L0B layout for its transpose.
        LoadData(keyTile, k1[tile * kKeyTileElements],
                 LoadData2DParams{0, kKeyTileElements / 256, 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        // L0B and L0C can be reused independently after Cube and Fixpipe.
        if (tile >= kScoreSlots) {
            WaitFlag<HardEvent::FIX_M>(scoreSlot);
        }
        Mmad(accumulator, q2, keyTile, MmadParams{kRowsPerCore, kTileKeys, kHeadDim, 3, false, true});
        if (tile + kKeySlots < kTiles) {
            SetFlag<HardEvent::M_MTE1>(keySlot);
        }
        Fixpipe(scores[tile * kTileKeys], accumulator,
                FixpipeParamsV220{kTileKeys, kRowsPerCore, kRowsPerCore, kCacheRows,
                                 false, QuantMode_t::F322BF16, 0, 1, 0, 0, 3});
        if (tile + kScoreSlots < kTiles) {
            SetFlag<HardEvent::FIX_M>(scoreSlot);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void pi05_padded_small_mqa_qk(
    GM_ADDR query, GM_ADDR key, GM_ADDR logits) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (GetBlockNum() == 10) {
        ComputeQk<512>(query, key, logits);
    } else if (GetBlockNum() == 20) {
        ComputeSerialQk(query, key, logits);
    } else {
        ComputeQk<256>(query, key, logits);
    }
}
