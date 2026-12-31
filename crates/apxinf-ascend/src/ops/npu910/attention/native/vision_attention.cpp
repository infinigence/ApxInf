#include "kernel_operator.h"
#include "adv_api/activation/softmax.h"

using namespace AscendC;
namespace {
constexpr int Tokens = 256;
constexpr int Heads = 16;
constexpr int Head = 72;
constexpr int PaddedHead = 80;
constexpr int Width = Heads * Head;
constexpr int Views = 3;
constexpr int Blocks = 20;
// Each direction has one cross-core flag per scratch slot.
constexpr int ScoresReady = 4;
constexpr int ProbsReady = 6;
constexpr int Slots = 2;
constexpr int Event = 6;
constexpr int Reuse = 7;
constexpr int ReuseProb = 6;
constexpr int Rows = 128;
constexpr int Tiles = Views * Heads * Tokens / Rows;
constexpr int KvElements = Tokens * PaddedHead;

struct TileRange {
    int begin;
    int end;
};

__aicore__ inline TileRange TilesForBlock(int block) {
    // Adjacent query halves share a head. Give each block a contiguous
    // range with at most one more tile than any other block.
    constexpr int perBlock = Tiles / Blocks;
    constexpr int extra = Tiles % Blocks;
    const int begin = block * perBlock + (block < extra ? block : extra);
    return {begin, begin + perBlock + (block < extra ? 1 : 0)};
}

class AttentionCube {
public:
    __aicore__ inline void Run(GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
                              GM_ADDR scoreAddr, GM_ADDR probAddr, GM_ADDR outAddr,
                              int block, TileRange tiles) {
        constexpr int QueryElements = Rows * PaddedHead;
        constexpr int ProbabilityElements = Rows * Tokens;
        constexpr int KeyOffset = (QueryElements + ProbabilityElements) * sizeof(bfloat16_t);
        constexpr int ValueOffset = KeyOffset + KvElements * sizeof(bfloat16_t);
        static_assert(ValueOffset + KvElements * sizeof(bfloat16_t) <= 512 * 1024);
        InitSocState();
        queryL1 = LocalTensor<bfloat16_t>(TPosition::A1, 0, QueryElements);
        probL1 = LocalTensor<bfloat16_t>(TPosition::A1, QueryElements * sizeof(bfloat16_t), ProbabilityElements);
        keyL1 = LocalTensor<bfloat16_t>(TPosition::B1, KeyOffset, KvElements);
        valueL1 = LocalTensor<bfloat16_t>(TPosition::B1, ValueOffset, KvElements);
        a2 = LocalTensor<bfloat16_t>(TPosition::A2, 0, Rows * Tokens);
        b2 = LocalTensor<bfloat16_t>(TPosition::B2, 0, KvElements);
        acc = LocalTensor<float>(TPosition::CO1, 0, Rows * Tokens);

        q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qAddr));
        k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kAddr));
        v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vAddr));
        prob.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probAddr) + block * Slots * Rows * Tokens);
        scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoreAddr) + block * Slots * Rows * Tokens);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outAddr));

        const uint8_t pad[4] = {};
        loadQ.l1H = 1;
        loadQ.l1W = Rows;
        loadQ.channelSize = PaddedHead;
        loadQ.kExtension = PaddedHead;
        loadQ.mExtension = Rows;
        loadP = loadQ;
        loadP.channelSize = Tokens;
        loadP.kExtension = Tokens;
        loadV.l1H = 1;
        loadV.l1W = Tokens;
        loadV.fMatrixCtrl = true;
        loadV.channelSize = PaddedHead;
        loadV.kExtension = PaddedHead;
        loadV.mExtension = Tokens;
        SetFmatrix(1, Tokens, pad, FmatrixMode::FMATRIX_RIGHT);

        SetFlag<HardEvent::MTE1_MTE2>(Reuse);
        SetFlag<HardEvent::MTE1_MTE2>(ReuseProb);
        SetFlag<HardEvent::M_MTE1>(Reuse);
        SetFlag<HardEvent::FIX_M>(Reuse);

        // Publish the next QK before waiting for current probabilities.
        // PV consumes a slot before any later QK publishes to that slot.
        int slot = 0;
        Product<true>(tiles.begin, slot);
        for (int tile = tiles.begin; tile < tiles.end; ++tile) {
            const int next = tile + 1;
            if (next < tiles.end) {
                Product<true>(next, slot ^ 1);
            }
            Product<false>(tile, slot);
            slot ^= 1;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(Reuse);
        WaitFlag<HardEvent::MTE1_MTE2>(ReuseProb);
        WaitFlag<HardEvent::M_MTE1>(Reuse);
        WaitFlag<HardEvent::FIX_M>(Reuse);
    }

private:
    // Each product publishes the end of its L1, L0 and accumulator lifetimes.
    template<bool Qk>
    __aicore__ inline void Product(int tile, int slot) {
        const int viewHead = tile / (Tokens / Rows);
        const int row = tile % (Tokens / Rows) * Rows;
        const int headOffset = viewHead / Heads * Tokens * Width + viewHead % Heads * Head;
        const int offset = slot * Rows * Tokens;

        constexpr int l1Reuse = Qk ? Reuse : ReuseProb;
        WaitFlag<HardEvent::MTE1_MTE2>(l1Reuse);
        if constexpr (Qk) {
            DataCopy(queryL1, q[headOffset + row * Width], Nd2NzParams{1, Rows, Head, 0, Width, Rows, 1, 0});
            if (loadedKey != viewHead) {
                DataCopy(keyL1, k[headOffset], Nd2NzParams{1, Tokens, Head, 0, Width, Tokens, 1, 0});
                loadedKey = viewHead;
            }
        } else {
            if (loadedValue != viewHead) {
                DataCopy(valueL1, v[headOffset], Nd2NzParams{1, Tokens, Head, 0, Width, Tokens, 1, 0});
                loadedValue = viewHead;
            }
            CrossCoreWaitFlag(ProbsReady + slot);
            DataCopy(probL1, prob[offset], Nd2NzParams{1, Rows, Tokens, 0, Tokens, Rows, 1, 0});
        }
        SetFlag<HardEvent::MTE2_MTE1>(Event);
        WaitFlag<HardEvent::MTE2_MTE1>(Event);
        WaitFlag<HardEvent::M_MTE1>(Reuse);
        if constexpr (Qk) {
            LoadData(a2, queryL1, loadQ);
            // The transposed interpretation of NZ K matches the L0B layout.
            LoadData(b2, keyL1, LoadData2DParams{0, KvElements / 256, 1, 0, 0, false, 0});
        } else {
            LoadData(a2, probL1, loadP);
            LoadData(b2, valueL1, loadV);
        }
        SetFlag<HardEvent::MTE1_MTE2>(l1Reuse);
        SetFlag<HardEvent::MTE1_M>(Event);
        WaitFlag<HardEvent::MTE1_M>(Event);
        WaitFlag<HardEvent::FIX_M>(Reuse);
        if constexpr (Qk) {
            Mmad(acc, a2, b2, MmadParams{Rows, Tokens, Head, 0, false, true});
        } else {
            Mmad(acc, a2, b2, MmadParams{Rows, PaddedHead, Tokens, 0, false, true});
        }
        SetFlag<HardEvent::M_MTE1>(Reuse);
        SetFlag<HardEvent::M_FIX>(Event);
        WaitFlag<HardEvent::M_FIX>(Event);
        if constexpr (Qk) {
            Fixpipe(scores[offset], acc, FixpipeParamsV220{Tokens, Rows, Rows, Tokens, false,
                    QuantMode_t::NoQuant, 0, 1, 0, 0, 0});
            NotifyEvent<PIPE_FIX>(ScoresReady + slot);
        } else {
            Fixpipe(output[headOffset + row * Width], acc,
                    FixpipeParamsV220{Head, Rows, Rows, Width, false,
                        QuantMode_t::F322BF16, 0, 1, 0, 0, 0});
        }
        SetFlag<HardEvent::FIX_M>(Reuse);
    }

    // The next QK can replace K while the previous head still needs V.
    LocalTensor<bfloat16_t> queryL1, probL1, keyL1, valueL1, a2, b2;
    int loadedKey = -1;
    int loadedValue = -1;
    LocalTensor<float> acc;
    GlobalTensor<bfloat16_t> q, k, v, prob, output;
    GlobalTensor<float> scores;
    LoadData3DParamsV2<bfloat16_t> loadQ, loadP, loadV;
};

__aicore__ inline void Vector(GM_ADDR scoreAddr, GM_ADDR probAddr, int block, int lane, TileRange tiles) {
    constexpr int Chunk = Rows / 2;
    constexpr int Elements = Chunk * Tokens;
    constexpr int ReduceBlock = 8;
    constexpr int WorkBytes = Chunk * (64 + 2 * ReduceBlock) * sizeof(float);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> scoreQ;
    // In-place FP32 softmax leaves room for two BF16 probability buffers.
    TQue<QuePosition::VECOUT, Slots> probQ;
    TBuf<TPosition::VECCALC> scratchBuf;
    pipe.InitBuffer(scoreQ, 1, Elements * sizeof(float));
    pipe.InitBuffer(probQ, Slots, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(scratchBuf, WorkBytes);
    const auto work = scratchBuf.Get<uint8_t>();
    GlobalTensor<float> scores;
    GlobalTensor<bfloat16_t> prob;
    const int first = (block * Slots * Rows + lane * (Rows / 2)) * Tokens;
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoreAddr) + first);
    prob.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probAddr) + first);
    const SoftMaxShapeInfo shape{Chunk, Tokens, Chunk, Tokens};
    SoftMaxTiling tiling{};
    tiling.srcM = tiling.outMaxM = tiling.splitM = tiling.reduceM = Chunk;
    tiling.srcK = tiling.splitK = Tokens;
    tiling.srcSize = tiling.splitSize = Elements;
    tiling.outMaxK = tiling.reduceK = ReduceBlock;
    tiling.outMaxSize = tiling.reduceSize = Chunk * ReduceBlock;
    tiling.rangeM = 1;

    int slot = 0;
    for (int tile = tiles.begin; tile < tiles.end; ++tile) {
        const int offset = slot * Rows * Tokens;
        CrossCoreWaitFlag(ScoresReady + slot);
        auto x = scoreQ.AllocTensor<float>();
        DataCopy(x, scores[offset], Elements);
        scoreQ.EnQue(x);
        x = scoreQ.DeQue<float>();
        Muls(x, x, 0.11785113019775793f, Elements);
        PipeBarrier<PIPE_V>();
        // The score tile is dead after softmax. Keep it live through the cast.
        SoftMax<float>(x, x, work, tiling, shape);
        PipeBarrier<PIPE_V>();
        auto p = probQ.AllocTensor<bfloat16_t>();
        Cast(p, x, RoundMode::CAST_RINT, Elements);
        scoreQ.FreeTensor(x);
        probQ.EnQue(p);
        p = probQ.DeQue<bfloat16_t>();
        DataCopy(prob[offset], p, Elements);
        probQ.FreeTensor(p);
        NotifyEvent<PIPE_MTE3>(ProbsReady + slot);
        slot ^= 1;
    }
}

} // namespace

extern "C" __global__ __aicore__ void pi05_vision_attention(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR scores, GM_ADDR prob, GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int block = GetBlockIdx() / GetTaskRation();
    const auto tiles = TilesForBlock(block);
    if ASCEND_IS_AIC {
        AttentionCube cube;
        cube.Run(q, k, v, scores, prob, out, block, tiles);
    }
    if ASCEND_IS_AIV {
        Vector(scores, prob, block, GetSubBlockIdx(), tiles);
    }
}
