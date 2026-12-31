#include "kernel_operator.h"
#include "adv_api/activation/softmax.h"

using namespace AscendC;

namespace {
constexpr int Tokens = 868;
constexpr int Heads = 16;
constexpr int HeadDim = 64;
constexpr int QueryStride = Heads * HeadDim;
constexpr int Views = 3;
constexpr int Blocks = 20;
constexpr int Slots = 2;
constexpr int Rows = 96;
constexpr int Chunk = Rows / 2;
constexpr int Pitch = 320;
constexpr int Panels = 3;
constexpr int Pairs = Views * Heads;
// View 0 (308 tokens) and views 1/2 (280 tokens) need four and three
// 96-row query tiles per head. Four-view tile counts packed per view give
// 160 tiles, exactly eight per block.
constexpr int ViewTiles[Views] = {4, 3, 3};
constexpr int ViewTileStart[Views] = {0, 4 * Heads, 4 * Heads + 3 * Heads};
constexpr int TotalTiles = Heads * (4 + 3 + 3);
constexpr int TilesPerBlock = TotalTiles / Blocks;
static_assert(TotalTiles % Blocks == 0);
constexpr int Head64 = 64;
constexpr float Scale = 0.125f;
constexpr float MaskValue = -1.0e20f;
constexpr uint32_t VectorLanes = 64;
constexpr uint32_t FloatBlock = 8;
constexpr uint16_t RowBlocks = Pitch / FloatBlock;
constexpr int ReduceBlock = 8;
constexpr int ScoresReady = 4;
constexpr int ProbabilitiesReady = 6;
constexpr int Event = 6;
constexpr int Reuse = 7;
constexpr int ReuseProb = 6;

__aicore__ inline int FrameStart(int view) {
    return view == 0 ? 0 : view == 1 ? 308 : 588;
}

__aicore__ inline int FrameLength(int view) {
    return view == 0 ? 308 : 280;
}

__aicore__ inline int PanelRows(int panel) {
    return panel < 2 ? 128 : 64;
}

__aicore__ inline int PanelRowOffset(int panel) {
    return panel < 2 ? panel * 128 : 256;
}

struct Tile {
    int pair;
    int view;
    int head;
    int start;
    int valid;
};

// Contiguous eight-tile ranges give every block the same query-tile count
// (eight instead of twelve). A block reloads a pair's key/value panels only
// when its range crosses a pair boundary.
__aicore__ inline Tile GetTile(int block, int index) {
    const int global = block * TilesPerBlock + index;
    const int view = global < ViewTileStart[1] ? 0
                     : (global < ViewTileStart[2] ? 1 : 2);
    const int local = global - ViewTileStart[view];
    const int tiles = ViewTiles[view];
    const int head = local / tiles;
    const int sub = local % tiles;
    const int pair = view * Heads + head;
    const int length = FrameLength(view);
    const int start = sub * Rows;
    const int remaining = length - start;
    const int valid = remaining < Rows ? remaining : Rows;
    return {pair, view, head, start, valid};
}

class AttentionCube {
public:
    __aicore__ inline void Run(GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
                              GM_ADDR scoreAddr, GM_ADDR probAddr, GM_ADDR outAddr,
                              int block) {
        blockIndex = block;
        constexpr int QueryElements = Rows * HeadDim;
        constexpr int ProbElements = Rows * Pitch;
        constexpr int KeyElements = Pitch * HeadDim;
        constexpr int AccElements = Rows * Pitch;
        constexpr int ProbOffset = QueryElements * sizeof(bfloat16_t);
        constexpr int KeyOffset = ProbOffset + ProbElements * sizeof(bfloat16_t);
        constexpr int ValueOffset = KeyOffset + KeyElements * sizeof(bfloat16_t);
        static_assert(ValueOffset + KeyElements * sizeof(bfloat16_t) <= 512 * 1024);
        static_assert(QueryElements * sizeof(bfloat16_t) <= 64 * 1024);
        static_assert(ProbElements * sizeof(bfloat16_t) <= 64 * 1024);
        static_assert(AccElements * sizeof(float) <= 128 * 1024);
        static_assert(128 * HeadDim * sizeof(bfloat16_t) <= 64 * 1024);
        InitSocState();

        queryL1 = LocalTensor<bfloat16_t>(TPosition::A1, 0, QueryElements);
        probL1 = LocalTensor<bfloat16_t>(TPosition::A1, ProbOffset, ProbElements);
        keyL1 = LocalTensor<bfloat16_t>(TPosition::B1, KeyOffset, KeyElements);
        valueL1 = LocalTensor<bfloat16_t>(TPosition::B1, ValueOffset, KeyElements);
        a2 = LocalTensor<bfloat16_t>(TPosition::A2, 0, ProbElements);
        b2 = LocalTensor<bfloat16_t>(TPosition::B2, 0, KeyElements);
        acc = LocalTensor<float>(TPosition::CO1, 0, AccElements);

        q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qAddr));
        k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kAddr));
        v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vAddr));
        prob.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probAddr));
        scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoreAddr));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outAddr));

        loadQ.l1H = 1;
        loadQ.l1W = Rows;
        loadQ.channelSize = HeadDim;
        loadQ.kExtension = HeadDim;
        loadQ.mExtension = Rows;
        loadP = loadQ;
        loadV.l1H = 1;
        loadV.fMatrixCtrl = true;
        loadV.channelSize = HeadDim;
        loadV.kExtension = HeadDim;

        SetFlag<HardEvent::MTE1_MTE2>(Reuse);
        SetFlag<HardEvent::MTE1_MTE2>(ReuseProb);
        SetFlag<HardEvent::M_MTE1>(Reuse);
        SetFlag<HardEvent::FIX_M>(Reuse);

        constexpr int total = TilesPerBlock;
        int slot = 0;
        Product<true>(GetTile(block, 0), slot);
        for (int index = 0; index < total; ++index) {
            const Tile tile = GetTile(block, index);
            if (index + 1 < total) {
                Product<true>(GetTile(block, index + 1), slot ^ 1);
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
    template <bool Qk>
    __aicore__ inline void Product(const Tile& tile, int slot) {
        const int slotOffset = (blockIndex * Slots + slot) * Rows * Pitch;
        const int l1Reuse = Qk ? Reuse : ReuseProb;
        WaitFlag<HardEvent::MTE1_MTE2>(l1Reuse);
        if constexpr (Qk) {
            const int rowBase = FrameStart(tile.view) + tile.start;
            DataCopy(queryL1, q[rowBase * QueryStride + tile.head * HeadDim],
                     Nd2NzParams{1, static_cast<uint16_t>(tile.valid), HeadDim, 0,
                                 QueryStride, Rows, 1, 0});
            if (loadedKey != tile.pair) {
                for (int panel = 0; panel < Panels; ++panel) {
                    const int rows = PanelRows(panel);
                    const int sourceRow = panel < 2
                        ? FrameStart(tile.view) + PanelRowOffset(panel)
                        : FrameStart(tile.view) + FrameLength(tile.view) - Head64;
                    DataCopy(keyL1[PanelRowOffset(panel) * HeadDim],
                             k[sourceRow * QueryStride + tile.head * HeadDim],
                             Nd2NzParams{1, static_cast<uint16_t>(rows), HeadDim, 0,
                                         QueryStride, static_cast<uint16_t>(rows), 1, 0});
                }
                loadedKey = tile.pair;
            }
        } else {
            if (loadedValue != tile.pair) {
                for (int panel = 0; panel < Panels; ++panel) {
                    const int rows = PanelRows(panel);
                    const int sourceRow = panel < 2
                        ? FrameStart(tile.view) + PanelRowOffset(panel)
                        : FrameStart(tile.view) + FrameLength(tile.view) - Head64;
                    DataCopy(valueL1[PanelRowOffset(panel) * HeadDim],
                             v[sourceRow * QueryStride + tile.head * HeadDim],
                             Nd2NzParams{1, static_cast<uint16_t>(rows), HeadDim, 0,
                                         QueryStride, static_cast<uint16_t>(rows), 1, 0});
                }
                loadedValue = tile.pair;
            }
            CrossCoreWaitFlag(ProbabilitiesReady + slot);
            DataCopy(probL1, prob[slotOffset],
                     Nd2NzParams{1, Rows, Pitch, 0, Pitch, Rows, 1, 0});
        }
        SetFlag<HardEvent::MTE2_MTE1>(Event);
        WaitFlag<HardEvent::MTE2_MTE1>(Event);
        WaitFlag<HardEvent::M_MTE1>(Reuse);
        const uint8_t padding[4] = {};
        for (int panel = 0; panel < Panels; ++panel) {
            const int rows = PanelRows(panel);
            if (panel > 0) {
                WaitFlag<HardEvent::M_MTE1>(Reuse);
            }
            if constexpr (Qk) {
                if (panel == 0) {
                    LoadData(a2, queryL1, loadQ);
                }
                LoadData(b2, keyL1[PanelRowOffset(panel) * HeadDim],
                         LoadData2DParams{0, static_cast<uint8_t>(rows * HeadDim / 256),
                                          1, 0, 0, false, 0});
                if (panel + 1 == Panels) {
                    SetFlag<HardEvent::MTE1_MTE2>(Reuse);
                }
                SetFlag<HardEvent::MTE1_M>(Event);
                WaitFlag<HardEvent::MTE1_M>(Event);
                if (panel == 0) {
                    WaitFlag<HardEvent::FIX_M>(Reuse);
                }
                Mmad(acc[PanelRowOffset(panel) * Rows], a2, b2,
                     MmadParams{Rows, static_cast<uint16_t>(rows), HeadDim, 0, false, true});
            } else {
                loadP.channelSize = static_cast<uint16_t>(rows);
                loadP.kExtension = static_cast<uint16_t>(rows);
                LoadData(a2, probL1[PanelRowOffset(panel) * Rows], loadP);
                SetFmatrix(1, static_cast<uint16_t>(rows), padding, FmatrixMode::FMATRIX_RIGHT);
                loadV.l1W = static_cast<uint16_t>(rows);
                loadV.mExtension = static_cast<uint16_t>(rows);
                LoadData(b2, valueL1[PanelRowOffset(panel) * HeadDim], loadV);
                if (panel + 1 == Panels) {
                    SetFlag<HardEvent::MTE1_MTE2>(ReuseProb);
                }
                SetFlag<HardEvent::MTE1_M>(Event);
                WaitFlag<HardEvent::MTE1_M>(Event);
                if (panel == 0) {
                    WaitFlag<HardEvent::FIX_M>(Reuse);
                }
                Mmad(acc, a2, b2,
                     MmadParams{Rows, HeadDim, static_cast<uint16_t>(rows), 0, false, panel == 0});
            }
            SetFlag<HardEvent::M_MTE1>(Reuse);
        }
        SetFlag<HardEvent::M_FIX>(Event);
        WaitFlag<HardEvent::M_FIX>(Event);
        if constexpr (Qk) {
            Fixpipe(scores[slotOffset], acc,
                    FixpipeParamsV220{Pitch, Rows, Rows, Pitch,
                                      false, QuantMode_t::NoQuant, 0, 1, 0, 0, 0});
            NotifyEvent<PIPE_FIX>(ScoresReady + slot);
        } else {
            const int outOffset =
                (FrameStart(tile.view) + tile.start) * QueryStride + tile.head * HeadDim;
            Fixpipe(output[outOffset], acc,
                    FixpipeParamsV220{HeadDim, static_cast<uint16_t>(tile.valid), Rows, QueryStride,
                                      false, QuantMode_t::F322BF16, 0, 1, 0, 0, 0});
        }
        SetFlag<HardEvent::FIX_M>(Reuse);
    }

    LocalTensor<bfloat16_t> queryL1, probL1, keyL1, valueL1, a2, b2;
    LocalTensor<float> acc;
    GlobalTensor<bfloat16_t> q, k, v, prob, output;
    GlobalTensor<float> scores;
    LoadData3DParamsV2<bfloat16_t> loadQ, loadP, loadV;
    int blockIndex = 0;
    int loadedKey = -1;
    int loadedValue = -1;
};

__aicore__ inline void Vector(GM_ADDR scoreAddr, GM_ADDR probAddr, int block, int lane) {
    constexpr int Elements = Chunk * Pitch;
    constexpr int WorkBytes = Chunk * (64 + 2 * ReduceBlock) * sizeof(float);
    constexpr int BiasTail = Pitch - 256;
    constexpr int LaneBytes = Elements * sizeof(float) + Slots * Elements * sizeof(bfloat16_t) +
        WorkBytes + 2 * BiasTail * sizeof(float);
    static_assert(LaneBytes <= 192 * 1024);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> scoreQ;
    TQue<QuePosition::VECOUT, Slots> probQ;
    TBuf<TPosition::VECCALC> scratchBuf;
    TBuf<TPosition::VECCALC> biasBuf;
    pipe.InitBuffer(scoreQ, 1, Elements * sizeof(float));
    pipe.InitBuffer(probQ, Slots, Elements * sizeof(bfloat16_t));
    pipe.InitBuffer(scratchBuf, WorkBytes);
    pipe.InitBuffer(biasBuf, 2 * BiasTail * sizeof(float));
    const auto work = scratchBuf.Get<uint8_t>();

    // Only the third key panel (columns 256..319) can repeat keys already
    // present in columns 0..255: [256, 576 - length) is masked.
    auto bias = biasBuf.Get<float>();
    const auto bias308 = bias;
    const auto bias280 = bias[BiasTail];
    for (int col = 0; col < BiasTail; ++col) {
        bias308.SetValue(col, 0.0f);
        bias280.SetValue(col, 0.0f);
    }
    for (int col = 0; col < 12; ++col) {
        bias308.SetValue(col, MaskValue);
    }
    for (int col = 0; col < 40; ++col) {
        bias280.SetValue(col, MaskValue);
    }
    const auto ready = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(ready);
    WaitFlag<HardEvent::S_V>(ready);

    GlobalTensor<float> scores;
    GlobalTensor<bfloat16_t> prob;
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoreAddr));
    prob.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probAddr));
    const SoftMaxShapeInfo shape{Chunk, Pitch, Chunk, Pitch};
    SoftMaxTiling tiling{};
    tiling.srcM = tiling.outMaxM = tiling.splitM = tiling.reduceM = Chunk;
    tiling.srcK = tiling.splitK = Pitch;
    tiling.srcSize = tiling.splitSize = Elements;
    tiling.outMaxK = tiling.reduceK = ReduceBlock;
    tiling.outMaxSize = tiling.reduceSize = Chunk * ReduceBlock;
    tiling.rangeM = 1;
    const BinaryRepeatParams rowBias{1, 1, 1, RowBlocks, RowBlocks, 0};

    constexpr int total = TilesPerBlock;
    int slot = 0;
    for (int index = 0; index < total; ++index) {
        const Tile tile = GetTile(block, index);
        const int offset = (block * Slots + slot) * Rows * Pitch + lane * Chunk * Pitch;
        CrossCoreWaitFlag(ScoresReady + slot);
        auto x = scoreQ.AllocTensor<float>();
        DataCopy(x, scores[offset], Elements);
        scoreQ.EnQue(x);
        x = scoreQ.DeQue<float>();
        Muls(x, x, Scale, Elements);
        PipeBarrier<PIPE_V>();
        const auto biasTail = tile.view == 0 ? bias308 : bias280;
        Add(x[256], x[256], biasTail, VectorLanes, Chunk, rowBias);
        PipeBarrier<PIPE_V>();
        SoftMax<float>(x, x, work, tiling, shape);
        PipeBarrier<PIPE_V>();
        auto p = probQ.AllocTensor<bfloat16_t>();
        Cast(p, x, RoundMode::CAST_RINT, Elements);
        scoreQ.FreeTensor(x);
        probQ.EnQue(p);
        p = probQ.DeQue<bfloat16_t>();
        DataCopy(prob[offset], p, Elements);
        probQ.FreeTensor(p);
        NotifyEvent<PIPE_MTE3>(ProbabilitiesReady + slot);
        slot ^= 1;
    }
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_vision_attention_bf16_910b(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR scores, GM_ADDR probabilities, GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int block = GetBlockIdx() / GetTaskRation();
    if ASCEND_IS_AIC {
        AttentionCube cube;
        cube.Run(q, k, v, scores, probabilities, out, block);
    }
    if ASCEND_IS_AIV {
        Vector(scores, probabilities, block, GetSubBlockIdx());
    }
}
