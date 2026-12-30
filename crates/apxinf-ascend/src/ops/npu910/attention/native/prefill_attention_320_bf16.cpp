#include "kernel_operator.h"
#include "adv_api/activation/softmax.h"

using namespace AscendC;

namespace {
constexpr int Tokens = 320;
constexpr int Keys = 384;
// The suffix path covers prompt rows 64..383; keys 0..63 are cached.
constexpr int QueryOffset = 64;
constexpr int Heads = 8;
constexpr int KvHeads = 2;
constexpr int HeadDim = 256;
constexpr int CubeRows = 64;
constexpr int Tiles = Tokens / CubeRows;
constexpr int Blocks = 20;
constexpr int BlocksPerGroup = Blocks / KvHeads;
constexpr int TasksPerGroup = (Heads / KvHeads) * Tiles;
constexpr int Tasks = Heads * Tiles;
constexpr int MaxTasks = 2;
static_assert(Blocks % KvHeads == 0);
static_assert(TasksPerGroup == 20 && TasksPerGroup == BlocksPerGroup * MaxTasks);
constexpr int Slots = 2;
// Keys are loaded and multiplied in 64-key sub-panels so a query tile only
// touches the exact cumulative window its rows can see (128/192/256/320/384).
constexpr int SubKeys = 64;
constexpr int SubPanels = Keys / SubKeys;
static_assert(Keys % SubKeys == 0 && SubPanels <= 6);
constexpr int Fractal = 16;
constexpr int QueryStride = Heads * HeadDim;
constexpr int CacheStride = KvHeads * HeadDim;
constexpr float Scale = 0.0625f;
constexpr int ScoresReady = 0;
constexpr int ProbabilitiesReady = 4;
// Sub-panels are loaded in 128-key pairs, so at most three Key/Value flags
// (ids 0..2 and 3..5) cover every segment.
constexpr int LoadReady = 5;
constexpr int Reuse = 7;
constexpr int PanelRows[SubPanels] = {SubKeys, SubKeys, SubKeys, SubKeys, SubKeys, SubKeys};
// L1 element offsets: six disjoint 64x256 BF16 key/value sub-panels.
constexpr int PanelKeyOffset[SubPanels] = {0,   16384, 32768, 49152, 65536, 81920};
// NZ column-block offsets in the probability tile, and L0C column offsets in
// the score accumulator: one 64-row x 64-column block is 4096 elements.
constexpr int PanelProbOffset[SubPanels] = {0, 4096, 8192, 12288, 16384, 20480};
// Inner-core event ids (each HardEvent family has its own 0..7 space).
constexpr int KeyReady = 0;
constexpr int ValueReady = 3;
constexpr int LoadFlag = 6;
constexpr int QueryFree = 6;
constexpr int ProbFree = 7;
static_assert(Tokens % CubeRows == 0 && Keys % CubeRows == 0);
static_assert(PanelKeyOffset[SubPanels - 1] + SubKeys * HeadDim == Keys * HeadDim);
static_assert(PanelProbOffset[SubPanels - 1] + SubKeys * CubeRows == CubeRows * Keys);
static_assert(2 * Heads / KvHeads == Heads && Heads % KvHeads == 0);

// Balanced task partition within each key/value group. Each group has 20
// tasks (four query heads over five 64-row suffix tiles) split across its ten
// blocks with two tasks each. All tasks in one block share the group's
// key/value head, so one panel load serves the block.
constexpr int GroupTaskCount[BlocksPerGroup] = {2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
constexpr int GroupTaskIds[BlocksPerGroup][MaxTasks] = {
    {3, 0},
    {8, 5},
    {13, 10},
    {18, 15},
    {4, 1},
    {9, 6},
    {14, 11},
    {19, 16},
    {2, 7},
    {12, 17},
};
static_assert(TasksPerGroup == 20 && TasksPerGroup == BlocksPerGroup * MaxTasks);

__aicore__ inline int TaskKeys(int tile, int causal) {
    if (causal == 0) return Keys;
    // Only the causal cumulative suffix mask reaches this fast path. Suffix
    // query tile t covers prompt rows [QueryOffset+64t, QueryOffset+64(t+1)),
    // so keys at or past QueryOffset+64(t+1) are excluded for every row of
    // the tile and contribute exact zero probabilities. Every window is a
    // multiple of SubKeys (128, 192, 256, 320, 384).
    const int keysNeeded = QueryOffset + (tile + 1) * CubeRows;
    return keysNeeded < Keys ? keysNeeded : Keys;
}

__aicore__ inline void LoadA(const LocalTensor<bfloat16_t>& dst,
                             const LocalTensor<bfloat16_t>& src, uint16_t channels) {
    LoadData3DParamsV2<bfloat16_t> params;
    params.l1H = 1;
    params.l1W = CubeRows;
    params.channelSize = channels;
    params.kExtension = channels;
    params.mExtension = CubeRows;
    LoadData(dst, src, params);
}

// Compile-time key window keeps SoftMaxShapeInfo fields constant-expression
// for both the CANN adv API and the host emulation mock. The 32 score rows of
// one Vector lane are normalized in place in a single SoftMax pass.
template <int PanelEnd>
__aicore__ inline void CausalSoftMax(const LocalTensor<float>& x,
                                     const LocalTensor<bfloat16_t>& p,
                                     const LocalTensor<uint8_t>& work) {
    constexpr int RowSplit = CubeRows / 2;
    constexpr int ReduceBlock = 8;
    constexpr int Elem = RowSplit * PanelEnd;
    static_assert(RowSplit % 16 == 0);
    const SoftMaxShapeInfo causalShape{RowSplit, PanelEnd, RowSplit, PanelEnd};
    SoftMaxTiling causalTiling{};
    causalTiling.srcM = causalTiling.outMaxM = causalTiling.splitM =
        causalTiling.reduceM = RowSplit;
    causalTiling.srcK = causalTiling.splitK = PanelEnd;
    causalTiling.srcSize = causalTiling.splitSize = Elem;
    causalTiling.outMaxK = causalTiling.reduceK = ReduceBlock;
    causalTiling.outMaxSize = causalTiling.reduceSize = RowSplit * ReduceBlock;
    causalTiling.rangeM = 1;
    SoftMax<float>(x, x, work, causalTiling, causalShape);
    PipeBarrier<PIPE_V>();
    Cast(p, x, RoundMode::CAST_RINT, Elem);
}

class AttentionCube {
public:
    __aicore__ inline void Run(GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
                              GM_ADDR scoreAddr, GM_ADDR probAddr, GM_ADDR outAddr,
                              int block, int causal) {
        blockIndex = block;
        constexpr int QueryElements = CubeRows * HeadDim;
        constexpr int ProbElements = CubeRows * Keys;
        constexpr int KeyElements = Keys * HeadDim;
        constexpr int AccElements = CubeRows * Keys;
        constexpr int ProbOffset = QueryElements * sizeof(bfloat16_t);
        constexpr int KeyOffset = ProbOffset + ProbElements * sizeof(bfloat16_t);
        constexpr int ValueOffset = KeyOffset + KeyElements * sizeof(bfloat16_t);
        static_assert(ValueOffset + KeyElements * sizeof(bfloat16_t) <= 512 * 1024);
        static_assert(QueryElements * sizeof(bfloat16_t) <= 64 * 1024);
        static_assert(ProbElements * sizeof(bfloat16_t) <= 64 * 1024);
        static_assert(AccElements * sizeof(float) <= 128 * 1024);
        static_assert(SubKeys * HeadDim * sizeof(bfloat16_t) <= 64 * 1024);
        InitSocState();

        queryL1 = LocalTensor<bfloat16_t>(TPosition::A1, 0, QueryElements);
        probL1 = LocalTensor<bfloat16_t>(TPosition::A1, ProbOffset, ProbElements);
        keyL1 = LocalTensor<bfloat16_t>(TPosition::B1, KeyOffset, KeyElements);
        valueL1 = LocalTensor<bfloat16_t>(TPosition::B1, ValueOffset, KeyElements);
        a2 = LocalTensor<bfloat16_t>(TPosition::A2, 0, ProbElements);
        b2 = LocalTensor<bfloat16_t>(TPosition::B2, 0, SubKeys * HeadDim);
        acc = LocalTensor<float>(TPosition::CO1, 0, AccElements);

        q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qAddr));
        k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kAddr));
        v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vAddr));
        prob.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probAddr));
        scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoreAddr));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outAddr));

        loadV.l1H = 1;
        loadV.fMatrixCtrl = true;
        loadV.channelSize = HeadDim;
        loadV.kExtension = HeadDim;

        const int group = block / BlocksPerGroup;
        const int localBlock = block % BlocksPerGroup;
        const int count = GroupTaskCount[localBlock];
        const int kvOffset = group * HeadDim;
        const int taskBase = group * TasksPerGroup;

        int segmentKeys = SubKeys;
        for (int j = 0; j < count; ++j) {
            const int t = taskBase + GroupTaskIds[localBlock][j];
            const int keys = TaskKeys(t % Tiles, causal);
            if (keys > segmentKeys) segmentKeys = keys;
        }
        const int segmentSub = segmentKeys / SubKeys;
        const int segmentPairs = (segmentSub + 1) / 2;

        // Load the shared key and value sub-panels once for every task of this
        // block, signalling one flag per 128-key pair. K and V occupy disjoint
        // L1 regions so value loads overlap the query/key products.
        for (int pair = 0; pair < segmentPairs; ++pair) {
            for (int s = pair * 2; s < pair * 2 + 2 && s < segmentSub; ++s) {
                DataCopy(keyL1[PanelKeyOffset[s]],
                         k[s * SubKeys * CacheStride + kvOffset],
                         Nd2NzParams{1, SubKeys, HeadDim, 0, CacheStride, SubKeys, 1, 0});
            }
            SetFlag<HardEvent::MTE2_MTE1>(KeyReady + pair);
        }
        for (int pair = 0; pair < segmentPairs; ++pair) {
            for (int s = pair * 2; s < pair * 2 + 2 && s < segmentSub; ++s) {
                DataCopy(valueL1[PanelKeyOffset[s]],
                         v[s * SubKeys * CacheStride + kvOffset],
                         Nd2NzParams{1, SubKeys, HeadDim, 0, CacheStride, SubKeys, 1, 0});
            }
            SetFlag<HardEvent::MTE2_MTE1>(ValueReady + pair);
        }
        SetFlag<HardEvent::MTE1_MTE2>(QueryFree);
        SetFlag<HardEvent::MTE1_MTE2>(ProbFree);
        SetFlag<HardEvent::M_MTE1>(Reuse);
        SetFlag<HardEvent::FIX_M>(Reuse);

        // Interleave the query/key product of task j with the
        // probability/value product of task j-1 so the Vector softmax of one
        // task overlaps the Cube work of the next.
        for (int j = 0; j < count; ++j) {
            const int t = taskBase + GroupTaskIds[localBlock][j];
            const Tile current{t / Tiles, t % Tiles};
            Qk(current, j, causal);
            if (j > 0) {
                const int prev = taskBase + GroupTaskIds[localBlock][j - 1];
                const Tile previous{prev / Tiles, prev % Tiles};
                Pv(previous, j - 1, causal);
            }
        }
        const int last = taskBase + GroupTaskIds[localBlock][count - 1];
        const Tile finalTile{last / Tiles, last % Tiles};
        Pv(finalTile, count - 1, causal);

        WaitFlag<HardEvent::MTE1_MTE2>(QueryFree);
        WaitFlag<HardEvent::MTE1_MTE2>(ProbFree);
        WaitFlag<HardEvent::M_MTE1>(Reuse);
        WaitFlag<HardEvent::FIX_M>(Reuse);
    }

private:
    struct Tile {
        int head;
        int index;
    };

    __aicore__ inline void Qk(const Tile& tile, int task, int causal) {
        const int rowBase = tile.index * CubeRows;
        const int keys = TaskKeys(tile.index, causal);
        const int sub = keys / SubKeys;
        WaitFlag<HardEvent::MTE1_MTE2>(QueryFree);
        DataCopy(queryL1, q[rowBase * QueryStride + tile.head * HeadDim],
                 Nd2NzParams{1, CubeRows, HeadDim, 0, QueryStride, CubeRows, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(LoadFlag);
        WaitFlag<HardEvent::MTE2_MTE1>(LoadFlag);
        for (int s = 0; s < sub; ++s) {
            WaitFlag<HardEvent::M_MTE1>(Reuse);
            if (s == 0) {
                LoadA(a2, queryL1, HeadDim);
            }
            const int pair = s / 2;
            if ((keyReady & (1u << pair)) == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(KeyReady + pair);
                keyReady |= 1u << pair;
            }
            LoadData(b2, keyL1[PanelKeyOffset[s]],
                     LoadData2DParams{0, static_cast<uint8_t>(SubKeys * HeadDim / 256),
                                      1, 0, 0, false, 0});
            SetFlag<HardEvent::MTE1_M>(LoadReady);
            WaitFlag<HardEvent::MTE1_M>(LoadReady);
            if (s == 0) {
                WaitFlag<HardEvent::FIX_M>(Reuse);
            }
            Mmad(acc[PanelProbOffset[s]], a2, b2,
                 MmadParams{CubeRows, static_cast<uint16_t>(SubKeys), HeadDim,
                            0, false, true});
            SetFlag<HardEvent::M_MTE1>(Reuse);
        }
        SetFlag<HardEvent::MTE1_MTE2>(QueryFree);
        SetFlag<HardEvent::M_FIX>(LoadReady);
        WaitFlag<HardEvent::M_FIX>(LoadReady);
        const int slot = task;
        const int scoreOffset = (blockIndex * Slots + slot) * CubeRows * Keys;
        // Each task's active score window [CubeRows, keys] is stored compactly
        // (row pitch keys) so the Vector lane reads one contiguous slice and
        // trailing panels cost no memory traffic.
        Fixpipe(scores[scoreOffset], acc,
                FixpipeParamsV220{static_cast<uint16_t>(keys), CubeRows,
                                  CubeRows, static_cast<uint16_t>(keys), false,
                                  QuantMode_t::NoQuant, 0, 1, 0, 0, 0});
        SetFlag<HardEvent::FIX_M>(Reuse);
        NotifyEvent<PIPE_FIX>(ScoresReady + slot);
    }

    __aicore__ inline void Pv(const Tile& tile, int task, int causal) {
        const int rowBase = tile.index * CubeRows;
        const int keys = TaskKeys(tile.index, causal);
        const int sub = keys / SubKeys;
        const int probOffset = (blockIndex * MaxTasks + task) * CubeRows * Keys;
        WaitFlag<HardEvent::MTE1_MTE2>(ProbFree);
        CrossCoreWaitFlag(ProbabilitiesReady + task);
        DataCopy(probL1, prob[probOffset],
                 Nd2NzParams{1, CubeRows, static_cast<uint16_t>(keys), 0,
                             static_cast<uint16_t>(keys), CubeRows, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(LoadFlag);
        WaitFlag<HardEvent::MTE2_MTE1>(LoadFlag);
        const uint8_t padding[4] = {};
        for (int s = 0; s < sub; ++s) {
            WaitFlag<HardEvent::M_MTE1>(Reuse);
            LoadA(a2, probL1[PanelProbOffset[s]], static_cast<uint16_t>(SubKeys));
            const int pair = s / 2;
            if ((valueReady & (1u << pair)) == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(ValueReady + pair);
                valueReady |= 1u << pair;
            }
            SetFmatrix(1, static_cast<uint16_t>(SubKeys), padding, FmatrixMode::FMATRIX_RIGHT);
            loadV.l1W = static_cast<uint16_t>(SubKeys);
            loadV.mExtension = static_cast<uint16_t>(SubKeys);
            LoadData(b2, valueL1[PanelKeyOffset[s]], loadV);
            SetFlag<HardEvent::MTE1_M>(LoadReady);
            WaitFlag<HardEvent::MTE1_M>(LoadReady);
            if (s == 0) {
                WaitFlag<HardEvent::FIX_M>(Reuse);
            }
            Mmad(acc, a2, b2,
                 MmadParams{CubeRows, HeadDim, static_cast<uint16_t>(SubKeys),
                            0, false, s == 0});
            SetFlag<HardEvent::M_MTE1>(Reuse);
        }
        SetFlag<HardEvent::MTE1_MTE2>(ProbFree);
        SetFlag<HardEvent::M_FIX>(LoadReady);
        WaitFlag<HardEvent::M_FIX>(LoadReady);
        Fixpipe(output[rowBase * QueryStride + tile.head * HeadDim], acc,
                FixpipeParamsV220{HeadDim, CubeRows, CubeRows, QueryStride,
                                  false, QuantMode_t::F322BF16, 0, 1, 0, 0, 0});
        SetFlag<HardEvent::FIX_M>(Reuse);
    }

    LocalTensor<bfloat16_t> queryL1, probL1, keyL1, valueL1, a2, b2;
    LocalTensor<float> acc;
    GlobalTensor<bfloat16_t> q, k, v, prob, output;
    GlobalTensor<float> scores;
    LoadData3DParamsV2<bfloat16_t> loadV;
    uint32_t keyReady = 0;
    uint32_t valueReady = 0;
    int blockIndex = 0;
};

__aicore__ inline void Vector(GM_ADDR maskAddr, GM_ADDR scoreAddr, GM_ADDR probAddr,
                              int block, int lane, int causal) {
    constexpr int RowSplit = CubeRows / 2;
    constexpr int Elements = RowSplit * Keys;
    constexpr int MaskElements = RowSplit * Keys;
    constexpr int ReduceBlock = 8;
    constexpr int WorkBytes = RowSplit * (64 + 2 * ReduceBlock) * sizeof(float);
    constexpr int ScoreOffset = MaskElements * sizeof(float);
    constexpr int ProbOffset = ScoreOffset + Elements * sizeof(float);
    constexpr int WorkOffset = ProbOffset + Elements * sizeof(bfloat16_t);
    constexpr int LaneBytes = WorkOffset + WorkBytes;
    static_assert(RowSplit % ReduceBlock == 0);
    static_assert(LaneBytes <= 192 * 1024);

    // Each AIV subcore owns its own UB, so both lanes address from zero.
    const LocalTensor<float> bias(TPosition::VECCALC, 0, MaskElements);
    const LocalTensor<float> x(TPosition::VECCALC, ScoreOffset, Elements);
    const LocalTensor<bfloat16_t> p(TPosition::VECCALC, ProbOffset, Elements);
    const LocalTensor<uint8_t> work(TPosition::VECCALC, WorkOffset, WorkBytes);

    GlobalTensor<float> biasGm;
    GlobalTensor<float> scores;
    GlobalTensor<bfloat16_t> prob;
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(maskAddr));
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoreAddr));
    prob.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probAddr));

    InitSocState();
    const SoftMaxShapeInfo shape{RowSplit, Keys, RowSplit, Keys};
    SoftMaxTiling tiling{};
    tiling.srcM = tiling.outMaxM = tiling.splitM = tiling.reduceM = RowSplit;
    tiling.srcK = tiling.splitK = Keys;
    tiling.srcSize = tiling.splitSize = Elements;
    tiling.outMaxK = tiling.reduceK = ReduceBlock;
    tiling.outMaxSize = tiling.reduceSize = RowSplit * ReduceBlock;
    tiling.rangeM = 1;
    const int row = lane * RowSplit;
    const int group = block / BlocksPerGroup;
    const int localBlock = block % BlocksPerGroup;
    const int count = GroupTaskCount[localBlock];
    const int taskBase = group * TasksPerGroup;

    for (int local = 0; local < count; ++local) {
        const int slot = local & (Slots - 1);
        const int t = taskBase + GroupTaskIds[localBlock][local];
        const int tile = t % Tiles;
        const int panelEnd = TaskKeys(tile, causal);
        const int elem = RowSplit * panelEnd;
        CrossCoreWaitFlag(ScoresReady + slot);
        // Compact task layout: rows of the active [RowSplit, panelEnd] window
        // are contiguous with row pitch panelEnd on both the score and
        // probability workspaces (the cube writes and reads the same pitch).
        const int scoreOffset = (block * Slots + slot) * CubeRows * Keys + row * panelEnd;
        const int probOffset = (block * MaxTasks + local) * CubeRows * Keys + row * panelEnd;
        const int maskOffset = (tile * CubeRows + row) * Keys;
        if (causal != 0) {
            // Only the causal cumulative prompt mask reaches this path. Load
            // the compact [RowSplit, panelEnd] slice of the precomputed
            // additive FP32 bias (0 for visible, -1e20 for excluded) and skip
            // trailing key sub-panels that are fully excluded for every query
            // row in this tile. Skipped probabilities are exact zero terms in
            // the retained SoftMax and PV accumulation.
            const int blocks = panelEnd / 8;
            const int gap = (Keys - panelEnd) / 8;
            DataCopy(bias, biasGm[maskOffset],
                     DataCopyParams{static_cast<uint16_t>(RowSplit),
                                    static_cast<uint16_t>(blocks),
                                    static_cast<uint16_t>(gap), 0});
            DataCopy(x, scores[scoreOffset], elem);
            SetFlag<HardEvent::MTE2_V>(LoadReady);
            WaitFlag<HardEvent::MTE2_V>(LoadReady);
            Muls(x, x, Scale, elem);
            PipeBarrier<PIPE_V>();
            Add(x, x, bias, elem);
            PipeBarrier<PIPE_V>();
            switch (panelEnd) {
                case 128:
                    CausalSoftMax<128>(x, p, work);
                    break;
                case 192:
                    CausalSoftMax<192>(x, p, work);
                    break;
                case 256:
                    CausalSoftMax<256>(x, p, work);
                    break;
                case 320:
                    CausalSoftMax<320>(x, p, work);
                    break;
                default:
                    CausalSoftMax<384>(x, p, work);
                    break;
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(LoadReady);
            WaitFlag<HardEvent::V_MTE2>(LoadReady);
            SetFlag<HardEvent::V_MTE3>(LoadReady);
            WaitFlag<HardEvent::V_MTE3>(LoadReady);
            DataCopy(prob[probOffset], p, elem);
            SetFlag<HardEvent::MTE3_V>(LoadReady);
            WaitFlag<HardEvent::MTE3_V>(LoadReady);
            NotifyEvent<PIPE_MTE3>(ProbabilitiesReady + slot);
            continue;
        }
        DataCopy(bias, biasGm[maskOffset], MaskElements);
        DataCopy(x, scores[scoreOffset], elem);
        SetFlag<HardEvent::MTE2_V>(LoadReady);
        WaitFlag<HardEvent::MTE2_V>(LoadReady);
        Muls(x, x, Scale, elem);
        PipeBarrier<PIPE_V>();
        Add(x, x, bias, elem);
        PipeBarrier<PIPE_V>();
        SoftMax<float>(x, x, work, tiling, shape);
        PipeBarrier<PIPE_V>();
        Cast(p, x, RoundMode::CAST_RINT, elem);
        SetFlag<HardEvent::V_MTE2>(LoadReady);
        WaitFlag<HardEvent::V_MTE2>(LoadReady);
        SetFlag<HardEvent::V_MTE3>(LoadReady);
        WaitFlag<HardEvent::V_MTE3>(LoadReady);
        DataCopy(prob[probOffset], p, elem);
        SetFlag<HardEvent::MTE3_V>(LoadReady);
        WaitFlag<HardEvent::MTE3_V>(LoadReady);
        NotifyEvent<PIPE_MTE3>(ProbabilitiesReady + slot);
    }
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_prefill_attention_320_bf16_910b(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask,
    GM_ADDR scores, GM_ADDR probabilities, GM_ADDR out, int causal) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int block = GetBlockIdx() / GetTaskRation();
    if ASCEND_IS_AIC {
        AttentionCube cube;
        cube.Run(q, k, v, scores, probabilities, out, block, causal);
    }
    if ASCEND_IS_AIV {
        Vector(mask, scores, probabilities, block, GetSubBlockIdx(), causal);
    }
}
