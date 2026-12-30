#include "kernel_operator.h"
#include "adv_api/activation/softmax.h"

using namespace AscendC;

namespace {
constexpr int Tokens = 384;
constexpr int Keys = 384;
constexpr int Heads = 8;
constexpr int KvHeads = 2;
constexpr int HeadDim = 256;
constexpr int CubeRows = 64;
constexpr int Tiles = Tokens / CubeRows;
constexpr int Blocks = 20;
constexpr int BlocksPerGroup = Blocks / KvHeads;
constexpr int TasksPerGroup = (Heads / KvHeads) * Tiles;
constexpr int Tasks = Heads * Tiles;
constexpr int MaxTasks = 3;
static_assert(Blocks % KvHeads == 0);
static_assert((TasksPerGroup + BlocksPerGroup - 1) / BlocksPerGroup <= MaxTasks);
constexpr int Slots = 4;
constexpr int Panel = 128;
constexpr int Panels = 3;
constexpr int Fractal = 16;
constexpr int QueryStride = Heads * HeadDim;
constexpr int CacheStride = KvHeads * HeadDim;
constexpr float Scale = 0.0625f;
constexpr float MaskValue = -1.0e20f;
constexpr int ScoresReady = 0;
constexpr int ProbabilitiesReady = 4;
constexpr int LoadReady = 5;
constexpr int Reuse = 7;
constexpr int PanelRows[Panels] = {128, 128, 128};
constexpr int PanelRowStart[Panels] = {0, 128, 256};
constexpr int PanelKeyOffset[Panels] = {0, 32768, 65536};
constexpr int PanelProbOffset[Panels] = {0, 8192, 16384};
// Inner-core event ids (each HardEvent family has its own 0..7 space).
constexpr int KeyReady = 0;
constexpr int ValueReady = 3;
constexpr int LoadFlag = 6;
constexpr int QueryFree = 6;
constexpr int ProbFree = 7;
static_assert(Tokens % CubeRows == 0 && Keys == Tokens);
static_assert(PanelRows[Panels - 1] == Keys - (Panels - 1) * Panel &&
              PanelRows[Panels - 1] % Fractal == 0);
static_assert(PanelKeyOffset[Panels - 1] + PanelRows[Panels - 1] * HeadDim ==
              Keys * HeadDim);
static_assert(PanelProbOffset[Panels - 1] + PanelRows[Panels - 1] * CubeRows ==
              CubeRows * Keys);
static_assert(2 * Heads / KvHeads == Heads && Heads % KvHeads == 0);

// Balanced task partition within each key/value group. Each group has 24
// tasks (four query heads over six 64-row query tiles) split across its ten
// blocks with equal two-or-three task counts and panel work of 5 or 4 key
// panels per block. All tasks in one block share the group's key/value head,
// so one panel load serves the block.
constexpr int GroupTaskCount[BlocksPerGroup] = {3, 3, 3, 3, 2, 2, 2, 2, 2, 2};
constexpr int GroupTaskIds[BlocksPerGroup][MaxTasks] = {
    {4, 0, 1},
    {10, 6, 7},
    {16, 12, 13},
    {22, 18, 19},
    {5, 2, -1},
    {11, 8, -1},
    {17, 14, -1},
    {23, 20, -1},
    {3, 9, -1},
    {15, 21, -1},
};
static_assert(TasksPerGroup == 24 && TasksPerGroup / BlocksPerGroup <= MaxTasks);

__aicore__ inline int TaskPanels(int tile, int causal) {
    if (causal == 0) return Panels;
    // Only the causal cumulative mask reaches this fast path. Query rows in
    // tile t cover [64t, 64t+64), so keys at or past 64(t+1) are excluded for
    // every row of the tile and contribute exact zero probabilities.
    const int keysNeeded = (tile + 1) * CubeRows;
    return (keysNeeded + Panel - 1) / Panel;
}

__aicore__ inline int TilePanelEnd(int panels) {
    return panels == Panels ? Keys : panels * Panel;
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
// one Vector lane are normalized in a single SoftMax pass. The temporary
// reuses the dead mask-bias buffer.
template <int PanelEnd>
__aicore__ inline void CausalSoftMax(const LocalTensor<float>& x,
                                     const LocalTensor<float>& temp,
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
    SoftMax<float>(temp, x, work, causalTiling, causalShape);
    PipeBarrier<PIPE_V>();
    Cast(p, temp, RoundMode::CAST_RINT, Elem);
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
        static_assert(Panel * HeadDim * sizeof(bfloat16_t) <= 64 * 1024);
        InitSocState();

        queryL1 = LocalTensor<bfloat16_t>(TPosition::A1, 0, QueryElements);
        probL1 = LocalTensor<bfloat16_t>(TPosition::A1, ProbOffset, ProbElements);
        keyL1 = LocalTensor<bfloat16_t>(TPosition::B1, KeyOffset, KeyElements);
        valueL1 = LocalTensor<bfloat16_t>(TPosition::B1, ValueOffset, KeyElements);
        a2 = LocalTensor<bfloat16_t>(TPosition::A2, 0, ProbElements);
        b2 = LocalTensor<bfloat16_t>(TPosition::B2, 0, Panel * HeadDim);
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

        int segmentPanels = 1;
        for (int j = 0; j < count; ++j) {
            const int t = taskBase + GroupTaskIds[localBlock][j];
            const int panels = TaskPanels(t % Tiles, causal);
            if (panels > segmentPanels) segmentPanels = panels;
        }

        // Load the shared key and value panels once for every task of this
        // block. K and V occupy disjoint L1 regions so value loads overlap
        // the query/key products.
        for (int panel = 0; panel < segmentPanels; ++panel) {
            const int rows = PanelRows[panel];
            DataCopy(keyL1[PanelKeyOffset[panel]],
                     k[PanelRowStart[panel] * CacheStride + kvOffset],
                     Nd2NzParams{1, static_cast<uint16_t>(rows), HeadDim, 0,
                                 CacheStride, static_cast<uint16_t>(rows), 1, 0});
            SetFlag<HardEvent::MTE2_MTE1>(KeyReady + panel);
        }
        for (int panel = 0; panel < segmentPanels; ++panel) {
            const int rows = PanelRows[panel];
            DataCopy(valueL1[PanelKeyOffset[panel]],
                     v[PanelRowStart[panel] * CacheStride + kvOffset],
                     Nd2NzParams{1, static_cast<uint16_t>(rows), HeadDim, 0,
                                 CacheStride, static_cast<uint16_t>(rows), 1, 0});
            SetFlag<HardEvent::MTE2_MTE1>(ValueReady + panel);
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
        const int panels = TaskPanels(tile.index, causal);
        WaitFlag<HardEvent::MTE1_MTE2>(QueryFree);
        DataCopy(queryL1, q[rowBase * QueryStride + tile.head * HeadDim],
                 Nd2NzParams{1, CubeRows, HeadDim, 0, QueryStride, CubeRows, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(LoadFlag);
        WaitFlag<HardEvent::MTE2_MTE1>(LoadFlag);
        for (int panel = 0; panel < panels; ++panel) {
            const int rows = PanelRows[panel];
            WaitFlag<HardEvent::M_MTE1>(Reuse);
            if (panel == 0) {
                LoadA(a2, queryL1, HeadDim);
            }
            if ((keyReady & (1u << panel)) == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(KeyReady + panel);
                keyReady |= 1u << panel;
            }
            LoadData(b2, keyL1[PanelKeyOffset[panel]],
                     LoadData2DParams{0, static_cast<uint8_t>(rows * HeadDim / 256),
                                      1, 0, 0, false, 0});
            SetFlag<HardEvent::MTE1_M>(LoadReady);
            WaitFlag<HardEvent::MTE1_M>(LoadReady);
            if (panel == 0) {
                WaitFlag<HardEvent::FIX_M>(Reuse);
            }
            Mmad(acc[PanelProbOffset[panel]], a2, b2,
                 MmadParams{CubeRows, static_cast<uint16_t>(rows), HeadDim,
                            0, false, true});
            SetFlag<HardEvent::M_MTE1>(Reuse);
        }
        SetFlag<HardEvent::MTE1_MTE2>(QueryFree);
        SetFlag<HardEvent::M_FIX>(LoadReady);
        WaitFlag<HardEvent::M_FIX>(LoadReady);
        const int slot = task;
        const int scoreOffset = (blockIndex * Slots + slot) * CubeRows * Keys;
        Fixpipe(scores[scoreOffset], acc,
                FixpipeParamsV220{static_cast<uint16_t>(TilePanelEnd(panels)), CubeRows,
                                  CubeRows, Keys, false, QuantMode_t::NoQuant,
                                  0, 1, 0, 0, 0});
        SetFlag<HardEvent::FIX_M>(Reuse);
        NotifyEvent<PIPE_FIX>(ScoresReady + slot);
    }

    __aicore__ inline void Pv(const Tile& tile, int task, int causal) {
        const int rowBase = tile.index * CubeRows;
        const int panels = TaskPanels(tile.index, causal);
        const int panelEnd = TilePanelEnd(panels);
        const int probOffset = (blockIndex * MaxTasks + task) * CubeRows * Keys;
        WaitFlag<HardEvent::MTE1_MTE2>(ProbFree);
        CrossCoreWaitFlag(ProbabilitiesReady + task);
        DataCopy(probL1, prob[probOffset],
                 Nd2NzParams{1, CubeRows, static_cast<uint16_t>(panelEnd), 0,
                             Keys, CubeRows, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(LoadFlag);
        WaitFlag<HardEvent::MTE2_MTE1>(LoadFlag);
        const uint8_t padding[4] = {};
        for (int panel = 0; panel < panels; ++panel) {
            const int rows = PanelRows[panel];
            WaitFlag<HardEvent::M_MTE1>(Reuse);
            LoadA(a2, probL1[PanelProbOffset[panel]], static_cast<uint16_t>(rows));
            if ((valueReady & (1u << panel)) == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(ValueReady + panel);
                valueReady |= 1u << panel;
            }
            SetFmatrix(1, static_cast<uint16_t>(rows), padding, FmatrixMode::FMATRIX_RIGHT);
            loadV.l1W = static_cast<uint16_t>(rows);
            loadV.mExtension = static_cast<uint16_t>(rows);
            LoadData(b2, valueL1[PanelKeyOffset[panel]], loadV);
            SetFlag<HardEvent::MTE1_M>(LoadReady);
            WaitFlag<HardEvent::MTE1_M>(LoadReady);
            if (panel == 0) {
                WaitFlag<HardEvent::FIX_M>(Reuse);
            }
            Mmad(acc, a2, b2,
                 MmadParams{CubeRows, HeadDim, static_cast<uint16_t>(rows),
                            0, false, panel == 0});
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
    constexpr int StageOffset = WorkOffset + WorkBytes;
    constexpr int LaneBytes =
        StageOffset + MaskElements * (sizeof(int8_t) + sizeof(half));
    static_assert(RowSplit % ReduceBlock == 0);
    static_assert(LaneBytes <= 192 * 1024);

    // Each AIV subcore owns its own UB, so both lanes address from zero.
    const LocalTensor<int8_t> excluded(TPosition::VECCALC, StageOffset, MaskElements);
    const LocalTensor<half> halves(TPosition::VECCALC, StageOffset + MaskElements, MaskElements);
    const LocalTensor<float> bias(TPosition::VECCALC, 0, MaskElements);
    const LocalTensor<float> x(TPosition::VECCALC, ScoreOffset, Elements);
    const LocalTensor<bfloat16_t> p(TPosition::VECCALC, ProbOffset, Elements);
    const LocalTensor<uint8_t> work(TPosition::VECCALC, WorkOffset, WorkBytes);

    GlobalTensor<int8_t> mask;
    GlobalTensor<float> scores;
    GlobalTensor<bfloat16_t> prob;
    mask.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(maskAddr));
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
        CrossCoreWaitFlag(ScoresReady + slot);
        const int scoreOffset = (block * Slots + slot) * CubeRows * Keys + row * Keys;
        const int probOffset = (block * MaxTasks + local) * CubeRows * Keys + row * Keys;
        if (causal != 0) {
            // Only the causal cumulative prompt mask reaches this path. Load
            // the live [RowSplit, panelEnd] mask slice, widen it to the same
            // additive bias (0 for visible, -1e20 for excluded), and skip
            // trailing key panels that are fully excluded for every query row
            // in this tile. Skipped probabilities are exact zero terms in the
            // retained SoftMax and PV accumulation.
            const int panels = TaskPanels(tile, 1);
            const int panelEnd = TilePanelEnd(panels);
            const int elem = RowSplit * panelEnd;
            const int blocks = panelEnd / 8;
            const int gap = (Keys - panelEnd) / 8;
            // The full [RowSplit, Keys] mask slice starts on a 32-byte boundary
            // (row and tile offsets are multiples of 32 and 64 rows of 384
            // bytes) and is a whole number of 32-byte blocks, so one aligned
            // DataCopy replaces the byte-granular DataCopyPad path. The bias is
            // then added to the compact [RowSplit, panelEnd] score window with
            // strided adds (the 384-float bias pitch is 48 blocks).
            const int maskOffset = (tile * CubeRows + row) * Keys;
            DataCopy(excluded, mask[maskOffset], MaskElements);
            DataCopy(x, scores[scoreOffset],
                     DataCopyParams{static_cast<uint16_t>(RowSplit),
                                    static_cast<uint16_t>(blocks),
                                    static_cast<uint16_t>(gap), 0});
            SetFlag<HardEvent::MTE2_V>(LoadReady);
            WaitFlag<HardEvent::MTE2_V>(LoadReady);
            Cast(halves, excluded, RoundMode::CAST_NONE, MaskElements);
            Muls(x, x, Scale, elem);
            PipeBarrier<PIPE_V>();
            Cast(bias, halves, RoundMode::CAST_NONE, MaskElements);
            PipeBarrier<PIPE_V>();
            Muls(bias, bias, MaskValue, MaskElements);
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams biasAdd{
                1, 1, 1, static_cast<uint8_t>(panelEnd / 8),
                static_cast<uint8_t>(panelEnd / 8), static_cast<uint8_t>(Keys / 8)};
            for (int col = 0; col < panelEnd; col += 64) {
                const int chunk = panelEnd - col < 64 ? panelEnd - col : 64;
                Add(x[col], x[col], bias[col], chunk, RowSplit, biasAdd);
            }
            PipeBarrier<PIPE_V>();
            switch (panels) {
                case 1:
                    CausalSoftMax<128>(x, bias, p, work);
                    break;
                case 2:
                    CausalSoftMax<256>(x, bias, p, work);
                    break;
                default:
                    CausalSoftMax<384>(x, bias, p, work);
                    break;
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(LoadReady);
            WaitFlag<HardEvent::V_MTE2>(LoadReady);
            SetFlag<HardEvent::V_MTE3>(LoadReady);
            WaitFlag<HardEvent::V_MTE3>(LoadReady);
            const int probBlocks = panelEnd / 16;
            const int probGap = (Keys - panelEnd) / 16;
            DataCopy(prob[probOffset], p,
                     DataCopyParams{static_cast<uint16_t>(RowSplit),
                                    static_cast<uint16_t>(probBlocks), 0,
                                    static_cast<uint16_t>(probGap)});
            SetFlag<HardEvent::MTE3_V>(LoadReady);
            WaitFlag<HardEvent::MTE3_V>(LoadReady);
            NotifyEvent<PIPE_MTE3>(ProbabilitiesReady + slot);
            continue;
        }
        const int maskOffset = (tile * CubeRows + row) * Keys;
        DataCopy(excluded, mask[maskOffset], MaskElements);
        SetFlag<HardEvent::MTE2_V>(LoadReady);
        WaitFlag<HardEvent::MTE2_V>(LoadReady);
        Cast(halves, excluded, RoundMode::CAST_NONE, MaskElements);
        PipeBarrier<PIPE_V>();
        Cast(bias, halves, RoundMode::CAST_NONE, MaskElements);
        PipeBarrier<PIPE_V>();
        Muls(bias, bias, MaskValue, MaskElements);
        SetFlag<HardEvent::V_MTE2>(LoadReady);
        WaitFlag<HardEvent::V_MTE2>(LoadReady);
        DataCopy(x, scores[scoreOffset], Elements);
        SetFlag<HardEvent::MTE2_V>(LoadReady);
        WaitFlag<HardEvent::MTE2_V>(LoadReady);
        Muls(x, x, Scale, Elements);
        PipeBarrier<PIPE_V>();
        Add(x, x, bias, Elements);
        PipeBarrier<PIPE_V>();
        SoftMax<float>(x, x, work, tiling, shape);
        PipeBarrier<PIPE_V>();
        Cast(p, x, RoundMode::CAST_RINT, Elements);
        SetFlag<HardEvent::V_MTE2>(LoadReady);
        WaitFlag<HardEvent::V_MTE2>(LoadReady);
        SetFlag<HardEvent::V_MTE3>(LoadReady);
        WaitFlag<HardEvent::V_MTE3>(LoadReady);
        DataCopy(prob[probOffset], p, Elements);
        SetFlag<HardEvent::MTE3_V>(LoadReady);
        WaitFlag<HardEvent::MTE3_V>(LoadReady);
        NotifyEvent<PIPE_MTE3>(ProbabilitiesReady + slot);
    }
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_prefill_attention_384_bf16_910b(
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
