#include "kernel_operator.h"
#include "adv_api/activation/softmax.h"

using namespace AscendC;

namespace {
constexpr int Tokens = 528;
constexpr int Keys = 528;
constexpr int Heads = 8;
constexpr int KvHeads = 2;
constexpr int HeadDim = 256;
constexpr int CubeRows = 48;
constexpr int Tiles = Tokens / CubeRows;
constexpr int Blocks = 20;
constexpr int BlocksPerGroup = Blocks / KvHeads;
constexpr int TasksPerGroup = (Heads / KvHeads) * Tiles;
constexpr int Tasks = Heads * Tiles;
constexpr int MaxTasks = 5;
static_assert(Blocks % KvHeads == 0);
static_assert((TasksPerGroup + BlocksPerGroup - 1) / BlocksPerGroup <= MaxTasks);
constexpr int Slots = 4;
constexpr int Panel = 128;
constexpr int Panels = 5;
constexpr int Fractal = 16;
constexpr int QueryStride = Heads * HeadDim;
constexpr int CacheStride = KvHeads * HeadDim;
constexpr float Scale = 0.0625f;
constexpr float MaskValue = -1.0e20f;
constexpr int ScoresReady = 0;
constexpr int ProbabilitiesReady = 4;
constexpr int LoadReady = 5;
constexpr int Reuse = 7;
constexpr int KeyFree = 7;
constexpr int PanelRows[Panels] = {128, 128, 128, 128, 16};
constexpr int PanelRowStart[Panels] = {0, 128, 256, 384, 512};
constexpr int PanelKeyOffset[Panels] = {0, 32768, 65536, 98304, 131072};
constexpr int PanelProbOffset[Panels] = {0, 6144, 12288, 18432, 24576};
static_assert(Tokens % CubeRows == 0 && Keys == Tokens);
static_assert(PanelRows[4] == Keys - 4 * Panel && PanelRows[4] % Fractal == 0);
static_assert(PanelKeyOffset[4] + PanelRows[4] * HeadDim == Keys * HeadDim);
static_assert(PanelProbOffset[4] + PanelRows[4] * CubeRows == CubeRows * Keys);
static_assert(2 * Heads / KvHeads == Heads && Heads % KvHeads == 0);

// Balanced task partition within each key/value group. The 44 tasks of one
// group are split across its ten blocks so each block keeps a bounded number
// of tiles whose query-row spans cover comparable key ranges. All tasks in one
// block share the group's key/value head, so one panel load serves the block.
constexpr int GroupTaskCount[BlocksPerGroup] = {4, 4, 4, 4, 4, 4, 5, 5, 5, 5};
constexpr int GroupTaskIds[BlocksPerGroup][MaxTasks] = {
    {10, 17, 2, 24, -1},
    {21, 18, 3, 25, -1},
    {32, 27, 4, 26, -1},
    {43, 28, 13, 35, -1},
    {8, 41, 14, 36, -1},
    {9, 42, 15, 37, -1},
    {19, 5, 29, 0, 22},
    {20, 6, 38, 1, 23},
    {30, 7, 39, 11, 33},
    {31, 16, 40, 12, 34},
};
static_assert(TasksPerGroup == 44 && TasksPerGroup / BlocksPerGroup <= MaxTasks);

__aicore__ inline int TaskPanels(int tile, int causal) {
    if (causal == 0) return Panels;
    // Only the causal cumulative mask reaches this fast path. Query rows in
    // tile t cover [48t, 48t+48), so keys at or past 48(t+1) are excluded for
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
// for both the CANN adv API and the host emulation mock. The 24 score rows of
// one Vector lane are processed as two overlapping 16-row windows (rows 0..15
// and rows 8..23) so every SoftMax call uses the aligned 16-row shape. The
// overlapping rows 8..15 read the unmodified score buffer (dst is a separate
// temporary) and write identical probabilities, and the temporary reuses the
// dead mask-bias buffer.
template <int PanelEnd>
__aicore__ inline void CausalSoftMax(const LocalTensor<float>& x,
                                     const LocalTensor<float>& temp,
                                     const LocalTensor<bfloat16_t>& p,
                                     const LocalTensor<uint8_t>& work) {
    constexpr int RowSplit = CubeRows / 2;
    constexpr int SoftRows = 16;
    constexpr int ReduceBlock = 8;
    constexpr int Elem = SoftRows * PanelEnd;
    constexpr int TailRow = RowSplit - SoftRows;
    static_assert(RowSplit == 24 && SoftRows % 16 == 0);
    const SoftMaxShapeInfo causalShape{SoftRows, PanelEnd, SoftRows, PanelEnd};
    SoftMaxTiling causalTiling{};
    causalTiling.srcM = causalTiling.outMaxM = causalTiling.splitM =
        causalTiling.reduceM = SoftRows;
    causalTiling.srcK = causalTiling.splitK = PanelEnd;
    causalTiling.srcSize = causalTiling.splitSize = Elem;
    causalTiling.outMaxK = causalTiling.reduceK = ReduceBlock;
    causalTiling.outMaxSize = causalTiling.reduceSize = SoftRows * ReduceBlock;
    causalTiling.rangeM = 1;
    SoftMax<float>(temp, x, work, causalTiling, causalShape);
    PipeBarrier<PIPE_V>();
    Cast(p, temp, RoundMode::CAST_RINT, Elem);
    PipeBarrier<PIPE_V>();
    SoftMax<float>(temp, x[TailRow * PanelEnd], work, causalTiling, causalShape);
    PipeBarrier<PIPE_V>();
    Cast(p[TailRow * PanelEnd], temp, RoundMode::CAST_RINT, Elem);
}

__aicore__ inline void Cube(GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
                            GM_ADDR scoreAddr, GM_ADDR probAddr, GM_ADDR outAddr, int block,
                            int causal) {
    constexpr int QueryElements = CubeRows * HeadDim;
    constexpr int ProbElements = CubeRows * Keys;
    constexpr int KeyElements = Keys * HeadDim;
    constexpr int AccElements = CubeRows * Keys;
    constexpr int ProbOffset = 0;
    constexpr int KeyOffset = 51200;
    static_assert(KeyOffset + KeyElements * sizeof(bfloat16_t) <= 512 * 1024);
    static_assert(ProbOffset + ProbElements * sizeof(bfloat16_t) <= 64 * 1024);
    static_assert(AccElements * sizeof(float) <= 128 * 1024);

    GlobalTensor<bfloat16_t> q, k, v, prob, output;
    GlobalTensor<float> scores;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qAddr));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kAddr));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vAddr));
    prob.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probAddr));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outAddr));
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoreAddr));

    InitSocState();
    const LocalTensor<bfloat16_t> queryL1(TPosition::A1, 0, QueryElements);
    const LocalTensor<bfloat16_t> probL1(TPosition::A1, ProbOffset, ProbElements);
    const LocalTensor<bfloat16_t> keyL1(TPosition::B1, KeyOffset, KeyElements);
    const LocalTensor<bfloat16_t> a2(TPosition::A2, 0, QueryElements);
    const LocalTensor<bfloat16_t> b2(TPosition::B2, 0, Panel * HeadDim);
    const LocalTensor<float> acc(TPosition::CO1, 0, AccElements);
    LoadData3DParamsV2<bfloat16_t> loadV;
    loadV.l1H = 1;
    loadV.fMatrixCtrl = true;
    loadV.channelSize = HeadDim;
    loadV.kExtension = HeadDim;
    const uint8_t padding[4] = {};

    const int group = block / BlocksPerGroup;
    const int localBlock = block % BlocksPerGroup;
    const int count = GroupTaskCount[localBlock];
    const int kvOffset = group * HeadDim;
    const int taskBase = group * TasksPerGroup;

    int segmentPanels = 1;
    for (int j = 0; j < count; ++j) {
        const int panels = TaskPanels(GroupTaskIds[localBlock][j] % Tiles, causal);
        if (panels > segmentPanels) segmentPanels = panels;
    }

    // Load the shared key panels once for every task of this block.
    for (int panel = 0; panel < segmentPanels; ++panel) {
        const int rows = PanelRows[panel];
        DataCopy(keyL1[PanelKeyOffset[panel]],
                 k[PanelRowStart[panel] * CacheStride + kvOffset],
                 Nd2NzParams{1, static_cast<uint16_t>(rows), HeadDim, 0,
                             CacheStride, static_cast<uint16_t>(rows), 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(panel);
    }

    // Phase A: query/key products for every tile in the block.
    uint32_t keyReady = 0;
    for (int j = 0; j < count; ++j) {
        const int t = taskBase + GroupTaskIds[localBlock][j];
        const int slot = j & (Slots - 1);
        const int head = t / Tiles;
        const int tile = t % Tiles;
        const int rowBase = tile * CubeRows;
        const int panels = TaskPanels(tile, causal);
        const int panelEnd = TilePanelEnd(panels);
        if (j > 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(6);
        }
        DataCopy(queryL1, q[rowBase * QueryStride + head * HeadDim],
                 Nd2NzParams{1, CubeRows, HeadDim, 0, QueryStride, CubeRows, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(5);
        WaitFlag<HardEvent::MTE2_MTE1>(5);
        if (j > 0) {
            WaitFlag<HardEvent::M_MTE1>(Reuse);
        }
        LoadA(a2, queryL1, HeadDim);
        SetFlag<HardEvent::MTE1_MTE2>(6);
        for (int panel = 0; panel < panels; ++panel) {
            const int rows = PanelRows[panel];
            if (panel > 0) {
                WaitFlag<HardEvent::M_MTE1>(Reuse);
            }
            if ((keyReady & (1u << panel)) == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(panel);
                keyReady |= 1u << panel;
            }
            LoadData(b2, keyL1[PanelKeyOffset[panel]],
                     LoadData2DParams{0, static_cast<uint8_t>(rows * HeadDim / 256),
                                      1, 0, 0, false, 0});
            SetFlag<HardEvent::MTE1_M>(LoadReady);
            WaitFlag<HardEvent::MTE1_M>(LoadReady);
            if (panel == 0 && j > 0) {
                WaitFlag<HardEvent::FIX_M>(Reuse);
            }
            Mmad(acc[PanelProbOffset[panel]],
                 a2, b2, MmadParams{CubeRows, static_cast<uint16_t>(rows), HeadDim,
                                    0, false, true});
            SetFlag<HardEvent::M_MTE1>(Reuse);
        }
        SetFlag<HardEvent::M_FIX>(LoadReady);
        WaitFlag<HardEvent::M_FIX>(LoadReady);
        if (j >= Slots) {
            CrossCoreWaitFlag(ProbabilitiesReady + slot);
        }
        const int scoreOffset = (block * Slots + slot) * CubeRows * Keys;
        Fixpipe(scores[scoreOffset], acc,
                FixpipeParamsV220{static_cast<uint16_t>(panelEnd), CubeRows, CubeRows, Keys,
                                  false, QuantMode_t::NoQuant, 0, 1, 0, 0, 0});
        SetFlag<HardEvent::FIX_M>(Reuse);
        NotifyEvent<PIPE_FIX>(ScoresReady + slot);
    }
    WaitFlag<HardEvent::MTE1_MTE2>(6);

    // Wait for every key read before reusing the L1 panel region for values.
    SetFlag<HardEvent::MTE1_MTE2>(KeyFree);
    WaitFlag<HardEvent::MTE1_MTE2>(KeyFree);
    for (int panel = 0; panel < segmentPanels; ++panel) {
        const int rows = PanelRows[panel];
        DataCopy(keyL1[PanelKeyOffset[panel]],
                 v[PanelRowStart[panel] * CacheStride + kvOffset],
                 Nd2NzParams{1, static_cast<uint16_t>(rows), HeadDim, 0,
                             CacheStride, static_cast<uint16_t>(rows), 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(panel);
    }
    // Overlap the value panel transfers with the remaining vector softmax work.
    // Phase A consumed one flag for every task past the first Slots tasks; each
    // of the first min(count, Slots) slots has exactly one notification left.
    for (int s = 0; s < count && s < Slots; ++s) {
        CrossCoreWaitFlag(ProbabilitiesReady + s);
    }

    // Phase B: probability/value products for every tile in the block.
    uint32_t valueReady = 0;
    for (int j = 0; j < count; ++j) {
        const int t = taskBase + GroupTaskIds[localBlock][j];
        const int head = t / Tiles;
        const int tile = t % Tiles;
        const int rowBase = tile * CubeRows;
        const int panels = TaskPanels(tile, causal);
        const int panelEnd = TilePanelEnd(panels);
        if (j > 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(6);
        }
        const int probOffset = (block * MaxTasks + j) * CubeRows * Keys;
        DataCopy(probL1, prob[probOffset],
                 Nd2NzParams{1, CubeRows, static_cast<uint16_t>(panelEnd), 0,
                             Keys, CubeRows, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(5);
        WaitFlag<HardEvent::MTE2_MTE1>(5);
        for (int panel = 0; panel < panels; ++panel) {
            const int rows = PanelRows[panel];
            WaitFlag<HardEvent::M_MTE1>(Reuse);
            LoadA(a2, probL1[PanelProbOffset[panel]], static_cast<uint16_t>(rows));
            if ((valueReady & (1u << panel)) == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(panel);
                valueReady |= 1u << panel;
            }
            SetFmatrix(1, static_cast<uint16_t>(rows), padding, FmatrixMode::FMATRIX_RIGHT);
            loadV.l1W = static_cast<uint16_t>(rows);
            loadV.mExtension = static_cast<uint16_t>(rows);
            LoadData(b2, keyL1[PanelKeyOffset[panel]], loadV);
            SetFlag<HardEvent::MTE1_M>(LoadReady);
            WaitFlag<HardEvent::MTE1_M>(LoadReady);
            if (panel == 0) {
                WaitFlag<HardEvent::FIX_M>(Reuse);
            }
            Mmad(acc, a2, b2, MmadParams{CubeRows, HeadDim,
                                         static_cast<uint16_t>(rows),
                                         0, false, panel == 0});
            SetFlag<HardEvent::M_MTE1>(Reuse);
        }
        SetFlag<HardEvent::MTE1_MTE2>(6);
        SetFlag<HardEvent::M_FIX>(LoadReady);
        WaitFlag<HardEvent::M_FIX>(LoadReady);
        Fixpipe(output[rowBase * QueryStride + head * HeadDim], acc,
                FixpipeParamsV220{HeadDim, CubeRows, CubeRows, QueryStride,
                                  false, QuantMode_t::F322BF16, 0, 1, 0, 0, 0});
        SetFlag<HardEvent::FIX_M>(Reuse);
    }
    WaitFlag<HardEvent::M_MTE1>(Reuse);
    WaitFlag<HardEvent::FIX_M>(Reuse);
    WaitFlag<HardEvent::MTE1_MTE2>(6);
    SetFlag<HardEvent::MTE1_MTE2>(KeyFree);
    WaitFlag<HardEvent::MTE1_MTE2>(KeyFree);
}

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
    static_assert(RowSplit == 24 && RowSplit % ReduceBlock == 0);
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
            // (row and tile offsets are multiples of 24 and 48 rows of 528
            // bytes) and is a whole number of 32-byte blocks, so one aligned
            // DataCopy replaces the byte-granular DataCopyPad path. The bias is
            // then added to the compact [RowSplit, panelEnd] score window with
            // strided adds (the 528-float bias pitch is 66 blocks).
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
                case 3:
                    CausalSoftMax<384>(x, bias, p, work);
                    break;
                case 4:
                    CausalSoftMax<512>(x, bias, p, work);
                    break;
                default:
                    CausalSoftMax<528>(x, bias, p, work);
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

extern "C" __global__ __aicore__ void apxinf_prefill_attention_bf16_910b(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask,
    GM_ADDR scores, GM_ADDR probabilities, GM_ADDR out, int causal) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int block = GetBlockIdx() / GetTaskRation();
    if ASCEND_IS_AIC {
        Cube(q, k, v, scores, probabilities, out, block, causal);
    }
    if ASCEND_IS_AIV {
        Vector(mask, scores, probabilities, block, GetSubBlockIdx(), causal);
    }
}
