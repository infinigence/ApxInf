#include "kernel_operator.h"
#include "adv_api/activation/softmax.h"

using namespace AscendC;

namespace {
constexpr int Queries = 16;
constexpr int Heads = 8;
constexpr int KvHeads = 2;
constexpr int HeadsPerCube = 2;
constexpr int CubeRows = Queries * HeadsPerCube;
constexpr int Fractal = 16;
constexpr int HeadDim = 256;
constexpr int Keys = 464;
constexpr int ScorePitch = Keys;
constexpr int Panel = 128;
constexpr int Panels = (Keys + Panel - 1) / Panel;
constexpr int QueryStride = Heads * HeadDim;
constexpr int CacheStride = KvHeads * HeadDim;
constexpr int ScoreElements = Queries * ScorePitch;
constexpr int PackedRows = 384;
constexpr int PackedColBlocks = HeadDim / 16;
constexpr int PackedHeadElements = PackedColBlocks * PackedRows * 16;
static_assert((Heads / KvHeads) % HeadsPerCube == 0);
static_assert(PackedColBlocks == 16);
constexpr float MaskValue = -1.0e20f;
constexpr int ScoresReady = 4;
constexpr int ProbabilitiesReady = 6;
constexpr int LoadReady = 6;
constexpr int Reuse = 7;

__aicore__ inline uint16_t PanelRows(int panel) {
    return panel + 1 == Panels ? Keys - panel * Panel : Panel;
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

// Two query heads share each loaded K/V panel. Each Vector subcore
// normalizes the complete score rows of one head.
__aicore__ inline void Cube(GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
                            GM_ADDR nzKAddr, GM_ADDR nzVAddr,
                            GM_ADDR scoreAddr, GM_ADDR probAddr, GM_ADDR outAddr, int head) {
    constexpr int QueryElements = CubeRows * HeadDim;
    constexpr int ScoreAccElements = CubeRows * Keys;
    constexpr int AccElements = ScoreAccElements > QueryElements ? ScoreAccElements : QueryElements;
    constexpr int ProbElements = CubeRows * Keys;
    constexpr int CacheElements = Keys * HeadDim;
    constexpr int ProbOffset = QueryElements * sizeof(bfloat16_t);
    constexpr int CacheOffset = ProbOffset + ProbElements * sizeof(bfloat16_t);
    static_assert(CacheOffset + CacheElements * sizeof(bfloat16_t) <= 512 * 1024);
    static_assert(QueryElements * sizeof(bfloat16_t) <= 64 * 1024 && Panel <= HeadDim);
    static_assert(Panel * HeadDim * sizeof(bfloat16_t) <= 64 * 1024);
    static_assert(AccElements * sizeof(float) <= 128 * 1024);
    static_assert(Queries % Fractal == 0 && Panel % Fractal == 0 && Keys % Fractal == 0);

    const int kvOffset = head / (Heads / KvHeads) * HeadDim;
    const bool packedKv = nzKAddr != nullptr && nzVAddr != nullptr;
    const int packedHeadBase = head / (Heads / KvHeads) * PackedHeadElements;
    GlobalTensor<bfloat16_t> q, k, v, prob, out, packedK, packedV;
    GlobalTensor<float> scores;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qAddr) + head * HeadDim);
    k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kAddr) + kvOffset);
    v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vAddr) + kvOffset);
    if (packedKv) {
        packedK.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(nzKAddr) + packedHeadBase);
        packedV.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(nzVAddr) + packedHeadBase);
    }
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outAddr) + head * HeadDim);
    prob.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probAddr) + head * ScoreElements);
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoreAddr) + head * ScoreElements);

    InitSocState();
    const LocalTensor<bfloat16_t> queryL1(TPosition::A1, 0, QueryElements);
    const LocalTensor<bfloat16_t> probL1(TPosition::A1, ProbOffset, ProbElements);
    const LocalTensor<bfloat16_t> cacheL1(TPosition::B1, CacheOffset, CacheElements);
    const LocalTensor<bfloat16_t> a2(TPosition::A2, 0, QueryElements);
    const LocalTensor<bfloat16_t> b2(TPosition::B2, 0, Panel * HeadDim);
    const LocalTensor<float> acc(TPosition::CO1, 0, AccElements);
    for (int lane = 0; lane < HeadsPerCube; ++lane) {
        DataCopy(queryL1[lane * Queries * Fractal], q[lane * HeadDim],
                 Nd2NzParams{1, Queries, HeadDim, 0, QueryStride, CubeRows, 1, 0});
    }
    SetFlag<HardEvent::MTE2_MTE1>(LoadReady);
    for (int panel = 0; panel < Panels; ++panel) {
        const uint16_t rows = PanelRows(panel);
        const int offset = panel * Panel;
        if (packedKv && panel < 3) {
            // Panels 0..3 hold prompt rows 0..511 in pre-packed NZ layout.
            DataCopy(cacheL1[offset * HeadDim],
                     packedK[offset * 16],
                     DataCopyParams{static_cast<uint16_t>(PackedColBlocks),
                                    static_cast<uint16_t>(Panel),
                                    static_cast<uint16_t>(PackedRows - Panel), 0});
        } else {
            DataCopy(cacheL1[offset * HeadDim], k[offset * CacheStride],
                     Nd2NzParams{1, rows, HeadDim, 0, CacheStride, rows, 1, 0});
        }
        SetFlag<HardEvent::MTE2_MTE1>(panel);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(LoadReady);
    LoadA(a2, queryL1, HeadDim);
    for (int panel = 0; panel < Panels; ++panel) {
        const uint16_t rows = PanelRows(panel);
        WaitFlag<HardEvent::MTE2_MTE1>(panel);
        if (panel != 0) {
            WaitFlag<HardEvent::M_MTE1>(Reuse);
        }
        // NZ key panels already have the L0B layout for a transposed key.
        const int offset = panel * Panel;
        auto cachePanel = cacheL1[offset * HeadDim];
        LoadData(b2, cachePanel,
                 LoadData2DParams{0, static_cast<uint8_t>(rows * HeadDim / 256),
                                  1, 0, 0, false, 0});
        // After the key reaches L0B, MTE2 can refill this L1 panel with
        // values while Cube computes the remaining scores.
        SetFlag<HardEvent::MTE1_MTE2>(panel);
        SetFlag<HardEvent::MTE1_M>(LoadReady);
        WaitFlag<HardEvent::MTE1_M>(LoadReady);
        // Each panel appends whole NZ column blocks with the same M stride.
        Mmad(acc[offset * CubeRows], a2, b2,
             MmadParams{CubeRows, rows, HeadDim, 0, false, true});
        SetFlag<HardEvent::M_MTE1>(Reuse);
        WaitFlag<HardEvent::MTE1_MTE2>(panel);
        if (packedKv && panel < 3) {
            DataCopy(cachePanel,
                     packedV[offset * 16],
                     DataCopyParams{static_cast<uint16_t>(PackedColBlocks),
                                    static_cast<uint16_t>(Panel),
                                    static_cast<uint16_t>(PackedRows - Panel), 0});
        } else {
            DataCopy(cachePanel, v[offset * CacheStride],
                     Nd2NzParams{1, rows, HeadDim, 0, CacheStride, rows, 1, 0});
        }
    }
    SetFlag<HardEvent::M_FIX>(LoadReady);
    WaitFlag<HardEvent::M_FIX>(LoadReady);
    Fixpipe(scores, acc, FixpipeParamsV220{Keys, CubeRows, CubeRows, ScorePitch,
            false, QuantMode_t::NoQuant, 0, 1, 0, 0, 0});
    SetFlag<HardEvent::FIX_M>(Reuse);
    NotifyEvent<PIPE_FIX>(ScoresReady);

    CrossCoreWaitFlag(ProbabilitiesReady);
    DataCopy(probL1, prob, Nd2NzParams{1, CubeRows, Keys, 0, ScorePitch, CubeRows, 1, 0});
    // MTE2 queues every value refill before this probability copy.
    SetFlag<HardEvent::MTE2_MTE1>(LoadReady);
    WaitFlag<HardEvent::MTE2_MTE1>(LoadReady);
    WaitFlag<HardEvent::FIX_M>(Reuse);

    const uint8_t padding[4] = {};
    LoadData3DParamsV2<bfloat16_t> loadV;
    loadV.l1H = 1;
    loadV.fMatrixCtrl = true;
    loadV.channelSize = HeadDim;
    loadV.kExtension = HeadDim;
    for (int panel = 0; panel < Panels; ++panel) {
        const uint16_t rows = PanelRows(panel);
        WaitFlag<HardEvent::M_MTE1>(Reuse);
        LoadA(a2, probL1[panel * Panel * CubeRows], rows);
        SetFmatrix(1, rows, padding, FmatrixMode::FMATRIX_RIGHT);
        loadV.l1W = rows;
        loadV.mExtension = rows;
        LoadData(b2, cacheL1[panel * Panel * HeadDim], loadV);
        SetFlag<HardEvent::MTE1_M>(LoadReady);
        WaitFlag<HardEvent::MTE1_M>(LoadReady);
        Mmad(acc, a2, b2, MmadParams{CubeRows, HeadDim, rows, 0, false, panel == 0});
        SetFlag<HardEvent::M_MTE1>(Reuse);
    }
    WaitFlag<HardEvent::M_MTE1>(Reuse);
    SetFlag<HardEvent::M_FIX>(LoadReady);
    WaitFlag<HardEvent::M_FIX>(LoadReady);
    for (int lane = 0; lane < HeadsPerCube; ++lane) {
        // Read each head's rows from the shared NZ accumulator using its full M stride.
        Fixpipe(out[lane * HeadDim], acc[lane * Queries * Fractal],
                FixpipeParamsV220{HeadDim, Queries, CubeRows, QueryStride,
                                  false, QuantMode_t::F322BF16, 0, 1, 0, 0, 0});
    }
}

__aicore__ inline void Vector(GM_ADDR maskAddr, GM_ADDR scoreAddr, GM_ADDR probAddr,
                              int firstHead, int lane) {
    constexpr int Elements = Queries * ScorePitch;
    constexpr int MaskElements = Queries * Keys;
    constexpr int ReduceBlock = 8;
    constexpr int WorkBytes = Queries * (64 + 2 * ReduceBlock) * sizeof(float);
    constexpr int HalfOffset = MaskElements * sizeof(int8_t);
    constexpr int ScoreOffset = MaskElements * sizeof(float);
    constexpr int ProbOffset = ScoreOffset + Elements * sizeof(float);
    constexpr int WorkOffset = ProbOffset + Elements * sizeof(bfloat16_t);
    constexpr int LaneBytes = WorkOffset + WorkBytes;
    static_assert(HeadsPerCube * LaneBytes <= 192 * 1024);
    static_assert(HalfOffset + MaskElements * sizeof(half) <= Elements * sizeof(float));
    const int offset = (firstHead + lane) * ScoreElements;

    GlobalTensor<int8_t> mask;
    GlobalTensor<float> scores;
    GlobalTensor<bfloat16_t> prob;
    mask.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(maskAddr));
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoreAddr) + offset);
    prob.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probAddr) + offset);

    InitSocState();
    const int base = lane * LaneBytes;
    // The int8 and FP16 mask staging is dead before the score DMA.
    const LocalTensor<int8_t> excluded(TPosition::VECCALC, base + ScoreOffset, MaskElements);
    const LocalTensor<half> halves(TPosition::VECCALC, base + ScoreOffset + HalfOffset, MaskElements);
    const LocalTensor<float> bias(TPosition::VECCALC, base, MaskElements);
    const LocalTensor<float> x(TPosition::VECCALC, base + ScoreOffset, Elements);
    const LocalTensor<bfloat16_t> p(TPosition::VECCALC, base + ProbOffset, Elements);
    const LocalTensor<uint8_t> work(TPosition::VECCALC, base + WorkOffset, WorkBytes);
    DataCopy(excluded, mask, MaskElements);
    SetFlag<HardEvent::MTE2_V>(LoadReady);
    WaitFlag<HardEvent::MTE2_V>(LoadReady);
    Cast(halves, excluded, RoundMode::CAST_NONE, MaskElements);
    PipeBarrier<PIPE_V>();
    Cast(bias, halves, RoundMode::CAST_NONE, MaskElements);
    PipeBarrier<PIPE_V>();
    Muls(bias, bias, MaskValue, MaskElements);
    SetFlag<HardEvent::V_MTE2>(LoadReady);

    CrossCoreWaitFlag(ScoresReady);
    WaitFlag<HardEvent::V_MTE2>(LoadReady);
    DataCopy(x, scores, Elements);
    SetFlag<HardEvent::MTE2_V>(LoadReady);
    WaitFlag<HardEvent::MTE2_V>(LoadReady);
    PipeBarrier<PIPE_V>();
    Muls(x, x, 0.0625f, Elements);
    PipeBarrier<PIPE_V>();
    Add(x, x, bias, Elements);
    PipeBarrier<PIPE_V>();
    const SoftMaxShapeInfo shape{Queries, ScorePitch, Queries, ScorePitch};
    SoftMaxTiling tiling{};
    tiling.srcM = tiling.outMaxM = tiling.splitM = tiling.reduceM = Queries;
    tiling.srcK = tiling.splitK = ScorePitch;
    tiling.srcSize = tiling.splitSize = Elements;
    tiling.outMaxK = tiling.reduceK = ReduceBlock;
    tiling.outMaxSize = tiling.reduceSize = Queries * ReduceBlock;
    tiling.rangeM = 1;
    SoftMax<float>(x, x, work, tiling, shape);
    PipeBarrier<PIPE_V>();

    Cast(p, x, RoundMode::CAST_RINT, Elements);
    SetFlag<HardEvent::V_MTE3>(LoadReady);
    WaitFlag<HardEvent::V_MTE3>(LoadReady);
    DataCopy(prob, p, Elements);
    NotifyEvent<PIPE_MTE3>(ProbabilitiesReady);
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_short_gqa_448_bf16_910b(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask,
    GM_ADDR scores, GM_ADDR probabilities, GM_ADDR out,
    GM_ADDR nzK, GM_ADDR nzV) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int head = GetBlockIdx() / GetTaskRation() * HeadsPerCube;
    if ASCEND_IS_AIC {
        Cube(q, k, v, nzK, nzV, scores, probabilities, out, head);
    }
    if ASCEND_IS_AIV {
        Vector(mask, scores, probabilities, head, GetSubBlockIdx());
    }
}
