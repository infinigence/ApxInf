#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Tokens = 320;
constexpr uint32_t Heads = 16;
constexpr uint32_t Dim = 128;
constexpr uint32_t Chunk = 64;
constexpr uint32_t NumChunks = Tokens / Chunk;
constexpr uint32_t HeadStride = Heads * Dim;
constexpr uint32_t GateStride = Heads;
constexpr uint32_t ChunkElems = Chunk * Chunk;
constexpr uint32_t TileElems = Chunk * Dim;
constexpr uint32_t HalfRows = Chunk / 2;
constexpr uint32_t HalfElems = HalfRows * Dim;
constexpr uint32_t StateHalfRows = Dim / 2;
constexpr uint32_t StateHalfElems = StateHalfRows * Dim;
constexpr uint32_t BetaElems = Chunk * Heads;
constexpr uint32_t VectorLanes = 64;
constexpr uint32_t FloatLanesPerBlock = 8;
constexpr uint8_t ChunkRowBlocks = Chunk / FloatLanesPerBlock;
constexpr uint8_t DimRowBlocks = Dim / FloatLanesPerBlock;
constexpr uint8_t HalfRowBlocks = VectorLanes / FloatLanesPerBlock;
constexpr uint16_t CopyBlocks128 = Dim * sizeof(bfloat16_t) / 32;
constexpr uint16_t GapBlocks128 = (HeadStride - Dim) * sizeof(bfloat16_t) / 32;
constexpr uint32_t PivotTile = 8;
constexpr float Scale = 0.08838834764831845f; // 1.0f / sqrt(128.0f)

static_assert(Tokens == 320 && NumChunks == 5);
static_assert(Chunk % PivotTile == 0 && PivotTile == 8);
static_assert(HalfRows == 32 && StateHalfRows == 64);

// Intra-core CrossCore flag ids (0..5; avoids reserved SyncAll range 11..14).
constexpr int FlagGramReady = 0;   // AIC PIPE_FIX -> both AIVs (chunks 0..5)
constexpr int FlagPrepReady = 1;   // both AIVs PIPE_MTE3 -> AIC (chunks 0..5)
constexpr int FlagOutReady = 4;    // AIC PIPE_FIX -> both AIVs (chunks 0..5)
constexpr int FlagStateReady = 5;  // both AIVs PIPE_MTE3 -> AIC (chunks 0..4)

// Per-head GM scratch layout (byte offsets inside each head slice, 256B aligned).
constexpr uint32_t OffMkk = 0;                                         // [64, 64] f32
constexpr uint32_t OffMqk = OffMkk + ChunkElems * sizeof(float);       // [64, 64] f32
constexpr uint32_t OffT = OffMqk + ChunkElems * sizeof(float);         // [64, 64] bf16
constexpr uint32_t OffScores = OffT + ChunkElems * sizeof(bfloat16_t); // [64, 64] bf16
constexpr uint32_t OffX = OffScores + ChunkElems * sizeof(bfloat16_t); // [64, 128] bf16
constexpr uint32_t OffY = OffX + TileElems * sizeof(bfloat16_t);       // [64, 128] bf16
constexpr uint32_t OffQin = OffY + TileElems * sizeof(bfloat16_t);     // [64, 128] bf16
constexpr uint32_t OffKout = OffQin + TileElems * sizeof(bfloat16_t);  // [64, 128] bf16
constexpr uint32_t OffW = OffKout + TileElems * sizeof(bfloat16_t);    // [64, 128] bf16
constexpr uint32_t OffU = OffW + TileElems * sizeof(bfloat16_t);       // [64, 128] f32
constexpr uint32_t OffP = OffU + TileElems * sizeof(float);            // [64, 128] f32
constexpr uint32_t OffOprior = OffP + TileElems * sizeof(float);       // [64, 128] f32
constexpr uint32_t OffR = OffOprior + TileElems * sizeof(float);       // [64, 128] bf16
constexpr uint32_t OffOintra = OffR + TileElems * sizeof(bfloat16_t);  // [64, 128] bf16
constexpr uint32_t OffDS = OffOintra + TileElems * sizeof(float);      // [128, 128] f32
constexpr uint32_t OffS = OffDS + Dim * Dim * sizeof(float);           // [128, 128] bf16
constexpr uint32_t HeadScratchBytes = OffS + Dim * Dim * sizeof(bfloat16_t);
static_assert(HeadScratchBytes == 376832);
static_assert(HeadScratchBytes % 256 == 0);

template <class T>
__aicore__ inline GlobalTensor<T> HeadBuf(GM_ADDR scratch, uint32_t head, uint32_t byteOffset) {
    GlobalTensor<T> gt;
    gt.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(reinterpret_cast<__gm__ uint8_t*>(scratch) +
                                    head * HeadScratchBytes + byteOffset));
    return gt;
}

__aicore__ inline void LoadA_NoTrans(const LocalTensor<bfloat16_t>& dst,
                                     const LocalTensor<bfloat16_t>& src,
                                     uint16_t m, uint16_t k) {
    LoadData3DParamsV2<bfloat16_t> params;
    params.l1H = 1;
    params.l1W = m;
    params.channelSize = k;
    params.kExtension = k;
    params.mExtension = m;
    LoadData(dst, src, params);
}

__aicore__ inline void LoadA_Trans(const LocalTensor<bfloat16_t>& dst,
                                   const LocalTensor<bfloat16_t>& src,
                                   uint16_t mOut, uint16_t kOut) {
    // src holds [kOut, mOut] row-major in L1 zN; its fractal order already
    // matches [mOut, kOut] in L0A zZ, so each 16x16 fractal transposes in place.
    LoadData(dst, src,
             LoadData2DParams{0, static_cast<uint8_t>(mOut * kOut / 256),
                              1, 0, 0, true, 0});
}

__aicore__ inline void LoadB_Trans(const LocalTensor<bfloat16_t>& dst,
                                   const LocalTensor<bfloat16_t>& src,
                                   uint16_t kOut, uint16_t nOut) {
    LoadData(dst, src,
             LoadData2DParams{0, static_cast<uint8_t>(kOut * nOut / 256),
                              1, 0, 0, false, 0});
}

__aicore__ inline void LoadB_NoTrans(const LocalTensor<bfloat16_t>& dst,
                                     const LocalTensor<bfloat16_t>& src,
                                     uint16_t k, uint16_t n) {
    const uint8_t padding[4] = {};
    SetFmatrix(1, k, padding, FmatrixMode::FMATRIX_RIGHT);
    LoadData3DParamsV2<bfloat16_t> params;
    params.l1H = 1;
    params.l1W = k;
    params.fMatrixCtrl = true;
    params.channelSize = n;
    params.kExtension = n;
    params.mExtension = k;
    LoadData(dst, src, params);
}

class DeltaCube {
public:
    __aicore__ inline void Run(GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR scratch, uint32_t head) {
        // Dedicated non-overlapping L1 regions (bytes within the unified 512 KiB L1).
        constexpr uint32_t L1Q = 0;             // [64, 128] bf16, 16 KiB
        constexpr uint32_t L1KA = 16384;        // [64, 128] bf16, 16 KiB
        constexpr uint32_t L1T = 32768;         // [64, 64] bf16, 8 KiB
        constexpr uint32_t L1Qin = 40960;       // [64, 128] bf16, 16 KiB
        constexpr uint32_t L1W = 57344;         // [64, 128] bf16, 16 KiB
        constexpr uint32_t L1Scores = 73728;    // [64, 64] bf16, 8 KiB
        constexpr uint32_t L1KB = 192512;       // [64, 128] bf16, 16 KiB
        constexpr uint32_t L1Y = 94208;         // [64, 128] bf16, 16 KiB
        constexpr uint32_t L1X = 110592;        // [64, 128] bf16, 16 KiB
        constexpr uint32_t L1Sstate = 126976;   // [128, 128] bf16, 32 KiB
        constexpr uint32_t L1R = 159744;        // [64, 128] bf16, 16 KiB
        constexpr uint32_t L1Kout = 176128;     // [64, 128] bf16, 16 KiB
        static_assert(L1KB + TileElems * sizeof(bfloat16_t) <= 512 * 1024);
        static_assert(TileElems * sizeof(bfloat16_t) <= 64 * 1024);
        static_assert(Dim * Dim * sizeof(bfloat16_t) <= 64 * 1024);
        static_assert(Dim * Dim * sizeof(float) <= 128 * 1024);

        InitSocState();
        qL1 = LocalTensor<bfloat16_t>(TPosition::A1, L1Q, TileElems);
        kAL1 = LocalTensor<bfloat16_t>(TPosition::A1, L1KA, TileElems);
        tL1 = LocalTensor<bfloat16_t>(TPosition::A1, L1T, ChunkElems);
        qinL1 = LocalTensor<bfloat16_t>(TPosition::A1, L1Qin, TileElems);
        wL1 = LocalTensor<bfloat16_t>(TPosition::A1, L1W, TileElems);
        scoresL1 = LocalTensor<bfloat16_t>(TPosition::A1, L1Scores, ChunkElems);
        kbL1 = LocalTensor<bfloat16_t>(TPosition::B1, L1KB, TileElems);
        yL1 = LocalTensor<bfloat16_t>(TPosition::B1, L1Y, TileElems);
        xL1 = LocalTensor<bfloat16_t>(TPosition::B1, L1X, TileElems);
        sL1 = LocalTensor<bfloat16_t>(TPosition::B1, L1Sstate, Dim * Dim);
        rL1 = LocalTensor<bfloat16_t>(TPosition::B1, L1R, TileElems);
        koutL1 = LocalTensor<bfloat16_t>(TPosition::B1, L1Kout, TileElems);
        a2 = LocalTensor<bfloat16_t>(TPosition::A2, 0, TileElems);
        b2 = LocalTensor<bfloat16_t>(TPosition::B2, 0, Dim * Dim);
        acc = LocalTensor<float>(TPosition::CO1, 0, Dim * Dim);
        acc0 = acc;
        acc1 = acc[Dim * Chunk];

        GlobalTensor<bfloat16_t> qGm, kGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kAddr));

        auto mkkGm = HeadBuf<float>(scratch, head, OffMkk);
        auto mqkGm = HeadBuf<float>(scratch, head, OffMqk);
        auto tGm = HeadBuf<bfloat16_t>(scratch, head, OffT);
        auto scoresGm = HeadBuf<bfloat16_t>(scratch, head, OffScores);
        auto xGm = HeadBuf<bfloat16_t>(scratch, head, OffX);
        auto yGm = HeadBuf<bfloat16_t>(scratch, head, OffY);
        auto qinGm = HeadBuf<bfloat16_t>(scratch, head, OffQin);
        auto koutGm = HeadBuf<bfloat16_t>(scratch, head, OffKout);
        auto wGm = HeadBuf<bfloat16_t>(scratch, head, OffW);
        auto oGm = HeadBuf<bfloat16_t>(scratch, head, OffOintra);
        auto rGm = HeadBuf<bfloat16_t>(scratch, head, OffR);
        auto dsGm = HeadBuf<float>(scratch, head, OffDS);
        auto sGm = HeadBuf<bfloat16_t>(scratch, head, OffS);

        const uint32_t headCol = head * Dim;
        for (uint32_t c = 0; c < NumChunks; ++c) {
            const uint32_t rowOff = c * Chunk * HeadStride + headCol;

            // Step 1: Gram matrices M_kk = K_c @ K_c^T and M_qk = Q_c @ K_c^T.
            DataCopy(qL1, qGm[rowOff], Nd2NzParams{1, Chunk, Dim, 0, HeadStride, Chunk, 1, 0});
            DataCopy(kAL1, kGm[rowOff], Nd2NzParams{1, Chunk, Dim, 0, HeadStride, Chunk, 1, 0});
            DataCopy(kbL1, kGm[rowOff], Nd2NzParams{1, Chunk, Dim, 0, HeadStride, Chunk, 1, 0});
            Mte2ToMte1();
            LoadA_NoTrans(a2, kAL1, Chunk, Dim);
            LoadB_Trans(b2, kbL1, Dim, Chunk);
            Mte1ToM();
            Mmad(acc0, a2, b2, MmadParams{Chunk, Chunk, Dim, 0, false, true});
            MToFix();
            Fixpipe(mkkGm, acc0,
                    FixpipeParamsV220{Chunk, Chunk, Chunk, Chunk, false,
                                      QuantMode_t::NoQuant, 0, 1, 0, 0, 0});
            FixToM();
            MToMte1();
            LoadA_NoTrans(a2, qL1, Chunk, Dim);
            Mte1ToM();
            Mmad(acc0, a2, b2, MmadParams{Chunk, Chunk, Dim, 0, false, true});
            MToFix();
            Fixpipe(mqkGm, acc0,
                    FixpipeParamsV220{Chunk, Chunk, Chunk, Chunk, false,
                                      QuantMode_t::NoQuant, 0, 1, 0, 0, 0});
            FixToM();
            MToMte1();
            Mte1ToMte2();
            NotifyEvent<PIPE_FIX>(FlagGramReady);

            // Step 2: WY transform and intra-chunk state projections.
            CrossCoreWaitFlag(FlagPrepReady);
            DataCopy(tL1, tGm, Nd2NzParams{1, Chunk, Chunk, 0, Chunk, Chunk, 1, 0});
            DataCopy(yL1, yGm, Nd2NzParams{1, Chunk, Dim, 0, Dim, Chunk, 1, 0});
                DataCopy(xL1, xGm, Nd2NzParams{1, Chunk, Dim, 0, Dim, Chunk, 1, 0});
                DataCopy(qinL1, qinGm, Nd2NzParams{1, Chunk, Dim, 0, Dim, Chunk, 1, 0});
                Mte2ToMte1();
                // X is pre-negated by the vector half, so W' = T @ Xneg = -W.
                LoadA_NoTrans(a2, tL1, Chunk, Chunk);
                LoadB_NoTrans(b2, xL1, Chunk, Dim);
                Mte1ToM();
                Mmad(acc0, a2, b2, MmadParams{Chunk, Dim, Chunk, 0, false, true});
                MToFix();
                Fixpipe(wGm, acc0,
                        FixpipeParamsV220{Dim, Chunk, Chunk, Dim, false,
                                          QuantMode_t::F322BF16, 0, 1, 0, 0, 0});
                FixToM();
                MToMte1();
                Mte1ToMte2();
                // Same-core Fixpipe(GM) -> DataCopy(GM->L1) hazard fence for W'_c.
                // The other cross-pipe hazards are already fenced explicitly above.
                SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);

                CrossCoreWaitFlag(FlagStateReady);
                DataCopy(wL1, wGm, Nd2NzParams{1, Chunk, Dim, 0, Dim, Chunk, 1, 0});
                DataCopy(sL1, sGm, Nd2NzParams{1, Dim, Dim, 0, Dim, Dim, 1, 0});
                Mte2ToMte1();
                // P' = W' @ S = -P into acc0 (FP32), then accumulate U = T @ Y
                // so the accumulator holds R = U - P directly without a GM
                // round trip through the vector half.
                LoadA_NoTrans(a2, wL1, Chunk, Dim);
                LoadB_NoTrans(b2, sL1, Dim, Dim);
                Mte1ToM();
                Mmad(acc0, a2, b2, MmadParams{Chunk, Dim, Dim, 0, false, true});
                MToMte1();
                // Oprior = Qin @ S into acc1; S stays resident in b2.
                LoadA_NoTrans(a2, qinL1, Chunk, Dim);
                Mte1ToM();
                Mmad(acc1, a2, b2, MmadParams{Chunk, Dim, Dim, 0, false, true});
                MToMte1();
                LoadA_NoTrans(a2, tL1, Chunk, Chunk);
                LoadB_NoTrans(b2, yL1, Chunk, Dim);
                Mte1ToM();
                Mmad(acc0, a2, b2, MmadParams{Chunk, Dim, Chunk, 0, false, false});
                MToFix();
                Fixpipe(rGm, acc0,
                        FixpipeParamsV220{Dim, Chunk, Chunk, Dim, false,
                                          QuantMode_t::F322BF16, 0, 1, 0, 0, 0});
                FixToM();
                MToMte1();
                Mte1ToMte2();
            // Same-core Fixpipe(GM) -> DataCopy(GM->L1) hazard fence for R_c.
            SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);

            // Step 3: O = O_prior + O_intra accumulated in L0C and written as
            // BF16, and dS = Kout^T @ R (for c < NumChunks - 1).
            DataCopy(scoresL1, scoresGm, Nd2NzParams{1, Chunk, Chunk, 0, Chunk, Chunk, 1, 0});
            DataCopy(rL1, rGm, Nd2NzParams{1, Chunk, Dim, 0, Dim, Chunk, 1, 0});
            if (c + 1 < NumChunks) {
                DataCopy(koutL1, koutGm, Nd2NzParams{1, Chunk, Dim, 0, Dim, Chunk, 1, 0});
            }
            Mte2ToMte1();
            LoadA_NoTrans(a2, scoresL1, Chunk, Chunk);
            LoadB_NoTrans(b2, rL1, Chunk, Dim);
            Mte1ToM();
            Mmad(acc1, a2, b2, MmadParams{Chunk, Dim, Chunk, 0, false, false});
            MToFix();
            Fixpipe(oGm, acc1,
                    FixpipeParamsV220{Dim, Chunk, Chunk, Dim, false,
                                      QuantMode_t::F322BF16, 0, 1, 0, 0, 0});
            FixToM();
            MToMte1();
            if (c + 1 < NumChunks) {
                // Reuse R already resident in b2 for dS = Kout^T @ R.
                LoadA_Trans(a2, koutL1, Dim, Chunk);
                Mte1ToM();
                Mmad(acc, a2, b2, MmadParams{Dim, Dim, Chunk, 0, false, true});
                MToFix();
                Fixpipe(dsGm, acc,
                        FixpipeParamsV220{Dim, Dim, Dim, Dim, false,
                                          QuantMode_t::NoQuant, 0, 1, 0, 0, 0});
                FixToM();
                MToMte1();
            }
            Mte1ToMte2();
            NotifyEvent<PIPE_FIX>(FlagOutReady);
        }
    }

private:
    __aicore__ inline void Mte2ToMte1() {
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    }
    __aicore__ inline void Mte1ToMte2() {
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    }
    __aicore__ inline void Mte1ToM() {
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    }
    __aicore__ inline void MToMte1() {
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    }
    __aicore__ inline void MToFix() {
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    }
    __aicore__ inline void FixToM() {
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    }

    LocalTensor<bfloat16_t> qL1, kAL1, tL1, qinL1, wL1, scoresL1;
    LocalTensor<bfloat16_t> kbL1, yL1, xL1, sL1, rL1, koutL1;
    LocalTensor<bfloat16_t> a2, b2;
    LocalTensor<float> acc, acc0, acc1;
};

__aicore__ inline void SolveInverse64(
    const LocalTensor<float>& inverse, const LocalTensor<float>& power,
    const LocalTensor<uint32_t>& offsets, const LocalTensor<float>& transposed,
    const LocalTensor<float>& broadcast) {
    Gather(transposed, power, offsets, 0, ChunkElems);
    PipeBarrier<PIPE_V>();
    for (uint32_t first = 0; first < Chunk; first += PivotTile) {
        Brcb(broadcast, transposed[first * Chunk], PivotTile * ChunkRowBlocks,
             {1, FloatLanesPerBlock});
        PipeBarrier<PIPE_V>();
        const uint32_t begin = first == 0 ? 1 : first;
        const uint32_t end = first + PivotTile == Chunk ? Chunk - 1 : first + PivotTile;
        for (uint32_t pivot = begin; pivot < end; ++pivot) {
            const uint32_t next = pivot + 1;
            auto rows = inverse[next * Chunk];
            auto coefficients =
                broadcast[((pivot - first) * Chunk + next) * FloatLanesPerBlock];
            MulAddDst(rows, inverse[pivot * Chunk], coefficients, pivot, Chunk - next,
                      {1, 1, 0, ChunkRowBlocks, 0, 1});
            PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void Mte2ToV() {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
__aicore__ inline void VToMte2() {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}
__aicore__ inline void VToMte3() {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
}
__aicore__ inline void Mte3ToV() {
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}
__aicore__ inline void VToS() {
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}
__aicore__ inline void Mte2ToS() {
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}
__aicore__ inline void SToV() {
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void DeltaVector(
    GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr, GM_ADDR betaAddr, GM_ADDR logDecayAddr,
    GM_ADDR gateAddr, GM_ADDR weightAddr,
    GM_ADDR causalAddr, GM_ADDR negStrictLowerAddr, GM_ADDR identityAddr,
    GM_ADDR transposeOffsetsAddr, GM_ADDR scratch, GM_ADDR stateInAddr, GM_ADDR outAddr,
    uint32_t head, uint32_t lane, float eps) {
    constexpr uint32_t MaskFloats = 4 * ChunkElems; // causal, lower, identity, offsets
    constexpr uint32_t PoolFloats = 5 * ChunkElems; // 80 KiB working pool
    constexpr uint32_t VecFloats = 1024;            // 4 KiB 1D vector helpers
    static_assert((StateHalfElems + Dim + VecFloats + PoolFloats + MaskFloats) * sizeof(float) <=
                  192 * 1024);

    TPipe pipe;
    TBuf<TPosition::VECCALC> stateBuf, weightBuf, vecBuf, maskBuf, poolBuf;
    pipe.InitBuffer(stateBuf, StateHalfElems * sizeof(float));
    pipe.InitBuffer(weightBuf, Dim * sizeof(float));
    pipe.InitBuffer(vecBuf, VecFloats * sizeof(float));
    pipe.InitBuffer(maskBuf, MaskFloats * sizeof(float));
    pipe.InitBuffer(poolBuf, PoolFloats * sizeof(float));

    auto stateUb = stateBuf.Get<float>();
    auto weightF32 = weightBuf.Get<float>();
    auto vecBase = vecBuf.Get<float>();
    auto betaH = vecBase;
    auto cumH = vecBase[Chunk];
    auto expCum = vecBase[2 * Chunk];
    auto expOut = vecBase[3 * Chunk];
    auto betaExpCum = vecBase[4 * Chunk];
    auto scaleExpCum = vecBase[5 * Chunk];
    auto tmp64 = vecBase[6 * Chunk];
    auto brcb64 = vecBase[7 * Chunk]; // 512 floats (Chunk * FloatLanesPerBlock)
    // Byte offsets selecting this head's row-strided beta/log-decay column.
    auto selOffsets = vecBase[960].ReinterpretCast<uint32_t>();
    auto maskBase = maskBuf.Get<float>();
    auto causalM = maskBase;
    auto lowerM = maskBase[ChunkElems];
    auto identityM = maskBase[2 * ChunkElems];
    auto offsetsM = maskBase[3 * ChunkElems].ReinterpretCast<uint32_t>();
    auto pool = poolBuf.Get<float>();

    GlobalTensor<bfloat16_t> qGm, kGm, vGm, betaGm, gateGm, weightGm, outGm;
    GlobalTensor<float> logGm, causalGm, lowerGm, identityGm;
    GlobalTensor<uint32_t> offsetsGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qAddr));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kAddr));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vAddr));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(betaAddr));
    logGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logDecayAddr));
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gateAddr));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weightAddr));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outAddr));
    causalGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(causalAddr));
    lowerGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negStrictLowerAddr));
    identityGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(identityAddr));
    offsetsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(transposeOffsetsAddr));

    auto mkkGm = HeadBuf<float>(scratch, head, OffMkk);
    auto mqkGm = HeadBuf<float>(scratch, head, OffMqk);
    auto tGm = HeadBuf<bfloat16_t>(scratch, head, OffT);
    auto scoresGm = HeadBuf<bfloat16_t>(scratch, head, OffScores);
    auto xGm = HeadBuf<bfloat16_t>(scratch, head, OffX);
    auto yGm = HeadBuf<bfloat16_t>(scratch, head, OffY);
    auto qinGm = HeadBuf<bfloat16_t>(scratch, head, OffQin);
    auto koutGm = HeadBuf<bfloat16_t>(scratch, head, OffKout);
    auto oGm = HeadBuf<bfloat16_t>(scratch, head, OffOintra);
    auto dsGm = HeadBuf<float>(scratch, head, OffDS);
    auto sGm = HeadBuf<bfloat16_t>(scratch, head, OffS);

    // Load the constant masks once and widen the readout RMSNorm weight.
    {
        auto weightBf16 = pool.ReinterpretCast<bfloat16_t>();
        DataCopy(weightBf16, weightGm, Dim);
        DataCopy(causalM, causalGm, ChunkElems);
        DataCopy(lowerM, lowerGm, ChunkElems);
        DataCopy(identityM, identityGm, ChunkElems);
        DataCopy(offsetsM, offsetsGm, ChunkElems);
        Mte2ToV();
        Cast(weightF32, weightBf16, RoundMode::CAST_NONE, Dim);
        PipeBarrier<PIPE_V>();
        VToMte2();
    }

    for (uint32_t i = 0; i < Chunk; ++i) {
        selOffsets.SetValue(i, (i * Heads + head) * uint32_t{sizeof(float)});
    }
    SToV();

    const uint32_t headCol = head * Dim;
    for (uint32_t c = 0; c < NumChunks; ++c) {
        const uint32_t chunkBase = c * Chunk;
        CrossCoreWaitFlag(FlagGramReady);

        // Suffix chunks start from the cached FP32 state after the 64-token
        // prefix chunk. Publish its BF16 copy for the first chunk's prior-state
        // projections exactly as the full 384-row kernel does at chunk c > 0.
        if (c == 0) {
            GlobalTensor<float> stateInGm;
            stateInGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateInAddr));
            const uint32_t sOff = lane * StateHalfElems;
            VToMte2();
            DataCopy(stateUb, stateInGm[head * Dim * Dim + sOff], StateHalfElems);
            Mte2ToV();
            auto sBf16 = pool[StateHalfElems].ReinterpretCast<bfloat16_t>();
            Cast(sBf16, stateUb, RoundMode::CAST_RINT, StateHalfElems);
            VToMte3();
            DataCopy(sGm[sOff], sBf16, StateHalfElems);
            Mte3ToV();
            VToMte2();
            NotifyEvent<PIPE_MTE3>(FlagStateReady);
        }

        // Both lanes load beta/logDecay for this chunk, cast beta to FP32, and
        // extract head h's 64-row gates and inclusive cumulative log-decay.
        // Gather selects the strided head column on Vector so the scalar loop
        // only performs the sequential cumulative sum.
        float expLast = 1.0f;
        {
            auto betaBf16 = pool.ReinterpretCast<bfloat16_t>();
            auto betaF32 = pool[Chunk * Heads / 2]; // after 1024 bf16 (2048 B = 512 f32)
            auto logF32 = betaF32[BetaElems];
            DataCopy(betaBf16, betaGm[chunkBase * GateStride], BetaElems);
            DataCopy(logF32, logGm[chunkBase * GateStride], BetaElems);
            Mte2ToV();
            Cast(betaF32, betaBf16, RoundMode::CAST_NONE, BetaElems);
            PipeBarrier<PIPE_V>();
            Gather(betaH, betaF32, selOffsets, 0, Chunk);
            Gather(expOut, logF32, selOffsets, 0, Chunk);
            PipeBarrier<PIPE_V>();
            VToS();

            float accSum = 0.0f;
            for (uint32_t i = 0; i < Chunk; ++i) {
                accSum += expOut.GetValue(i);
                cumH.SetValue(i, accSum);
            }
            SToV();
            Exp(expCum, cumH, Chunk);
            PipeBarrier<PIPE_V>();
            VToS();
            expLast = expCum.GetValue(Chunk - 1);
            // Prepare lane 1's 1D scaling factors on Vector while cumLast is in register.
            if (lane == 1) {
                const float cumLast = cumH.GetValue(Chunk - 1);
                Muls(tmp64, cumH, -1.0f, Chunk);
                PipeBarrier<PIPE_V>();
                Adds(tmp64, tmp64, cumLast, Chunk);
                PipeBarrier<PIPE_V>();
                Exp(expOut, tmp64, Chunk);
                Mul(betaExpCum, betaH, expCum, Chunk);
                Muls(scaleExpCum, expCum, Scale, Chunk);
                PipeBarrier<PIPE_V>();
                // X is stored negated so the cube can accumulate U - P in L0C.
                Muls(betaExpCum, betaExpCum, -1.0f, Chunk);
                PipeBarrier<PIPE_V>();
            }
            VToMte2();
        }

        // Step 1: lane 0 solves WY inverse T & scores; lane 1 scales X, Y, Qin, Kout.
        if (lane == 0) {
            auto power = pool[0 * ChunkElems];        // mkk / A
            auto mqkScores = pool[1 * ChunkElems];    // mqk / scores
            auto decT = pool[2 * ChunkElems];         // dec / solved (T)
            auto transposedBf = pool[3 * ChunkElems]; // transposed / bf16 output
            auto broadcast = pool[4 * ChunkElems];    // PivotTile * Chunk * 8 = 4096 f32

            DataCopy(power, mkkGm, ChunkElems);
            DataCopy(mqkScores, mqkGm, ChunkElems);
            Mte2ToV();

            // Build lower-triangular decay = exp((cum[i] - cum[j]) * causal) * causal.
            Brcb(brcb64, cumH, ChunkRowBlocks, {1, FloatLanesPerBlock});
            PipeBarrier<PIPE_V>();
            Sub(decT, brcb64, cumH, Chunk, Chunk, {1, 0, 1, ChunkRowBlocks, 1, 0});
            PipeBarrier<PIPE_V>();
            Mul(decT, decT, causalM, ChunkElems);
            PipeBarrier<PIPE_V>();
            Exp(decT, decT, ChunkElems);
            PipeBarrier<PIPE_V>();
            Mul(decT, decT, causalM, ChunkElems);
            PipeBarrier<PIPE_V>();

            // scores = Scale * dec * Mqk -> BF16. Keep the rounded scores in
            // transposedBf and defer the store so scores and T share one
            // V_MTE3/MTE3_V handshake.
            Mul(mqkScores, mqkScores, decT, ChunkElems);
            PipeBarrier<PIPE_V>();
            Muls(mqkScores, mqkScores, Scale, ChunkElems);
            PipeBarrier<PIPE_V>();
            auto scoresBf16 = transposedBf.ReinterpretCast<bfloat16_t>();
            Cast(scoresBf16, mqkScores, RoundMode::CAST_RINT, ChunkElems);

            // A = -(beta_i * dec_ij * Mkk_ij) on strict lower triangle.
            Mul(power, power, decT, ChunkElems);
            Brcb(brcb64, betaH, ChunkRowBlocks, {1, FloatLanesPerBlock});
            PipeBarrier<PIPE_V>();
            Mul(power, power, brcb64, Chunk, Chunk, {1, 1, 0, ChunkRowBlocks, ChunkRowBlocks, 1});
            PipeBarrier<PIPE_V>();
            Mul(power, power, lowerM, ChunkElems);
            PipeBarrier<PIPE_V>();

            // Initialize T = I + A from the resident identity.
            Add(decT, identityM, power, ChunkElems);
            PipeBarrier<PIPE_V>();

            // mqkScores is dead after the scores cast, so SolveInverse64 can use
            // it as its transpose scratch while transposedBf keeps the scores.
            SolveInverse64(decT, power, offsetsM, mqkScores, broadcast);
            PipeBarrier<PIPE_V>();
            // broadcast is dead after SolveInverse64; reuse its region for T.
            auto tBf16 = broadcast.ReinterpretCast<bfloat16_t>();
            Cast(tBf16, decT, RoundMode::CAST_RINT, ChunkElems);
            VToMte3();
            DataCopy(scoresGm, scoresBf16, ChunkElems);
            DataCopy(tGm, tBf16, ChunkElems);
            Mte3ToV();
        } else {
            // Lane 1 batches all three GM loads for a half-chunk into one
            // MTE2->V handshake and all four scratch stores into one V->MTE3
            // handshake. Inputs and outputs stay disjoint inside the 80 KiB
            // pool: 3 x 8 KiB inputs, 16 KiB FP32 working tile, 4 x 8 KiB
            // outputs (72 KiB total).
            auto bf16View = pool.ReinterpretCast<bfloat16_t>();
            auto inV = bf16View;
            auto inK = bf16View[HalfElems];
            auto inQ = bf16View[2 * HalfElems];
            auto xF32 = pool[3 * HalfElems / 2];
            auto outY = bf16View[5 * HalfElems];
            auto outX = bf16View[6 * HalfElems];
            auto outKout = bf16View[7 * HalfElems];
            auto outQin = bf16View[8 * HalfElems];
            const BinaryRepeatParams rowScale{1, 1, 0, DimRowBlocks, DimRowBlocks, 1};

            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t rowStart = half * HalfRows;
                const uint32_t gmOff = (chunkBase + rowStart) * HeadStride + headCol;
                const uint32_t scratchOff = rowStart * Dim;
                const DataCopyParams load{HalfRows, CopyBlocks128, GapBlocks128, 0};

                VToMte2();
                DataCopy(inV, vGm[gmOff], load);
                DataCopy(inK, kGm[gmOff], load);
                DataCopy(inQ, qGm[gmOff], load);
                Mte2ToV();

                // Y = beta * V
                Cast(xF32, inV, RoundMode::CAST_NONE, HalfElems);
                Brcb(brcb64, betaH[rowStart], HalfRows / FloatLanesPerBlock,
                     {1, FloatLanesPerBlock});
                PipeBarrier<PIPE_V>();
                Mul(xF32, xF32, brcb64, VectorLanes, HalfRows, rowScale);
                Mul(xF32[VectorLanes], xF32[VectorLanes], brcb64, VectorLanes, HalfRows, rowScale);
                PipeBarrier<PIPE_V>();
                Cast(outY, xF32, RoundMode::CAST_RINT, HalfElems);

                // X = betaExpCum * K (every suffix chunk has a prior state).
                PipeBarrier<PIPE_V>();
                Cast(xF32, inK, RoundMode::CAST_NONE, HalfElems);
                Brcb(brcb64, betaExpCum[rowStart], HalfRows / FloatLanesPerBlock,
                     {1, FloatLanesPerBlock});
                PipeBarrier<PIPE_V>();
                Mul(xF32, xF32, brcb64, VectorLanes, HalfRows, rowScale);
                Mul(xF32[VectorLanes], xF32[VectorLanes], brcb64, VectorLanes, HalfRows,
                    rowScale);
                PipeBarrier<PIPE_V>();
                Cast(outX, xF32, RoundMode::CAST_RINT, HalfElems);

                // Kout = expOut * K (c < NumChunks - 1).
                if (c + 1 < NumChunks) {
                    PipeBarrier<PIPE_V>();
                    Cast(xF32, inK, RoundMode::CAST_NONE, HalfElems);
                    Brcb(brcb64, expOut[rowStart], HalfRows / FloatLanesPerBlock,
                         {1, FloatLanesPerBlock});
                    PipeBarrier<PIPE_V>();
                    Mul(xF32, xF32, brcb64, VectorLanes, HalfRows, rowScale);
                    Mul(xF32[VectorLanes], xF32[VectorLanes], brcb64, VectorLanes, HalfRows,
                        rowScale);
                    PipeBarrier<PIPE_V>();
                    Cast(outKout, xF32, RoundMode::CAST_RINT, HalfElems);
                }

                // Qin = scale * expCum * Q (every suffix chunk has a prior state).
                PipeBarrier<PIPE_V>();
                Cast(xF32, inQ, RoundMode::CAST_NONE, HalfElems);
                Brcb(brcb64, scaleExpCum[rowStart], HalfRows / FloatLanesPerBlock,
                     {1, FloatLanesPerBlock});
                PipeBarrier<PIPE_V>();
                Mul(xF32, xF32, brcb64, VectorLanes, HalfRows, rowScale);
                Mul(xF32[VectorLanes], xF32[VectorLanes], brcb64, VectorLanes, HalfRows,
                    rowScale);
                PipeBarrier<PIPE_V>();
                Cast(outQin, xF32, RoundMode::CAST_RINT, HalfElems);

                VToMte3();
                DataCopy(yGm[scratchOff], outY, HalfElems);
                DataCopy(xGm[scratchOff], outX, HalfElems);
                if (c + 1 < NumChunks) {
                    DataCopy(koutGm[scratchOff], outKout, HalfElems);
                }
                DataCopy(qinGm[scratchOff], outQin, HalfElems);
                Mte3ToV();
            }
        }
        NotifyEvent<PIPE_MTE3>(FlagPrepReady);

        // Step 3: wait for O (and dS if c + 1 < NumChunks).
        CrossCoreWaitFlag(FlagOutReady);

        // Step 3a: Update persistent FP32 state and publish BF16 S before readout
        // so AIC can start the next chunk's prior-state projections sooner.
        if (c + 1 < NumChunks) {
            const uint32_t sOff = lane * StateHalfElems;
            auto dsF32 = pool[0];
            auto sBf16 = pool[StateHalfElems].ReinterpretCast<bfloat16_t>();
            VToMte2();
            DataCopy(dsF32, dsGm[sOff], StateHalfElems);
            Mte2ToV();
            Muls(stateUb, stateUb, expLast, StateHalfElems);
            PipeBarrier<PIPE_V>();
            Add(stateUb, stateUb, dsF32, StateHalfElems);
            PipeBarrier<PIPE_V>();
            Cast(sBf16, stateUb, RoundMode::CAST_RINT, StateHalfElems);
            VToMte3();
            DataCopy(sGm[sOff], sBf16, StateHalfElems);
            Mte3ToV();
            NotifyEvent<PIPE_MTE3>(FlagStateReady);
        }

        // Step 3b: The cube already rounded O = O_intra + O_prior to BF16 and
        // the fused gated RMS readout consumes that BF16 tensor.
        {
            const uint32_t rowStart = lane * HalfRows;
            const uint32_t rowOff = rowStart * Dim;
            const uint32_t gmOff = (chunkBase + rowStart) * HeadStride + headCol;

            auto data = pool[0];                                          // 4096 f32 (16 KiB)
            auto work = pool[HalfElems];                                  // 4096 f32 (16 KiB)
            auto aux = pool[2 * HalfElems];                               // 4096 f32 (16 KiB)
            auto gateBf16 = pool[3 * HalfElems].ReinterpretCast<bfloat16_t>(); // 4096 bf16
            auto rounded = gateBf16[HalfElems];                           // 4096 bf16
            auto outBf16 = rounded[HalfElems];                            // 4096 bf16
            auto stats = pool[4 * HalfElems + HalfElems / 2];             // 32 f32
            auto broadcast = stats[HalfRows];                             // 256 f32

            VToMte2();
            DataCopy(rounded, oGm[rowOff], HalfElems);
            DataCopy(gateBf16, gateGm[gmOff],
                     DataCopyParams{HalfRows, CopyBlocks128, GapBlocks128, 0});
            Mte2ToV();

            // Preserve the BF16 rounding point between recurrence output and readout.
            Cast(data, rounded, RoundMode::CAST_NONE, HalfElems);
            PipeBarrier<PIPE_V>();

            Mul(work, data, data, HalfElems);
            PipeBarrier<PIPE_V>();
            Add(aux, work, work[VectorLanes], VectorLanes, HalfRows,
                {1, 1, 1, HalfRowBlocks, DimRowBlocks, DimRowBlocks});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(stats, aux, VectorLanes, HalfRows, 1, 1, HalfRowBlocks);
            PipeBarrier<PIPE_V>();
            Muls(stats, stats, 1.0f / Dim, HalfRows);
            PipeBarrier<PIPE_V>();
            Adds(stats, stats, eps, HalfRows);
            PipeBarrier<PIPE_V>();
            Rsqrt(stats, stats, HalfRows);
            PipeBarrier<PIPE_V>();
            Brcb(broadcast, stats, HalfRows / FloatLanesPerBlock, {1, FloatLanesPerBlock});
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams rowScale{1, 1, 0, DimRowBlocks, DimRowBlocks, 1};
            Mul(data, data, broadcast, VectorLanes, HalfRows, rowScale);
            Mul(data[VectorLanes], data[VectorLanes], broadcast, VectorLanes, HalfRows, rowScale);
            PipeBarrier<PIPE_V>();

            // The learned weight multiplication reads and produces BF16 values.
            Cast(rounded, data, RoundMode::CAST_RINT, HalfElems);
            PipeBarrier<PIPE_V>();
            Cast(data, rounded, RoundMode::CAST_NONE, HalfElems);
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams weightScale{1, 1, 1, DimRowBlocks, DimRowBlocks, 0};
            Mul(data, data, weightF32, VectorLanes, HalfRows, weightScale);
            Mul(data[VectorLanes], data[VectorLanes], weightF32[VectorLanes], VectorLanes,
                HalfRows, weightScale);
            PipeBarrier<PIPE_V>();
            Cast(rounded, data, RoundMode::CAST_RINT, HalfElems);
            Cast(work, gateBf16, RoundMode::CAST_NONE, HalfElems);
            PipeBarrier<PIPE_V>();
            Cast(data, rounded, RoundMode::CAST_NONE, HalfElems);

            // SiLU reads the BF16 projection and stays in FP32 through the gating product.
            Muls(aux, work, -1.0f, HalfElems);
            PipeBarrier<PIPE_V>();
            Exp(aux, aux, HalfElems);
            PipeBarrier<PIPE_V>();
            Adds(aux, aux, 1.0f, HalfElems);
            PipeBarrier<PIPE_V>();
            Div(work, work, aux, HalfElems);
            PipeBarrier<PIPE_V>();
            Mul(data, data, work, HalfElems);
            PipeBarrier<PIPE_V>();
            Cast(outBf16, data, RoundMode::CAST_RINT, HalfElems);

            VToMte3();
            DataCopy(outGm[gmOff], outBf16,
                     DataCopyParams{HalfRows, CopyBlocks128, 0, GapBlocks128});
            Mte3ToV();
            // The next chunk's first MTE2 load (beta/logDecay) writes the pool
            // region the readout just read; order it after this chunk's Vector
            // and MTE3 work.
            VToMte2();
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void apxinf_chunk_gated_delta_320_bf16_910b(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR logDecay,
    GM_ADDR gate, GM_ADDR weight,
    GM_ADDR causal, GM_ADDR negStrictLower, GM_ADDR identity, GM_ADDR transposeOffsets,
    GM_ADDR scratch, GM_ADDR stateIn, GM_ADDR out, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const uint32_t head = GetBlockIdx() / GetTaskRation();
    if (head >= Heads) {
        return;
    }
    if ASCEND_IS_AIC {
        DeltaCube cube;
        cube.Run(q, k, scratch, head);
    }
    if ASCEND_IS_AIV {
        DeltaVector(q, k, v, beta, logDecay, gate, weight,
                    causal, negStrictLower, identity, transposeOffsets,
                    scratch, stateIn, out, head, GetSubBlockIdx(), eps);
    }
}
