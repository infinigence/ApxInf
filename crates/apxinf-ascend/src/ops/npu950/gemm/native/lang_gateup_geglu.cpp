#include <cstdlib>
#include "kernel_operator.h"
#include "add_rms_norm_cast.h"
using namespace AscendC;
using F8 = fp8_e4m3fn_t;
constexpr FixpipeConfig kCfgRow = {CO2Layout::ROW_MAJOR, false};
constexpr FixpipeConfig kCfgRowUB = {CO2Layout::ROW_MAJOR, true};
namespace lgr {
using namespace AscendC::Reg;
constexpr CastTrait castBf16ToF32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castF32ToFp8 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
}

namespace {
constexpr int kM = 951;
constexpr int kK = 2048;
constexpr int kH = 16384;      // GeGLU output columns
constexpr int kTM = 256;
constexpr int kTNout = 128;    // output columns per tile
constexpr int kTN = 2 * kTNout;// packed weight rows per tile = [up][gate]
constexpr int kKp = 256;       // L1 K panel
constexpr int kBaseK = 128;    // L0 K chunk
constexpr int kBlocks = 28;
constexpr int kNTiles = kH / kTNout;
constexpr int kMTiles = (kM + kTM - 1) / kTM;
constexpr uint32_t kReadyBase = 0;
constexpr uint32_t kReuseBase = 2;
constexpr uint32_t kLane1 = 16;
constexpr uint32_t kSlotElems = kTM * kTN; // BF16 elements

__aicore__ inline void LoadND2NZ(LocalTensor<F8>& dst, __gm__ F8* src, int rows, int cols, int strideCols) {
    GlobalTensor<F8> g; g.SetGlobalBuffer(src);
    Nd2NzParams p;
    p.ndNum = 1; p.nValue = rows; p.dValue = cols; p.srcDValue = strideCols;
    p.srcNdMatrixStride = 0; p.dstNzC0Stride = ((rows + 31) >> 5 << 5);
    p.dstNzNStride = 1; p.dstNzMatrixStride = 0;
    DataCopy(dst, g, p);
}
__aicore__ inline void LoadL1ToL0A(LocalTensor<F8>& aL0, LocalTensor<F8>& aL1,
                                   uint32_t kSplit, uint32_t mSplit, uint32_t l1Offset) {
    LoadData2DParamsV2 p;
    p.mStartPosition = 0; p.kStartPosition = 0; p.ifTranspose = false;
    p.mStep = ((mSplit + 15) >> 4 << 4) >> 4;
    p.kStep = ((kSplit + 31) >> 5 << 5) >> 5;
    p.srcStride = ((mSplit + 31) >> 5 << 5) >> 4;
    p.dstStride = p.mStep;
    LoadData(aL0, aL1[l1Offset], p);
}
__aicore__ inline void LoadL1ToL0B(LocalTensor<F8>& bL0, LocalTensor<F8>& bL1,
                                   uint32_t kSplit, uint32_t nSplit, uint32_t l1Offset) {
    LoadData2DParamsV2 p;
    p.mStartPosition = 0; p.kStartPosition = 0; p.ifTranspose = false;
    p.mStep = ((nSplit + 15) >> 4 << 4) >> 4;
    p.kStep = ((kSplit + 31) >> 5 << 5) >> 5;
    p.srcStride = ((nSplit + 31) >> 5 << 5) >> 4;
    p.dstStride = p.mStep;
    LoadData(bL0, bL1[l1Offset], p);
}
__aicore__ inline void TileRangeAll(int block, int& tileStart, int& tileCount) {
    // 7 blocks per M tile, identical N-range per local block index so the four
    // M groups stream the same weight panels concurrently (L2 reuse).
    constexpr int kBlocksPerM = kBlocks / kMTiles; // 7
    constexpr int kBase = kNTiles / kBlocksPerM;   // 18
    constexpr int kRem = kNTiles % kBlocksPerM;    // 2
    const int mt = block / kBlocksPerM;
    const int local = block % kBlocksPerM;
    tileCount = kBase + (local < kRem ? 1 : 0);
    const int nStart = local * kBase + (local < kRem ? local : kRem);
    tileStart = mt * kNTiles + nStart;
}
} // namespace


__aicore__ inline void LoadContigF8(LocalTensor<F8>& dst, __gm__ F8* src) {
    GlobalTensor<F8> g; g.SetGlobalBuffer(src);
    DataCopyParams p{1, (uint16_t)(kTN * kKp / 32), 0, 0};
    DataCopy(dst, g, p);
}

#define ISSUE_LOAD_CC(CC) do { \
    const int _c = (CC); \
    const int _p = _c / chunksPerPanel; \
    const int _inP = _c % chunksPerPanel; \
    const int _l1s = _p & 1; \
    const int _l0s = _c & 1; \
    if (_inP == 0) { \
        WaitFlag<HardEvent::MTE2_MTE1>(_l1s ? EVENT_ID7 : EVENT_ID6); \
        if (_p + 1 < panels) { \
            const int _nxt = (_p + 1) & 1; \
            WaitFlag<HardEvent::MTE1_MTE2>(_nxt ? EVENT_ID5 : EVENT_ID4); \
            LoadND2NZ(l1A[_nxt], gA + (int64_t)rowBase * kK + (_p + 1) * kKp, mActual, kKp, kK); \
            LoadContigF8(l1B[_nxt], gW + (int64_t)(nIdx * kTN) * kK + (int64_t)(_p + 1) * (kTN * kKp)); \
            SetFlag<HardEvent::MTE2_MTE1>(_nxt ? EVENT_ID7 : EVENT_ID6); \
        } \
    } \
    LoadL1ToL0A(l0a[_l0s], l1A[_l1s], kBaseK, mActual, mAlign * (_inP * kBaseK)); \
    LoadL1ToL0B(l0b[_l0s], l1B[_l1s], kBaseK, kTN, kTN * (_inP * kBaseK)); \
    SetFlag<HardEvent::MTE1_M>(_l0s ? EVENT_ID3 : EVENT_ID2); \
    if (_inP == chunksPerPanel - 1) { \
        SetFlag<HardEvent::MTE1_MTE2>(_l1s ? EVENT_ID5 : EVENT_ID4); \
    } \
} while (0)

extern "C" __global__ __aicore__ void lang_gateup_geglu(
    GM_ADDR a, GM_ADDR w, GM_ADDR scale, GM_ADDR ws, GM_ADDR out,
    GM_ADDR proj, GM_ADDR residual, GM_ADDR norm_gamma, GM_ADDR hidden_out,
    float norm_eps, uint32_t do_norm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int block = GetBlockIdx() / GetTaskRation();
    int tileStart, tileCount;
    TileRangeAll(block, tileStart, tileCount);
    GlobalTensor<bfloat16_t> slots;
    slots.SetGlobalBuffer((__gm__ bfloat16_t*)ws + block * 2 * kSlotElems);
    GlobalTensor<bfloat16_t> gSlot0, gSlot1;
    gSlot0.SetGlobalBuffer((__gm__ bfloat16_t*)ws + (block * 2 + 0) * kSlotElems);
    gSlot1.SetGlobalBuffer((__gm__ bfloat16_t*)ws + (block * 2 + 1) * kSlotElems);

    if ASCEND_IS_AIC {
        TPipe pipe;
        TBuf<TPosition::A1> l1buf; pipe.InitBuffer(l1buf, 512 * 1024);
        auto l1u = l1buf.Get<uint8_t>();
        LocalTensor<F8> l1All = l1u.ReinterpretCast<F8>();
        LocalTensor<F8> l1A[2] = {l1All[0], l1All[65536]};
        LocalTensor<F8> l1B[2] = {l1All[131072], l1All[196608]};
        LocalTensor<uint64_t> l1S = l1u[262144].ReinterpretCast<uint64_t>();
        TBuf<TPosition::A2> abuf; TBuf<TPosition::B2> bbuf; TBuf<TPosition::CO1> cbuf;
        pipe.InitBuffer(abuf, 65536);
        pipe.InitBuffer(bbuf, 65536);
        pipe.InitBuffer(cbuf, 262144);
        LocalTensor<F8> l0aAll = abuf.Get<uint8_t>().ReinterpretCast<F8>();
        LocalTensor<F8> l0bAll = bbuf.Get<uint8_t>().ReinterpretCast<F8>();
        LocalTensor<F8> l0a[2] = {l0aAll[0], l0aAll[32768]};
        LocalTensor<F8> l0b[2] = {l0bAll[0], l0bAll[32768]};
        auto l0c = cbuf.Get<float>();
        GlobalTensor<uint64_t> gScale; gScale.SetGlobalBuffer((__gm__ uint64_t*)scale);
        for (int t = 0; t < tileCount; ++t) {
            const int nIdxS = (tileStart + t) % kNTiles;
            DataCopyParams sp{1, (uint16_t)(kTN * 8 / 32), 0, 0};
            DataCopy(l1S[t * kTN], gScale[nIdxS * kTN], sp);
        }
        PipeBarrier<PIPE_ALL>();
        __gm__ F8* gA = (__gm__ F8*)a;
        __gm__ F8* gW = (__gm__ F8*)w;
        GlobalTensor<bfloat16_t> gWsSlot[2] = {gSlot0, gSlot1};
        SetMMLayoutTransform(true);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        int count = 0;
        const int panels = kK / kKp;
        const int chunksPerPanel = kKp / kBaseK;
        const int totalChunks = panels * chunksPerPanel;
        // preload first tile panel0
        {
            const int mt0 = tileStart / kNTiles;
            const int nIdx0 = tileStart % kNTiles;
            const int rowBase0 = mt0 * kTM;
            const int mActual0 = (kM - rowBase0 < kTM) ? (kM - rowBase0) : kTM;
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            if (do_norm) {
                LoadContigF8(l1B[0], gW + (int64_t)(nIdx0 * kTN) * kK);
                SyncAll<false>();
                LoadND2NZ(l1A[0], gA + (int64_t)rowBase0 * kK, mActual0, kKp, kK);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
            } else {
                LoadND2NZ(l1A[0], gA + (int64_t)rowBase0 * kK, mActual0, kKp, kK);
                LoadContigF8(l1B[0], gW + (int64_t)(nIdx0 * kTN) * kK);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
            }
        }
        for (int local = 0; local < tileCount; ++local) {
            const int tileIdx = tileStart + local;
            const int mt = tileIdx / kNTiles;
            const int t = local;
            const int rowBase = mt * kTM;
            const int mActual = (kM - rowBase < kTM) ? (kM - rowBase) : kTM;
            const int mAlign = ((mActual + 31) >> 5 << 5);
            const int nIdx = tileIdx % kNTiles;
            const int slot = count & 1;
                ISSUE_LOAD_CC(0);
                if (local > 0) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); }
                for (int c = 0; c < totalChunks; ++c) {
                    const int l0s = c & 1;
                    WaitFlag<HardEvent::MTE1_M>(l0s ? EVENT_ID3 : EVENT_ID2);
                    MmadParams mp;
                    mp.m = mActual; mp.n = kTN; mp.k = kBaseK;
                    mp.cmatrixInitVal = (c == 0);
                    mp.cmatrixSource = false; mp.disableGemv = true;
                    mp.unitFlag = 0;
                    Mmad(l0c, l0a[l0s], l0b[l0s], mp);
                    SetFlag<HardEvent::M_S>(l0s ? EVENT_ID1 : EVENT_ID0);
                    if (c >= 1) {
                        WaitFlag<HardEvent::M_S>(l0s ? EVENT_ID0 : EVENT_ID1);
                    }
                    if (c + 1 < totalChunks) {
                        ISSUE_LOAD_CC(c + 1);
                        // slot 0 is released after the panel-6 L1->L0 load; start the
                        // next tile's panel 0 now so its MTE2 overlaps the last 3 chunks.
                        if (c + 1 == totalChunks - 3 && local + 1 < tileCount) {
                            const int nt = tileIdx + 1;
                            const int nmt = nt / kNTiles;
                            const int nnIdx = nt % kNTiles;
                            const int nrowBase = nmt * kTM;
                            const int nmActual = (kM - nrowBase < kTM) ? (kM - nrowBase) : kTM;
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                            LoadND2NZ(l1A[0], gA + (int64_t)nrowBase * kK, nmActual, kKp, kK);
                            LoadContigF8(l1B[0], gW + (int64_t)(nnIdx * kTN) * kK);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                        }
                    }
                }
                WaitFlag<HardEvent::M_S>(((totalChunks - 1) & 1) ? EVENT_ID1 : EVENT_ID0);
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                if (count >= 2) {
                    CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + slot);
                    CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + slot + kLane1);
                }
                {
                    const int half = (mActual + 1) / 2;
                    LocalTensor<bfloat16_t> ubSlot(TPosition::VECIN,
                        slot * (kTM / 2) * kTN * sizeof(bfloat16_t), (kTM / 2) * kTN);
                    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp;
                    fp.nSize = kTN; fp.mSize = half;
                    fp.srcStride = ((mActual + 15) >> 4 << 4);
                    fp.dstStride = kTN;
                    fp.quantPre = QuantMode_t::VQF322BF16_PRE;
                    fp.reluEn = false; fp.unitFlag = 0; fp.dualDstCtl = 0;
                    fp.params.ndNum = 1; fp.params.srcNdStride = 0; fp.params.dstNdStride = 0;
                    LocalTensor<uint64_t> scaleSlice = l1S[t * kTN];
                    fp.subBlockId = false;
                    Fixpipe<bfloat16_t, float, kCfgRowUB>(ubSlot, l0c, scaleSlice, fp);
                    fp.subBlockId = true;
                    fp.mSize = mActual - half;
                    LocalTensor<float> l0c2 = l0c[half * 16];
                    Fixpipe<bfloat16_t, float, kCfgRowUB>(ubSlot, l0c2, scaleSlice, fp);
                    if (local + 1 < tileCount) { SetFlag<HardEvent::FIX_M>(EVENT_ID0); }
                }
                CrossCoreSetFlag<4, PIPE_FIX>(kReadyBase + slot);
                CrossCoreSetFlag<4, PIPE_FIX>(kReadyBase + slot + kLane1);
                ++count;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 0);
        CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 0 + kLane1);
        CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 1);
        CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 1 + kLane1);
        PipeBarrier<PIPE_ALL>();
    }
    if ASCEND_IS_AIV {
        using namespace AscendC::Reg;
        const int lane = GetSubBlockIdx();
        const int laneOff = lane ? kLane1 : 0;
        GlobalTensor<F8> gOut;
        gOut.SetGlobalBuffer((__gm__ F8*)out);
        if (do_norm) {
            TPipe npipe;
            vrn_fused::RunRows(npipe, proj, residual, norm_gamma, hidden_out, a,
                951u, (uint32_t)(block * 2 + lane), (uint32_t)(kBlocks * 2), norm_eps);
            SyncAll<false>();
        }
        constexpr int kChunkRows = 64;
        constexpr int kSlotBytes = (kTM / 2) * kTN * sizeof(bfloat16_t);
        constexpr int kOutElems = (kTM / 2) * kTNout;
        LocalTensor<bfloat16_t> ubSlot[2] = {
            LocalTensor<bfloat16_t>(TPosition::VECCALC, 0, (kTM / 2) * kTN),
            LocalTensor<bfloat16_t>(TPosition::VECCALC, kSlotBytes, (kTM / 2) * kTN)};
        LocalTensor<F8> ubOut(TPosition::VECCALC, 2 * kSlotBytes, kOutElems);
        __local_mem__ fp8_e4m3fn_t* outp = (__local_mem__ fp8_e4m3fn_t*)ubOut.GetPhyAddr();
        int count = 0;
        for (int local = 0; local < tileCount; ++local) {
            const int tileIdx = tileStart + local;
            const int mt = tileIdx / kNTiles;
            const int rowBase = mt * kTM;
            const int mActual = (kM - rowBase < kTM) ? (kM - rowBase) : kTM;
            const int half = (mActual + 1) / 2;
            const int rowStart = lane == 0 ? 0 : half;
            const int rowCount = lane == 0 ? half : (mActual - half);
            const int nIdx = tileIdx % kNTiles;
            const int slot = count & 1;
            CrossCoreWaitFlag<4, PIPE_V>(kReadyBase + slot + laneOff);
            auto xslot = ubSlot[slot];
            __local_mem__ bfloat16_t* slotp = (__local_mem__ bfloat16_t*)xslot.GetPhyAddr();
            for (int rc = 0; rc < rowCount; rc += kChunkRows) {
                const int nr = (rowCount - rc < kChunkRows) ? (rowCount - rc) : kChunkRows;
                __VEC_SCOPE__ {
                    RegTensor<bfloat16_t> x16, y16;
                    RegTensor<float> xf, yg, h;
                    RegTensor<fp8_e4m3fn_t> f8;
                    MaskReg p = CreateMask<float>();
                    for (uint16_t r = 0; r < (uint16_t)nr; ++r) {
                        uint32_t rowbase = (uint32_t)(rc + r) * kTN;
                        uint32_t obase = (uint32_t)(rc + r) * kTNout;
                        for (uint16_t i = 0; i < 2; ++i) {
                            uint32_t off = (uint32_t)i * 64;
                            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x16, slotp + rowbase + off);
                            Cast<float, bfloat16_t, lgr::castBf16ToF32>(xf, x16, p);
                            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(y16, slotp + rowbase + kTNout + off);
                            Cast<float, bfloat16_t, lgr::castBf16ToF32>(yg, y16, p);
                            Mul(h, yg, yg, p);
                            Mul(h, h, yg, p);
                            Muls(h, h, 0.044715f, p);
                            Add(h, h, yg, p);
                            Muls(h, h, -1.5957691216057308f, p);
                            Exp(h, h, p);
                            Adds(h, h, 1.0f, p);
                            Div(yg, yg, h, p);
                            Mul(xf, xf, yg, p);
                            Mins(xf, xf, 448.0f, p);
                            Maxs(xf, xf, -448.0f, p);
                            Cast<fp8_e4m3fn_t, float, lgr::castF32ToFp8>(f8, xf, p);
                            DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(outp + obase + off, f8, p);
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyParams op;
                op.blockCount = (uint16_t)nr;
                op.blockLen = (uint16_t)(kTNout / 32);
                op.srcStride = 0;
                op.dstStride = (uint16_t)((kH - kTNout) / 32);
                LocalTensor<F8> outSlice = ubOut[rc * kTNout];
                DataCopy(gOut[(rowBase + rowStart + rc) * kH + nIdx * kTNout], outSlice, op);
                PipeBarrier<PIPE_ALL>();
            }
            CrossCoreSetFlag<4, PIPE_MTE3>(kReuseBase + slot + laneOff);
            ++count;
        }
        PipeBarrier<PIPE_ALL>();
    }
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_lang_gateup_geglu(
    void* stream, void* a, void* w, void* scale, void* ws, void* out) {
    lang_gateup_geglu<<<kBlocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)ws, (GM_ADDR)out,
        (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr,
        0.0f, 0u);
    return 0;
}
extern "C" int launch_lang_gateup_geglu_norm(
    void* stream, void* a, void* w, void* scale, void* ws, void* out,
    void* proj, void* residual, void* norm_gamma, void* hidden_out, float norm_eps) {
    lang_gateup_geglu<<<kBlocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)ws, (GM_ADDR)out,
        (GM_ADDR)proj, (GM_ADDR)residual, (GM_ADDR)norm_gamma, (GM_ADDR)hidden_out,
        norm_eps, 1u);
    return 0;
}
#endif
#ifdef ISSUE_LOAD_CC
#undef ISSUE_LOAD_CC
#endif

