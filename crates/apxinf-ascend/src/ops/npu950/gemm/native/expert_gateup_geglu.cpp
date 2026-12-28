#include <cstdlib>
#include "kernel_operator.h"
#include "adarms_fused.h"
using namespace AscendC;
using F8 = fp8_e4m3fn_t;
constexpr FixpipeConfig kCfgRow = {CO2Layout::ROW_MAJOR, false};
constexpr FixpipeConfig kCfgRowUB = {CO2Layout::ROW_MAJOR, true};
namespace r36 {
using namespace AscendC::Reg;
constexpr CastTrait castBf16ToF32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castF32ToFp8 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
}

namespace {
constexpr int kM = 50;
constexpr int kK = 1024;
constexpr int kH = 4096;      // GeGLU output columns
constexpr int kTM = 256;
constexpr int kTNout = 128;    // output columns per tile
constexpr int kTN = 2 * kTNout;// packed weight rows per tile = [up][gate]
constexpr int kKp = 256;       // L1 K panel
constexpr int kBaseK = 128;    // L0 K chunk
constexpr int kBlocks = 28; // probe uses runtime
constexpr int kNTiles = kH / kTNout;
constexpr int kMTiles = (kM + kTM - 1) / kTM;
constexpr uint32_t kReadyBase = 0;
constexpr uint32_t kReuseBase = 2;
constexpr uint32_t kLane1 = 16;
constexpr uint32_t kSlotElems = 64 * kTN; // BF16 elements (rows aligned to 64)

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
__aicore__ inline void TileRange(int block, int blocks, int& nStart, int& nCount) {
    int base = kNTiles / blocks;
    int rem = kNTiles % blocks;
    nCount = base + (block < rem ? 1 : 0);
    nStart = block * base + (block < rem ? block : rem);
}
} // namespace


__aicore__ inline void LoadContigF8(LocalTensor<F8>& dst, __gm__ F8* src) {
    GlobalTensor<F8> g; g.SetGlobalBuffer(src);
    DataCopyParams p{1, (uint16_t)(kTN * kKp / 32), 0, 0};
    DataCopy(dst, g, p);
}

// Load all four K panels of one packed weight tile consecutively into a
// full-tile L1 buffer (256 KB) so the cube can overlap the transfer with the
// AIV AdaRMS prologue and reuse the resident tile for every K chunk.
__aicore__ inline void LoadWeightFull(LocalTensor<F8>& dst, __gm__ F8* src) {
    for (int p = 0; p < 4; ++p) {
        LocalTensor<F8> sub = dst[p * kTN * kKp];
        LoadContigF8(sub, src + (int64_t)p * (kTN * kKp));
    }
}

// Load the whole [rows, 1024] activation into a full-K NZ L1 buffer.
__aicore__ inline void LoadAFull(LocalTensor<F8>& dst, __gm__ F8* src, int rows, int align) {
    for (int p = 0; p < 4; ++p) {
        LocalTensor<F8> sub = dst[p * align * kKp];
        LoadND2NZ(sub, src + (int64_t)p * kKp, rows, kKp, kK);
    }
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

extern "C" __global__ __aicore__ void expert_gateup_geglu(
    GM_ADDR a, GM_ADDR w, GM_ADDR scale, GM_ADDR ws, GM_ADDR out, uint32_t blocks,
    GM_ADDR proj, GM_ADDR residual, GM_ADDR gate_style, GM_ADDR norm_style,
    GM_ADDR hidden_out, float eps, uint32_t do_adarms,
    GM_ADDR down_w, GM_ADDR down_scale, GM_ADDR down_out, uint32_t do_down) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int block = GetBlockIdx() / GetTaskRation();
    int nStart, nCount;
    TileRange(block, (int)blocks, nStart, nCount);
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
        LocalTensor<F8> l1Afull = l1All[0];
        LocalTensor<F8> l1B[4] = {l1All[65536], l1All[131072],
                                   l1All[196608], l1All[262144]};
        LocalTensor<uint64_t> l1S = l1u[327680].ReinterpretCast<uint64_t>();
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
        for (int t = 0; t < nCount; ++t) {
            DataCopyParams sp{1, (uint16_t)(kTN * 8 / 32), 0, 0};
            DataCopy(l1S[t * kTN], gScale[(nStart + t) * kTN], sp);
        }
        __gm__ F8* gA = (__gm__ F8*)a;
        __gm__ F8* gW = (__gm__ F8*)w;
        GlobalTensor<bfloat16_t> gWsSlot[2] = {gSlot0, gSlot1};
        SetMMLayoutTransform(true);
        int count = 0;
        const int totalChunks = kK / kBaseK;
        const int totalTiles = kMTiles * nCount;
        const int mActual = kM;
        const int mAlign = ((mActual + 31) >> 5 << 5);
        // Preload the first two weight panels of tile 0 before the AdaRMS
        // prologue barrier so the transfer overlaps the AIV prologue. The
        // remaining panels and the next tile's panels stream through the same
        // four L1 panel slots behind per-panel ready/free flags.
        for (int p = 0; p < 2; ++p) {
            LoadContigF8(l1B[p], gW + (int64_t)(nStart * kTN) * kK
                                     + (int64_t)p * (kTN * kKp));
            SetFlag<HardEvent::MTE2_MTE1>(p == 0 ? EVENT_ID0 : EVENT_ID1);
        }
        if (do_adarms) { SyncAll<false>(); }
        LoadAFull(l1Afull, gA, mActual, mAlign);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        for (int p = 2; p < 4; ++p) {
            LoadContigF8(l1B[p], gW + (int64_t)(nStart * kTN) * kK
                                     + (int64_t)p * (kTN * kKp));
            SetFlag<HardEvent::MTE2_MTE1>(p == 2 ? EVENT_ID2 : EVENT_ID3);
        }
        for (int local = 0; local < totalTiles; ++local) {
            const int t = local % nCount;
            const int slot = count & 1;
            if (do_down && local == totalTiles - 1 && block < 16) {
                // Prefetch 11 of the 16 down weight panels into the free L1
                // region while the last gate-up tile computes. The remaining
                // panels and the activation quarters load after the barrier.
                __gm__ F8* gP = (__gm__ F8*)down_w;
                for (int p = 0; p < 11; ++p) {
                    LocalTensor<F8> bp = l1All[331776 + p * 16384];
                    LoadND2NZ(bp, gP + (int64_t)block * 64 * 4096 + (int64_t)p * 256,
                              64, 256, 4096);
                }
            }
            if (local > 0) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); }
            if (local == 0) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7); }
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LoadL1ToL0A(l0a[0], l1Afull, kBaseK, mActual, mAlign * 0);
            LoadL1ToL0B(l0b[0], l1B[0], kBaseK, kTN, kTN * 0);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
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
                    const int nc = c + 1;
                    const int nl0s = nc & 1;
                    const int np = nc / 2;
                    const int nq = nc & 1;
                    if (nq == 0) {
                        WaitFlag<HardEvent::MTE2_MTE1>(
                            np == 0 ? EVENT_ID0 : np == 1 ? EVENT_ID1
                            : np == 2 ? EVENT_ID2 : EVENT_ID3);
                    }
                    LoadL1ToL0A(l0a[nl0s], l1Afull, kBaseK, mActual,
                                mAlign * (nc * kBaseK));
                    LoadL1ToL0B(l0b[nl0s], l1B[np], kBaseK, kTN,
                                kTN * (nq * kBaseK));
                    SetFlag<HardEvent::MTE1_M>(nl0s ? EVENT_ID3 : EVENT_ID2);
                    if (nq == 1 && local + 1 < totalTiles) {
                        const int nnIdx = nStart + ((local + 1) % nCount);
                        const event_t fev = np == 0 ? EVENT_ID4
                            : np == 1 ? EVENT_ID5 : np == 2 ? EVENT_ID6 : EVENT_ID7;
                        SetFlag<HardEvent::MTE1_MTE2>(fev);
                        WaitFlag<HardEvent::MTE1_MTE2>(fev);
                        LoadContigF8(l1B[np], gW
                            + (int64_t)(nnIdx * kTN) * kK
                            + (int64_t)np * (kTN * kKp));
                        SetFlag<HardEvent::MTE2_MTE1>(
                            np == 0 ? EVENT_ID0 : np == 1 ? EVENT_ID1
                            : np == 2 ? EVENT_ID2 : EVENT_ID3);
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
                if (local + 1 < totalTiles) { SetFlag<HardEvent::FIX_M>(EVENT_ID0); }
            }
            CrossCoreSetFlag<4, PIPE_FIX>(kReadyBase + slot);
            CrossCoreSetFlag<4, PIPE_FIX>(kReadyBase + slot + kLane1);
            ++count;
        }
        CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 0);
        CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 0 + kLane1);
        if (totalTiles >= 2) {
            CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 1);
            CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 1 + kLane1);
        }
        PipeBarrier<PIPE_ALL>();
        if (do_down) {
            SyncAll<false>();
            if (block < 16) {
                // Down projection [50,4096] F8 codes x [1024,4096] F8 weights
                // -> BF16 [50,1024], 16 blocks of 64 output columns.
                const int dn = block;
                LocalTensor<F8> l1Aq[2] = {l1All[81920], l1All[147456]}; // 64KB each
                LocalTensor<uint64_t> l1Sdown = l1u[512000].ReinterpretCast<uint64_t>();
                GlobalTensor<uint64_t> gDScale; gDScale.SetGlobalBuffer((__gm__ uint64_t*)down_scale);
                DataCopyParams dsp{1, (uint16_t)(64 * 8 / 32), 0, 0};
                DataCopy(l1Sdown, gDScale[dn * 64], dsp);
                __gm__ F8* gDW = (__gm__ F8*)down_w;
                __gm__ F8* gDA = (__gm__ F8*)out;
                GlobalTensor<bfloat16_t> gDOut;
                gDOut.SetGlobalBuffer((__gm__ bfloat16_t*)down_out + dn * 64);
                const int dmActual = 50;
                const int dmAlign = 64;
                // Panels 0..10 were prefetched in the free L1 region during the
                // gate-up tile. Load the first A quarter before the remaining
                // 5 weight panels so the cube can start q0 while MTE2 streams
                // the rest of A and those panels behind the q0/q1 compute.
                LoadND2NZ(l1Aq[0], gDA, dmActual, 1024, 4096);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                LoadND2NZ(l1Aq[1], gDA + 1024, dmActual, 1024, 4096);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                for (int p = 11; p < 16; ++p) {
                    LocalTensor<F8> bpanel = l1All[(p - 11) * 16384];
                    LoadND2NZ(bpanel,
                        gDW + (int64_t)dn * 64 * 4096 + (int64_t)p * 256, 64, 256, 4096);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                const event_t qev[2] = {EVENT_ID6, EVENT_ID7};
                for (int q = 0; q < 4; ++q) {
                    const int qs = q & 1;
                    if (q == 2) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5); }
                    WaitFlag<HardEvent::MTE2_MTE1>(qev[qs]);
                    // preload first chunk of this quarter
                    {
                        const int p0 = (q * 8) / 2;
                        const int qb0 = (q * 8) & 1;
                        LocalTensor<F8> bpan0 = (p0 < 11)
                            ? l1All[331776 + p0 * 16384]
                            : l1All[(p0 - 11) * 16384];
                        LoadL1ToL0A(l0a[0], l1Aq[qs], 128, dmActual, dmAlign * 0);
                        LoadL1ToL0B(l0b[0], bpan0, 128, 64,
                                    64 * (qb0 * 128));
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
                    }
                    for (int cc = 0; cc < 8; ++cc) {
                        const int l0s = cc & 1;
                        WaitFlag<HardEvent::MTE1_M>(l0s ? EVENT_ID3 : EVENT_ID2);
                        MmadParams mp;
                        mp.m = dmActual; mp.n = 64; mp.k = 128;
                        mp.cmatrixInitVal = (q == 0 && cc == 0);
                        mp.cmatrixSource = false; mp.disableGemv = true;
                        mp.unitFlag = 0;
                        Mmad(l0c, l0a[l0s], l0b[l0s], mp);
                        SetFlag<HardEvent::M_S>(l0s ? EVENT_ID1 : EVENT_ID0);
                        if (cc >= 1) {
                            WaitFlag<HardEvent::M_S>(l0s ? EVENT_ID0 : EVENT_ID1);
                        }
                        if (cc + 1 < 8) {
                            const int nc = q * 8 + cc + 1;
                            const int p = nc / 2;
                            const int qb = nc & 1;
                            const int nls = nc & 1;
                            LocalTensor<F8> bpan = (p < 11)
                                ? l1All[331776 + p * 16384]
                                : l1All[(p - 11) * 16384];
                            LoadL1ToL0A(l0a[nls], l1Aq[qs], 128, dmActual,
                                         dmAlign * ((cc + 1) * 128));
                            LoadL1ToL0B(l0b[nls], bpan, 128, 64,
                                        64 * (qb * 128));
                            SetFlag<HardEvent::MTE1_M>(nls ? EVENT_ID3 : EVENT_ID2);
                        }
                    }
                    WaitFlag<HardEvent::M_S>(EVENT_ID1);
                    if (q + 2 < 4) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                        LoadND2NZ(l1Aq[qs], gDA + (q + 2) * 1024, dmActual, 1024, 4096);
                        SetFlag<HardEvent::MTE2_MTE1>(qev[qs]);
                    }
                }
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                FixpipeParamsC310<CO2Layout::ROW_MAJOR> dfp;
                dfp.nSize = 64; dfp.mSize = dmActual;
                dfp.srcStride = ((dmActual + 15) >> 4 << 4);
                dfp.dstStride = 1024;
                dfp.quantPre = QuantMode_t::VQF322BF16_PRE;
                dfp.reluEn = false; dfp.unitFlag = 0; dfp.dualDstCtl = 0;
                dfp.params.ndNum = 1; dfp.params.srcNdStride = 0; dfp.params.dstNdStride = 0;
                Fixpipe<bfloat16_t, float, kCfgRow>(gDOut, l0c, l1Sdown, dfp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
    if ASCEND_IS_AIV {
        using namespace AscendC::Reg;
        using namespace r36;
        const int lane = GetSubBlockIdx();
        const int laneOff = lane ? kLane1 : 0;
        GlobalTensor<F8> gOut;
        gOut.SetGlobalBuffer((__gm__ F8*)out);
        TPipe pipe;
        if (do_adarms) {
            adarms_fused::Ub au;
            adarms_fused::InitUb(pipe, au);
            adarms_fused::RunRows(au, pipe, proj, residual, gate_style, norm_style,
                hidden_out, a, 50, (uint32_t)(block * 2 + lane), (uint32_t)(blocks * 2), eps);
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
        for (int mt = 0; mt < kMTiles; ++mt) {
            const int rowBase = mt * kTM;
            const int mActual = (kM - rowBase < kTM) ? (kM - rowBase) : kTM;
            const int half = (mActual + 1) / 2;
            const int rowStart = lane == 0 ? 0 : half;
            const int rowCount = lane == 0 ? half : (mActual - half);
            for (int t = 0; t < nCount; ++t) {
                const int nIdx = nStart + t;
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
                                Cast<float, bfloat16_t, r36::castBf16ToF32>(xf, x16, p);
                                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(y16, slotp + rowbase + kTNout + off);
                                Cast<float, bfloat16_t, r36::castBf16ToF32>(yg, y16, p);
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
                                Cast<fp8_e4m3fn_t, float, r36::castF32ToFp8>(f8, xf, p);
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
        }
        PipeBarrier<PIPE_ALL>();
        if (do_down) { SyncAll<false>(); }
    }
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_expert_gateup_geglu(
    void* stream, void* a, void* w, void* scale, void* ws, void* out, uint32_t blocks) {
    expert_gateup_geglu<<<blocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)ws, (GM_ADDR)out, blocks,
        (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr,
        (GM_ADDR)nullptr, 0.0f, 0u,
        (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr, 0u);
    return 0;
}
extern "C" int launch_expert_gateup_geglu_adarms(
    void* stream, void* a, void* w, void* scale, void* ws, void* out, uint32_t blocks,
    void* proj, void* residual, void* gate_style, void* norm_style,
    void* hidden_out, float eps) {
    expert_gateup_geglu<<<blocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)ws, (GM_ADDR)out, blocks,
        (GM_ADDR)proj, (GM_ADDR)residual, (GM_ADDR)gate_style, (GM_ADDR)norm_style,
        (GM_ADDR)hidden_out, eps, 1u,
        (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr, 0u);
    return 0;
}
extern "C" int launch_expert_gateup_down_adarms(
    void* stream, void* a, void* w, void* scale, void* ws, void* out, uint32_t blocks,
    void* proj, void* residual, void* gate_style, void* norm_style,
    void* hidden_out, float eps, void* down_w, void* down_scale, void* down_out) {
    expert_gateup_geglu<<<blocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)ws, (GM_ADDR)out, blocks,
        (GM_ADDR)proj, (GM_ADDR)residual, (GM_ADDR)gate_style, (GM_ADDR)norm_style,
        (GM_ADDR)hidden_out, eps, 1u,
        (GM_ADDR)down_w, (GM_ADDR)down_scale, (GM_ADDR)down_out, 1u);
    return 0;
}
#endif
#ifdef ISSUE_LOAD_CC
#undef ISSUE_LOAD_CC
#endif

