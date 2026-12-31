#include <cstdlib>
#include "kernel_operator.h"
#include "adarms_fused.h"
using namespace AscendC;
using F8 = fp8_e4m3fn_t;
constexpr FixpipeConfig kCfgRow = {CO2Layout::ROW_MAJOR, false};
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
constexpr int kH = 1280;      // dummy: kNTiles = 2560/256 = 10
constexpr int kTM = 256;
constexpr int kTNout = 128;    // paired tiles use 256 weight rows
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
// full-tile L1 buffer (256 KB), so the cube can overlap the transfer with the
// AIV AdaRMS prologue and reuse the installation for every K chunk.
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

extern "C" __global__ __aicore__ void expert_qkv_rope(
    GM_ADDR a, GM_ADDR w, GM_ADDR scale, GM_ADDR ws,
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR cos, GM_ADDR sin, uint32_t blocks,
    GM_ADDR proj, GM_ADDR residual, GM_ADDR gate_style, GM_ADDR norm_style,
    GM_ADDR hidden_out, float eps, uint32_t do_adarms) {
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
        SetMMLayoutTransform(true);
        __gm__ F8* gA = (__gm__ F8*)a;
        __gm__ F8* gW = (__gm__ F8*)w;
        GlobalTensor<bfloat16_t> gWsSlot[2] = {gSlot0, gSlot1};
        int count = 0;
        const int totalChunks = kK / kBaseK;
        const int totalTiles = kMTiles * nCount;
        const int mActual = kM;
        const int mAlign = ((mActual + 31) >> 5 << 5);
        // Preload the first two packed weight panels before the AdaRMS
        // prologue barrier; the activation loads as soon as the barrier
        // releases and the remaining panels stream behind the first chunks.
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
        for (int tileIdx = 0; tileIdx < totalTiles; ++tileIdx) {
            const int mt = tileIdx / nCount;
            const int t = tileIdx % nCount;
            const int rowBase = mt * kTM;
            const int mActualTile = (kM - rowBase < kTM) ? (kM - rowBase) : kTM;
            const int mAlignTile = ((mActualTile + 31) >> 5 << 5);
            const int nIdx = nStart + t;
            const int slot = count & 1;
            if (tileIdx == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
            } else {
                PipeBarrier<PIPE_ALL>();
                for (int p = 0; p < 4; ++p) {
                    LoadContigF8(l1B[p], gW + (int64_t)(nIdx * kTN) * kK
                                             + (int64_t)p * (kTN * kKp));
                    SetFlag<HardEvent::MTE2_MTE1>(
                        p == 0 ? EVENT_ID0 : p == 1 ? EVENT_ID1
                        : p == 2 ? EVENT_ID2 : EVENT_ID3);
                }
                LoadAFull(l1Afull, gA + (int64_t)rowBase * kK, mActualTile, mAlignTile);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LoadL1ToL0A(l0a[0], l1Afull, kBaseK, mActualTile, mAlignTile * 0);
            LoadL1ToL0B(l0b[0], l1B[0], kBaseK, kTN, kTN * 0);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
            for (int c = 0; c < totalChunks; ++c) {
                const int l0s = c & 1;
                WaitFlag<HardEvent::MTE1_M>(l0s ? EVENT_ID3 : EVENT_ID2);
                MmadParams mp;
                mp.m = mActualTile; mp.n = kTN; mp.k = kBaseK;
                mp.cmatrixInitVal = (c == 0);
                mp.cmatrixSource = false; mp.disableGemv = true;
                mp.unitFlag = (c == totalChunks - 1) ? 0b11 : 0b10;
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
                            np == 1 ? EVENT_ID1 : np == 2 ? EVENT_ID2 : EVENT_ID3);
                    }
                    LoadL1ToL0A(l0a[nl0s], l1Afull, kBaseK, mActualTile,
                                mAlignTile * (nc * kBaseK));
                    LoadL1ToL0B(l0b[nl0s], l1B[np], kBaseK, kTN,
                                kTN * (nq * kBaseK));
                    SetFlag<HardEvent::MTE1_M>(nl0s ? EVENT_ID3 : EVENT_ID2);
                }
            }
            WaitFlag<HardEvent::M_S>(((totalChunks - 1) & 1) ? EVENT_ID1 : EVENT_ID0);
            if (count >= 2) {
                CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + slot);
                CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + slot + kLane1);
            }
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp;
            fp.nSize = kTN; fp.mSize = mActualTile;
            fp.srcStride = ((mActualTile + 15) >> 4 << 4);
            fp.dstStride = kTN;
            fp.quantPre = QuantMode_t::VQF322BF16_PRE;
            fp.reluEn = false; fp.unitFlag = 0b11; fp.dualDstCtl = 0;
            fp.params.ndNum = 1; fp.params.srcNdStride = 0; fp.params.dstNdStride = 0;
            Fixpipe<bfloat16_t, float, kCfgRow>(gWsSlot[slot], l0c, l1S[t * kTN], fp);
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
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        const int laneOff = lane ? kLane1 : 0;
        const int nIdx = block; // one output tile per block: 8 q heads, then k, then v
        GlobalTensor<bfloat16_t> gSlot[2] = {gSlot0, gSlot1};
        GlobalTensor<bfloat16_t> gQ, gK, gV, gCos, gSin;
        gQ.SetGlobalBuffer((__gm__ bfloat16_t*)q);
        gK.SetGlobalBuffer((__gm__ bfloat16_t*)k);
        gV.SetGlobalBuffer((__gm__ bfloat16_t*)v);
        gCos.SetGlobalBuffer((__gm__ bfloat16_t*)cos);
        gSin.SetGlobalBuffer((__gm__ bfloat16_t*)sin);
        TPipe pipe;
        if (do_adarms) {
            adarms_fused::Ub au;
            adarms_fused::InitUb(pipe, au);
            adarms_fused::RunRows(au, pipe, proj, residual, gate_style, norm_style,
                hidden_out, a, 50, (uint32_t)(block * 2 + lane), (uint32_t)(blocks * 2), eps);
            SyncAll<false>();
        }
        constexpr int kRowCount = kM / 2;          // 25 rows per lane
        constexpr int kHalf = 128;                 // head_dim / 2
        constexpr int kRowElems = kRowCount * kHalf; // 3200
        constexpr int kTileElems = kRowCount * kTN;  // 6400
        TBuf<TPosition::VECCALC> bx1, bx2, bc, bs, bo1, bo2;
        TBuf<TPosition::VECCALC> fx1, fx2, fc, fs, fa, fb;
        pipe.InitBuffer(bx1, kTileElems * sizeof(bfloat16_t));
        pipe.InitBuffer(bx2, kRowElems * sizeof(bfloat16_t));
        pipe.InitBuffer(bc, kRowElems * sizeof(bfloat16_t));
        pipe.InitBuffer(bs, kRowElems * sizeof(bfloat16_t));
        pipe.InitBuffer(bo1, kRowElems * sizeof(bfloat16_t));
        pipe.InitBuffer(bo2, kRowElems * sizeof(bfloat16_t));
        pipe.InitBuffer(fx1, kRowElems * sizeof(float));
        pipe.InitBuffer(fx2, kRowElems * sizeof(float));
        pipe.InitBuffer(fc, kRowElems * sizeof(float));
        pipe.InitBuffer(fs, kRowElems * sizeof(float));
        pipe.InitBuffer(fa, kRowElems * sizeof(float));
        pipe.InitBuffer(fb, kRowElems * sizeof(float));
        auto ux1 = bx1.Get<bfloat16_t>();
        auto ux2 = bx2.Get<bfloat16_t>();
        auto uc = bc.Get<bfloat16_t>();
        auto us = bs.Get<bfloat16_t>();
        auto uo1 = bo1.Get<bfloat16_t>();
        auto uo2 = bo2.Get<bfloat16_t>();
        auto vx1 = fx1.Get<float>();
        auto vx2 = fx2.Get<float>();
        auto vc = fc.Get<float>();
        auto vsn = fs.Get<float>();
        auto va = fa.Get<float>();
        auto vb = fb.Get<float>();
        const int rowStart = lane == 0 ? 0 : kRowCount;

        CrossCoreWaitFlag<4, PIPE_MTE2>(kReadyBase + laneOff);

        if (nIdx == 9) {
            // V: copy unrotated rows into the cache slice.
            LocalTensor<bfloat16_t> ubV = bx1.Get<bfloat16_t>();
            DataCopy(ubV, gSlot[0][rowStart * kTN], kTileElems);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gV[rowStart * 256], ubV, kTileElems);
            PipeBarrier<PIPE_ALL>();
        } else {
            // Gather x1/x2 halves of the 256-wide segment per row.
            DataCopyParams lp;
            lp.blockCount = (uint16_t)kRowCount;
            lp.blockLen = (uint16_t)(kHalf * 2 / 32);
            lp.srcStride = (uint16_t)((kTN - kHalf) * 2 / 32);
            lp.dstStride = 0;
            DataCopy(ux1, gSlot[0][rowStart * kTN], lp);
            DataCopy(ux2, gSlot[0][rowStart * kTN + kHalf], lp);
            DataCopy(uc, gCos[rowStart * 256], lp);
            DataCopy(us, gSin[rowStart * 256], lp);
            PipeBarrier<PIPE_ALL>();
            Cast(vx1, ux1, RoundMode::CAST_NONE, kRowElems);
            Cast(vx2, ux2, RoundMode::CAST_NONE, kRowElems);
            Cast(vc, uc, RoundMode::CAST_NONE, kRowElems);
            Cast(vsn, us, RoundMode::CAST_NONE, kRowElems);
            PipeBarrier<PIPE_V>();
            Mul(va, vx2, vsn, kRowElems);
            Mul(vb, vx1, vsn, kRowElems);
            Mul(vx1, vx1, vc, kRowElems);
            Sub(vx1, vx1, va, kRowElems);
            Mul(vx2, vx2, vc, kRowElems);
            Add(vx2, vx2, vb, kRowElems);
            PipeBarrier<PIPE_V>();
            Cast(uo1, vx1, RoundMode::CAST_RINT, kRowElems);
            Cast(uo2, vx2, RoundMode::CAST_RINT, kRowElems);
            PipeBarrier<PIPE_ALL>();
            if (nIdx < 8) {
                DataCopyParams op;
                op.blockCount = (uint16_t)kRowCount;
                op.blockLen = (uint16_t)(kHalf * 2 / 32);
                op.srcStride = 0;
                op.dstStride = (uint16_t)((2048 - kHalf) * 2 / 32);
                const int qBase = rowStart * 2048 + nIdx * 256;
                DataCopy(gQ[qBase], uo1, op);
                DataCopy(gQ[qBase + kHalf], uo2, op);
            } else {
                DataCopyParams op;
                op.blockCount = (uint16_t)kRowCount;
                op.blockLen = (uint16_t)(kHalf * 2 / 32);
                op.srcStride = 0;
                op.dstStride = (uint16_t)((256 - kHalf) * 2 / 32);
                const int kBase = rowStart * 256;
                DataCopy(gK[kBase], uo1, op);
                DataCopy(gK[kBase + kHalf], uo2, op);
            }
            PipeBarrier<PIPE_ALL>();
        }
        CrossCoreSetFlag<4, PIPE_MTE3>(kReuseBase + laneOff);
        PipeBarrier<PIPE_ALL>();
    }
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_expert_qkv_rope(
    void* stream, void* a, void* w, void* scale, void* ws,
    void* q, void* k, void* v, void* cos, void* sin, uint32_t blocks) {
    expert_qkv_rope<<<blocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)ws,
        (GM_ADDR)q, (GM_ADDR)k, (GM_ADDR)v, (GM_ADDR)cos, (GM_ADDR)sin, blocks,
        (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr,
        (GM_ADDR)nullptr, 0.0f, 0u);
    return 0;
}
extern "C" int launch_expert_qkv_rope_adarms(
    void* stream, void* a, void* w, void* scale, void* ws,
    void* q, void* k, void* v, void* cos, void* sin, uint32_t blocks,
    void* proj, void* residual, void* gate_style, void* norm_style,
    void* hidden_out, float eps) {
    expert_qkv_rope<<<blocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)ws,
        (GM_ADDR)q, (GM_ADDR)k, (GM_ADDR)v, (GM_ADDR)cos, (GM_ADDR)sin, blocks,
        (GM_ADDR)proj, (GM_ADDR)residual, (GM_ADDR)gate_style, (GM_ADDR)norm_style,
        (GM_ADDR)hidden_out, eps, 1u);
    return 0;
}
#endif
#ifdef ISSUE_LOAD_CC
#undef ISSUE_LOAD_CC
#endif
