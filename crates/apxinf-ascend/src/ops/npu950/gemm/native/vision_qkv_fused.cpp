#include <cstdlib>
#include "kernel_operator.h"
#include "add_layer_norm_cast.h"
using namespace AscendC;
using F8 = fp8_e4m3fn_t;
constexpr FixpipeConfig kCfgRow = {CO2Layout::ROW_MAJOR, false};

namespace {
constexpr int kM = 768;
constexpr int kK = 1152;
constexpr int kN = 3456;
constexpr int kTM = 256;
constexpr int kTN = 128;
constexpr int kKp = 384;
constexpr int kBaseK = 128;
constexpr int kBlocks = 28;
constexpr int kNTiles = kN / kTN;              // 27
constexpr int kMTiles = kM / kTM;              // 3
constexpr int kTotalTiles = kMTiles * kNTiles; // 81
constexpr int kTilesPerProj = 9;               // 1152 / 128

__aicore__ inline void LoadND2NZ(LocalTensor<F8>& dst, __gm__ F8* src, int rows, int cols, int strideCols) {
    GlobalTensor<F8> g; g.SetGlobalBuffer(src);
    Nd2NzParams p;
    p.ndNum = 1; p.nValue = rows; p.dValue = cols; p.srcDValue = strideCols;
    p.srcNdMatrixStride = 0;
    p.dstNzC0Stride = ((rows + 31) >> 5 << 5);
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
    constexpr int base = kTotalTiles / kBlocks; // 2
    constexpr int rem = kTotalTiles % kBlocks;  // 25
    tileCount = base + (block < rem ? 1 : 0);
    tileStart = block * base + (block < rem ? block : rem);
}
} // namespace

#define ISSUE_LOAD_CC(CC, LOCAL) do { \
    const int _c = (CC); \
    const int _lp = _c / chunksPerPanel; \
    const int _inP = _c % chunksPerPanel; \
    const int _g = (LOCAL) * panels + _lp; \
    const int _slot = _g & 3; \
    const int _l0s = _c & 1; \
    if (_inP == 0) { \
        WaitFlag<HardEvent::MTE2_MTE1>(readyEv[_slot]); \
    } \
    LoadL1ToL0A(l0a[_l0s], l1A, kBaseK, mActual, (uint32_t)(mAlign * (_c * kBaseK))); \
    LoadL1ToL0B(l0b[_l0s], l1B[_slot], kBaseK, kTN, \
                ((kTN + 31) >> 5 << 5) * (_inP * kBaseK)); \
    if (_c == 0) { \
        LocalTensor<float> _biasSrc = l1Bias[(LOCAL) * kTN]; \
        DataCopy(biasBt, _biasSrc, {1, (uint16_t)(kTN * sizeof(float) / 32), 0, 0}); \
    } \
    SetFlag<HardEvent::MTE1_M>(_l0s ? EVENT_ID3 : EVENT_ID2); \
    if (_inP == chunksPerPanel - 1) { \
        if (loadNext < totalPanels) { \
            const event_t _fe = freeEv[_slot]; \
            SetFlag<HardEvent::MTE1_MTE2>(_fe); \
            WaitFlag<HardEvent::MTE1_MTE2>(_fe); \
            const int _nl = loadNext; \
            const int _nslot = _nl & 3; \
            const int _ntile = _nl / panels; \
            const int _np = _nl % panels; \
            const int _nnIdx = nTileStart + _ntile; \
            LoadND2NZ(l1B[_nslot], \
                      gW + (int64_t)_nnIdx * kTN * kK + (int64_t)_np * kKp, \
                      kTN, kKp, kK); \
            SetFlag<HardEvent::MTE2_MTE1>(readyEv[_nslot]); \
            ++loadNext; \
        } \
    } \
} while (0)

extern "C" __global__ __aicore__ void vision_qkv_fused(
    GM_ADDR a, GM_ADDR w, GM_ADDR scale, GM_ADDR bias,
    GM_ADDR qout, GM_ADDR kout, GM_ADDR vout,
    GM_ADDR proj, GM_ADDR residual, GM_ADDR proj_bias,
    GM_ADDR norm_gamma, GM_ADDR norm_beta, GM_ADDR hidden_out,
    float norm_eps, uint32_t do_norm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int block = GetBlockIdx() / GetTaskRation();
    int tileStart, tileCount;
    TileRangeAll(block, tileStart, tileCount);
    if ASCEND_IS_AIV {
        if (do_norm) {
            TPipe npipe;
            vln_fused::RunRows(npipe, proj, residual, proj_bias, norm_gamma, norm_beta,
                hidden_out, a, 768u, (uint32_t)(block * 2 + GetSubBlockIdx()),
                (uint32_t)(kBlocks * 2), norm_eps);
            SyncAll<false>();
        }
        PipeBarrier<PIPE_ALL>();
    }
    if ASCEND_IS_AIC {
    TPipe pipe;
    TBuf<TPosition::A1> l1buf; pipe.InitBuffer(l1buf, 512 * 1024);
    auto l1u = l1buf.Get<uint8_t>();
    LocalTensor<F8> l1All = l1u.ReinterpretCast<F8>();
    LocalTensor<F8> l1A = l1All[0];            // full [256,1152] NZ = 294912 B
    LocalTensor<F8> l1B[4] = {l1All[294912], l1All[344064],
                              l1All[393216], l1All[442368]}; // 128x384 each
    LocalTensor<uint64_t> l1S = l1u[491520].ReinterpretCast<uint64_t>();
    LocalTensor<float> l1Bias = l1u[494592].ReinterpretCast<float>();
    TBuf<TPosition::A2> abuf; TBuf<TPosition::B2> bbuf; TBuf<TPosition::CO1> cbuf;
    pipe.InitBuffer(abuf, 65536);
    pipe.InitBuffer(bbuf, 65536);
    pipe.InitBuffer(cbuf, 262144);
    LocalTensor<F8> l0aAll = abuf.Get<uint8_t>().ReinterpretCast<F8>();
    LocalTensor<F8> l0bAll = bbuf.Get<uint8_t>().ReinterpretCast<F8>();
    LocalTensor<F8> l0a[2] = {l0aAll[0], l0aAll[32768]};
    LocalTensor<F8> l0b[2] = {l0bAll[0], l0bAll[16384]};
    auto l0c = cbuf.Get<float>();
    LocalTensor<float> biasBt(TPosition::C2, 0, 4096);
    GlobalTensor<uint64_t> gScale; gScale.SetGlobalBuffer((__gm__ uint64_t*)scale);
    GlobalTensor<float> gBias; gBias.SetGlobalBuffer((__gm__ float*)bias);
    for (int t = 0; t < tileCount; ++t) {
        const int tileIdx = tileStart + t;
        const int nIdx = tileIdx % kNTiles;
        DataCopyParams sp{1, (uint16_t)(kTN * 8 / 32), 0, 0};
        DataCopy(l1S[t * kTN], gScale[nIdx * kTN], sp);
        DataCopy(l1Bias[t * kTN], gBias[nIdx * kTN], kTN);
    }
    PipeBarrier<PIPE_ALL>();
    __gm__ F8* gA = (__gm__ F8*)a;
    __gm__ F8* gW = (__gm__ F8*)w;
    SetMMLayoutTransform(true);
    const int panels = kK / kKp;             // 3
    const int chunksPerPanel = kKp / kBaseK; // 3
    const int totalChunks = panels * chunksPerPanel; // 9
    const int mActual = kTM;
    const int mAlign = ((mActual + 31) >> 5 << 5);
    const int mt = tileStart / kNTiles;
    const int nTileStart = tileStart % kNTiles;
    const int totalTiles = tileCount;
    const int totalPanels = totalTiles * panels;
    const int preloadCount = totalPanels < 4 ? totalPanels : 4;
    int loadNext = preloadCount;
    const event_t readyEv[4] = {EVENT_ID4, EVENT_ID5, EVENT_ID6, EVENT_ID7};
    const event_t freeEv[4] = {EVENT_ID4, EVENT_ID5, EVENT_ID6, EVENT_ID7};
    if (do_norm) {
        for (int g = 0; g < preloadCount; ++g) {
            const int tt = g / panels;
            const int pp = g % panels;
            const int nIdxG = nTileStart + tt;
            LoadND2NZ(l1B[g & 3],
                      gW + (int64_t)nIdxG * kTN * kK + (int64_t)pp * kKp,
                      kTN, kKp, kK);
        }
        if (preloadCount > 3) {
            SetFlag<HardEvent::MTE2_MTE1>(readyEv[3]);
        }
        SyncAll<false>();
        for (int p = 0; p < panels; ++p) {
            LocalTensor<F8> aP = l1A[mAlign * p * kKp];
            LoadND2NZ(aP, gA + (int64_t)mt * kTM * kK + (int64_t)p * kKp,
                      mActual, kKp, kK);
            SetFlag<HardEvent::MTE2_MTE1>(readyEv[p]);
        }
    } else {
        for (int p = 0; p < panels; ++p) {
            LoadND2NZ(l1B[p],
                      gW + (int64_t)nTileStart * kTN * kK + (int64_t)p * kKp,
                      kTN, kKp, kK);
            LocalTensor<F8> aP = l1A[mAlign * p * kKp];
            LoadND2NZ(aP, gA + (int64_t)mt * kTM * kK + (int64_t)p * kKp,
                      mActual, kKp, kK);
            SetFlag<HardEvent::MTE2_MTE1>(readyEv[p]);
        }
        if (preloadCount > 3) {
            const int tt = 3 / panels;
            const int pp = 3 % panels;
            const int nIdxG = nTileStart + tt;
            LoadND2NZ(l1B[3],
                      gW + (int64_t)nIdxG * kTN * kK + (int64_t)pp * kKp,
                      kTN, kKp, kK);
            SetFlag<HardEvent::MTE2_MTE1>(readyEv[3]);
        }
    }
    for (int local = 0; local < tileCount; ++local) {
        const int tileIdx = tileStart + local;
        const int nIdx = tileIdx % kNTiles;
        if (local > 0) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); }
        ISSUE_LOAD_CC(0, local);
        for (int c = 0; c < totalChunks; ++c) {
            const int l0s = c & 1;
            WaitFlag<HardEvent::MTE1_M>(l0s ? EVENT_ID3 : EVENT_ID2);
            MmadParams mp;
            mp.m = mActual; mp.n = kTN; mp.k = kBaseK;
            mp.cmatrixSource = false; mp.disableGemv = true;
            mp.unitFlag = 0;
            if (c == 0) {
                mp.cmatrixSource = true;
                mp.cmatrixInitVal = false;
                Mmad(l0c, l0a[l0s], l0b[l0s], biasBt, mp);
            } else {
                mp.cmatrixSource = false;
                mp.cmatrixInitVal = false;
                Mmad(l0c, l0a[l0s], l0b[l0s], mp);
            }
            SetFlag<HardEvent::M_S>(l0s ? EVENT_ID1 : EVENT_ID0);
            if (c >= 1) {
                WaitFlag<HardEvent::M_S>(l0s ? EVENT_ID0 : EVENT_ID1);
            }
            if (c + 1 < totalChunks) {
                ISSUE_LOAD_CC(c + 1, local);
            }
        }
        WaitFlag<HardEvent::M_S>(((totalChunks - 1) & 1) ? EVENT_ID1 : EVENT_ID0);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        {
            const int seg = nIdx / kTilesPerProj;
            const int colBase = (nIdx % kTilesPerProj) * kTN;
            const int rowBase = mt * kTM;
            __gm__ bfloat16_t* dst = (__gm__ bfloat16_t*)(seg == 0 ? qout : (seg == 1 ? kout : vout));
            GlobalTensor<bfloat16_t> gDst;
            gDst.SetGlobalBuffer(dst + (int64_t)rowBase * kK + colBase);
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp;
            fp.nSize = kTN; fp.mSize = mActual;
            fp.srcStride = ((mActual + 15) >> 4 << 4);
            fp.dstStride = kK;
            fp.quantPre = QuantMode_t::VQF322BF16_PRE;
            fp.reluEn = false; fp.unitFlag = 0; fp.dualDstCtl = 0;
            fp.params.ndNum = 1;
            fp.params.srcNdStride = 0;
            fp.params.dstNdStride = 0;
            Fixpipe<bfloat16_t, float, kCfgRow>(gDst, l0c, l1S[local * kTN], fp);
            if (local + 1 < tileCount) { SetFlag<HardEvent::FIX_M>(EVENT_ID0); }
        }
    }
    PipeBarrier<PIPE_ALL>();
    }
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_vision_qkv_fused(
    void* stream, void* a, void* w, void* scale, void* bias,
    void* q, void* k, void* v) {
    vision_qkv_fused<<<kBlocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)bias,
        (GM_ADDR)q, (GM_ADDR)k, (GM_ADDR)v,
        (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr,
        (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr,
        0.0f, 0u);
    return 0;
}
extern "C" int launch_vision_qkv_fused_norm(
    void* stream, void* a, void* w, void* scale, void* bias,
    void* q, void* k, void* v,
    void* proj, void* residual, void* proj_bias,
    void* norm_gamma, void* norm_beta, void* hidden_out, float norm_eps) {
    vision_qkv_fused<<<kBlocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)bias,
        (GM_ADDR)q, (GM_ADDR)k, (GM_ADDR)v,
        (GM_ADDR)proj, (GM_ADDR)residual, (GM_ADDR)proj_bias,
        (GM_ADDR)norm_gamma, (GM_ADDR)norm_beta, (GM_ADDR)hidden_out,
        norm_eps, 1u);
    return 0;
}
#endif
#ifdef ISSUE_LOAD_CC
#undef ISSUE_LOAD_CC
#endif
