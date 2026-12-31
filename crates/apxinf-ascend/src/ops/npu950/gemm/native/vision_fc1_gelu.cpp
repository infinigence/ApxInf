#include <cstdlib>
#include "kernel_operator.h"
#include "add_layer_norm_cast.h"
using namespace AscendC;
using F8 = fp8_e4m3fn_t;
constexpr FixpipeConfig kCfgRow = {CO2Layout::ROW_MAJOR, false};
constexpr FixpipeConfig kCfgRowUB = {CO2Layout::ROW_MAJOR, true};

namespace vgelu {
using namespace AscendC::Reg;
constexpr CastTrait castBf16ToF32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castF32ToFp8 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr uint32_t kVL = 64;
struct Ub {
    TQue<QuePosition::VECIN, 2> xQ;
    TQue<QuePosition::VECOUT, 2> oQ;
    TBuf<TPosition::VECCALC> bb16, bf;
};
__aicore__ inline void InitUb(TPipe& pipe, Ub& u, int chunkRows) {
    constexpr int DEPTH = 2;
    pipe.InitBuffer(u.xQ, DEPTH, chunkRows * 256 * sizeof(bfloat16_t));
    pipe.InitBuffer(u.oQ, DEPTH, chunkRows * 256 * sizeof(F8));
    pipe.InitBuffer(u.bb16, 256 * sizeof(bfloat16_t));
    pipe.InitBuffer(u.bf, 256 * sizeof(float));
}
} // namespace vgelu

namespace {
constexpr int kM = 768;
constexpr int kK = 1152;
constexpr int kN = 4304;
constexpr int kTM = 256;
constexpr int kTN = 256;
constexpr int kKp = 384;
constexpr int kBaseK = 128;
constexpr int kBlocks = 28;
constexpr int kNTiles = (kN + kTN - 1) / kTN; // 17
constexpr int kMTiles = kM / kTM;             // 3
constexpr int kTotalTiles = kMTiles * kNTiles; // 51
constexpr uint32_t kReadyBase = 0;
constexpr uint32_t kReuseBase = 2;
constexpr uint32_t kLane1 = 16;
constexpr int kSlotElems = kTM * kTN; // 65536
constexpr int kChunkRows = 128;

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
// Each block stays inside one M tile so its full-K activation slice can stay
// resident in L1 across all of its N tiles.
__aicore__ inline void TileRangeAll(int block, int& mt, int& nTileStart, int& tileCount) {
    constexpr int kNTilesPerM = kNTiles; // 17
    int groupBase, groupBlocks;
    if (block < 9) { mt = 0; groupBase = 0; groupBlocks = 9; }
    else if (block < 18) { mt = 1; groupBase = 9; groupBlocks = 9; }
    else { mt = 2; groupBase = 18; groupBlocks = 10; }
    const int localBlock = block - groupBase;
    const int base = kNTilesPerM / groupBlocks;
    const int rem = kNTilesPerM % groupBlocks;
    tileCount = base + (localBlock < rem ? 1 : 0);
    nTileStart = localBlock * base + (localBlock < rem ? localBlock : rem);
}
__aicore__ inline int TileNActual(int nIdx) {
    int rem = kN - nIdx * kTN;
    return rem < kTN ? rem : kTN;
}
} // namespace

#define ISSUE_LOAD_CC(CC) do { \
    const int _c = (CC); \
    const int _p = _c / chunksPerPanel; \
    const int _inP = _c % chunksPerPanel; \
    const int _l1s = (_p + tileParity) & 1; \
    const int _l0s = _c & 1; \
    if (_inP == 0) { \
        WaitFlag<HardEvent::MTE2_MTE1>(_l1s ? EVENT_ID7 : EVENT_ID6); \
        if (_p + 1 < panels) { \
            const int _nxt = (_p + 1 + tileParity) & 1; \
            WaitFlag<HardEvent::MTE1_MTE2>(_nxt ? EVENT_ID5 : EVENT_ID4); \
            if (local == 0) { \
                LocalTensor<F8> _aNext = l1A[mAlign * (_p + 1) * kKp]; \
                LoadND2NZ(_aNext, gA + (int64_t)rowBase * kK + (_p + 1) * kKp, mActual, kKp, kK); \
            } \
            LoadND2NZ(l1B[_nxt], gW + (int64_t)nIdx * kTN * kK + (_p + 1) * kKp, nActual, kKp, kK); \
            SetFlag<HardEvent::MTE2_MTE1>(_nxt ? EVENT_ID7 : EVENT_ID6); \
        } \
    } \
    LoadL1ToL0A(l0a[_l0s], l1A, kBaseK, mActual, mAlign * (_c * kBaseK)); \
    LoadL1ToL0B(l0b[_l0s], l1B[_l1s], kBaseK, nActual, ((nActual + 31) >> 5 << 5) * (_inP * kBaseK)); \
    SetFlag<HardEvent::MTE1_M>(_l0s ? EVENT_ID3 : EVENT_ID2); \
    if (_inP == chunksPerPanel - 1) { \
        SetFlag<HardEvent::MTE1_MTE2>(_l1s ? EVENT_ID5 : EVENT_ID4); \
    } \
} while (0)

extern "C" __global__ __aicore__ void vision_fc1_gelu(
    GM_ADDR a, GM_ADDR w, GM_ADDR scale, GM_ADDR ws, GM_ADDR bias, GM_ADDR out,
    GM_ADDR proj, GM_ADDR residual, GM_ADDR out_bias, GM_ADDR norm_gamma,
    GM_ADDR norm_beta, GM_ADDR hidden_out, float norm_eps, uint32_t do_norm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int block = GetBlockIdx() / GetTaskRation();
    int mt, nTileStart, tileCount;
    TileRangeAll(block, mt, nTileStart, tileCount);
    GlobalTensor<bfloat16_t> gSlot0, gSlot1;
    gSlot0.SetGlobalBuffer((__gm__ bfloat16_t*)ws + (block * 2 + 0) * kSlotElems);
    gSlot1.SetGlobalBuffer((__gm__ bfloat16_t*)ws + (block * 2 + 1) * kSlotElems);

    if ASCEND_IS_AIC {
        TPipe pipe;
        TBuf<TPosition::A1> l1buf; pipe.InitBuffer(l1buf, 512 * 1024);
        auto l1u = l1buf.Get<uint8_t>();
        LocalTensor<F8> l1All = l1u.ReinterpretCast<F8>();
        LocalTensor<F8> l1A = l1All[0]; // full [256,1152] NZ = 294912 B
        LocalTensor<F8> l1B[2] = {l1All[294912], l1All[393216]};
        LocalTensor<uint64_t> l1S = l1u[491520].ReinterpretCast<uint64_t>();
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
            const int nIdx = nTileStart + t;
            const int nActual = TileNActual(nIdx);
            DataCopyParams sp{1, (uint16_t)(nActual * 8 / 32), 0, 0};
            DataCopy(l1S[t * kTN], gScale[nIdx * kTN], sp);
        }
        PipeBarrier<PIPE_ALL>();
        __gm__ F8* gA = (__gm__ F8*)a;
        __gm__ F8* gW = (__gm__ F8*)w;
        GlobalTensor<bfloat16_t> gWsSlot[2] = {gSlot0, gSlot1};
        SetMMLayoutTransform(true);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        int count = 0;
        const int panels = kK / kKp;
        const int chunksPerPanel = kKp / kBaseK;
        const int totalChunks = panels * chunksPerPanel;
        {
            const int nIdx0 = nTileStart;
            const int rowBase0 = mt * kTM;
            const int nActual0 = TileNActual(nIdx0);
            if (do_norm) {
                LoadND2NZ(l1B[0], gW + (int64_t)nIdx0 * kTN * kK, nActual0, kKp, kK);
                SyncAll<false>();
                LoadND2NZ(l1A, gA + (int64_t)rowBase0 * kK, kTM, kKp, kK);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
            } else {
                LoadND2NZ(l1A, gA + (int64_t)rowBase0 * kK, kTM, kKp, kK);
                LoadND2NZ(l1B[0], gW + (int64_t)nIdx0 * kTN * kK, nActual0, kKp, kK);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
            }
        }
        for (int local = 0; local < tileCount; ++local) {
            const int rowBase = mt * kTM;
            const int mActual = kTM;
            const int mAlign = ((mActual + 31) >> 5 << 5);
            const int nIdx = nTileStart + local;
            const int nActual = TileNActual(nIdx);
            const int slot = count & 1;
            const int tileParity = local & 1;
            if (local > 0) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            }
            ISSUE_LOAD_CC(0);
            for (int c = 0; c < totalChunks; ++c) {
                const int l0s = c & 1;
                WaitFlag<HardEvent::MTE1_M>(l0s ? EVENT_ID3 : EVENT_ID2);
                MmadParams mp;
                mp.m = mActual; mp.n = nActual; mp.k = kBaseK;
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
                    if (c + 1 == 2 * chunksPerPanel - 1 && local + 1 < tileCount) {
                        const int nnIdx = nTileStart + local + 1;
                        const int nnActual = TileNActual(nnIdx);
                        const int nslot = (local + 1) & 1;
                        WaitFlag<HardEvent::MTE1_MTE2>(nslot ? EVENT_ID5 : EVENT_ID4);
                        LoadND2NZ(l1B[nslot], gW + (int64_t)nnIdx * kTN * kK, nnActual, kKp, kK);
                        SetFlag<HardEvent::MTE2_MTE1>(nslot ? EVENT_ID7 : EVENT_ID6);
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
            // Direct L0C -> UB: split the 256 output rows across the two AIV
            // lanes so the BF16 tile never round-trips through GM workspace.
            LocalTensor<bfloat16_t> ubSlot(TPosition::VECIN,
                slot * (kTM / 2) * kTN * sizeof(bfloat16_t), (kTM / 2) * kTN);
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp;
            fp.nSize = nActual; fp.mSize = kTM / 2;
            fp.srcStride = ((mActual + 15) >> 4 << 4);
            fp.dstStride = kTN;
            fp.quantPre = QuantMode_t::VQF322BF16_PRE;
            fp.reluEn = false; fp.unitFlag = 0; fp.dualDstCtl = 0;
            fp.subBlockId = false;
            fp.params.ndNum = 1; fp.params.srcNdStride = 1; fp.params.dstNdStride = 1;
            LocalTensor<uint64_t> scaleSlice = l1S[local * kTN];
            Fixpipe<bfloat16_t, float, kCfgRowUB>(ubSlot, l0c, scaleSlice, fp);
            fp.subBlockId = true;
            LocalTensor<float> l0c2 = l0c[(kTM / 2) * 16];
            Fixpipe<bfloat16_t, float, kCfgRowUB>(ubSlot, l0c2, scaleSlice, fp);
            if (local + 1 < tileCount) {
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            }
            CrossCoreSetFlag<4, PIPE_FIX>(kReadyBase + slot);
            CrossCoreSetFlag<4, PIPE_FIX>(kReadyBase + slot + kLane1);
            ++count;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 0);
        CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 0 + kLane1);
        if (tileCount >= 2) {
            CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 1);
            CrossCoreWaitFlag<4, PIPE_FIX>(kReuseBase + 1 + kLane1);
        }
        PipeBarrier<PIPE_ALL>();
    }
    if ASCEND_IS_AIV {
        using namespace AscendC::Reg;
        using namespace vgelu;
        const int lane = GetSubBlockIdx();
        const int laneOff = lane ? kLane1 : 0;
        GlobalTensor<bfloat16_t> gBias;
        GlobalTensor<F8> gOut;
        gBias.SetGlobalBuffer((__gm__ bfloat16_t*)bias);
        gOut.SetGlobalBuffer((__gm__ F8*)out);
        if (do_norm) {
            TPipe npipe;
            vln_fused::RunRows(npipe, proj, residual, out_bias, norm_gamma, norm_beta,
                hidden_out, a, 768u, (uint32_t)(block * 2 + lane),
                (uint32_t)(kBlocks * 2), norm_eps);
            SyncAll<false>();
        }
        constexpr int kSlotBytes = (kTM / 2) * kTN * sizeof(bfloat16_t);
        constexpr int kOutBytes = (kTM / 2) * kTN * sizeof(F8);
        LocalTensor<bfloat16_t> ubSlot[2] = {
            LocalTensor<bfloat16_t>(TPosition::VECCALC, 0, (kTM / 2) * kTN),
            LocalTensor<bfloat16_t>(TPosition::VECCALC, kSlotBytes, (kTM / 2) * kTN)};
        LocalTensor<F8> ubOut[2] = {
            LocalTensor<F8>(TPosition::VECCALC, 2 * kSlotBytes, (kTM / 2) * kTN),
            LocalTensor<F8>(TPosition::VECCALC, 2 * kSlotBytes + kOutBytes, (kTM / 2) * kTN)};
        LocalTensor<bfloat16_t> lbias16(TPosition::VECCALC, 2 * kSlotBytes + 2 * kOutBytes, kTN);
        LocalTensor<float> lbiasf(TPosition::VECCALC, 2 * kSlotBytes + 2 * kOutBytes + kTN * sizeof(bfloat16_t), kTN);
        __local_mem__ bfloat16_t* bp16 = (__local_mem__ bfloat16_t*)lbias16.GetPhyAddr();
        __local_mem__ float* bfp = (__local_mem__ float*)lbiasf.GetPhyAddr();
        int count = 0;
        for (int local = 0; local < tileCount; ++local) {
            const int nIdx = nTileStart + local;
            const int nActual = TileNActual(nIdx);
            const int rowBase = mt * kTM;
            const int half = kTM / 2;
            const int rowStart = lane == 0 ? 0 : half;
            const int rowCount = half;
            const int slot = count & 1;
            DataCopy(lbias16, gBias[nIdx * kTN], kTN);
            PipeBarrier<PIPE_ALL>();
            {
                const uint16_t nCh = (uint16_t)((kTN + kVL - 1) / kVL);
                uint32_t sreg = (uint32_t)nActual;
                __VEC_SCOPE__ {
                    RegTensor<bfloat16_t> b16;
                    RegTensor<float> f;
                    MaskReg p;
                    for (uint16_t i = 0; i < nCh; ++i) {
                        uint32_t off = (uint32_t)i * kVL;
                        p = UpdateMask<float>(sreg);
                        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b16, bp16 + off);
                        Cast<float, bfloat16_t, castBf16ToF32>(f, b16, p);
                        DataCopy<float, StoreDist::DIST_NORM_B32>(bfp + off, f, p);
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            CrossCoreWaitFlag<4, PIPE_V>(kReadyBase + slot + laneOff);
            auto xslot = ubSlot[slot];
            auto oslot = ubOut[slot];
            __local_mem__ bfloat16_t* xp = (__local_mem__ bfloat16_t*)xslot.GetPhyAddr();
            __local_mem__ fp8_e4m3fn_t* op = (__local_mem__ fp8_e4m3fn_t*)oslot.GetPhyAddr();
            for (int rc = 0; rc < rowCount; rc += kChunkRows) {
                const int nr = (rowCount - rc < kChunkRows) ? (rowCount - rc) : kChunkRows;
                if (nActual == kTN) {
                    // Full-width tile: rows are contiguous (stride kTN) so process
                    // the whole 64-row chunk flat, cycling the 256-wide bias.
                    const uint16_t nch = (uint16_t)(nr * kTN / kVL);
                    __VEC_SCOPE__ {
                        RegTensor<bfloat16_t> x16;
                        RegTensor<float> xf, bfv, g, h;
                        RegTensor<fp8_e4m3fn_t> f8;
                        MaskReg p = CreateMask<float>();
                        for (uint16_t i = 0; i < nch; ++i) {
                            uint32_t off = (uint32_t)i * kVL;
                            uint32_t boff = off & (uint32_t)(kTN - 1);
                            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x16, xp + (rc * kTN) + off);
                            Cast<float, bfloat16_t, castBf16ToF32>(xf, x16, p);
                            DataCopy<float, LoadDist::DIST_NORM>(bfv, bfp + boff);
                            Add(g, xf, bfv, p);
                            Mul(h, g, g, p);
                            Mul(h, h, g, p);
                            Muls(h, h, 0.044715f, p);
                            Add(h, h, g, p);
                            Muls(h, h, -1.5957691216057308f, p);
                            Exp(h, h, p);
                            Adds(h, h, 1.0f, p);
                            Div(g, g, h, p);
                            Mins(g, g, 448.0f, p);
                            Maxs(g, g, -448.0f, p);
                            Cast<fp8_e4m3fn_t, float, castF32ToFp8>(f8, g, p);
                            DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(op + (rc * kTN) + off, f8, p);
                        }
                    }
                } else {
                    __VEC_SCOPE__ {
                        RegTensor<bfloat16_t> x16;
                        RegTensor<float> xf, bfv, g, h;
                        RegTensor<fp8_e4m3fn_t> f8;
                        MaskReg p;
                        const uint16_t nCh = (uint16_t)((nActual + kVL - 1) / kVL);
                        for (uint16_t r = 0; r < (uint16_t)nr; ++r) {
                            uint32_t sreg = (uint32_t)nActual;
                            uint32_t xrow = (uint32_t)(rc + r) * kTN;
                            uint32_t orow = xrow;
                            for (uint16_t i = 0; i < nCh; ++i) {
                                uint32_t off = (uint32_t)i * kVL;
                                p = UpdateMask<float>(sreg);
                                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x16, xp + xrow + off);
                                Cast<float, bfloat16_t, castBf16ToF32>(xf, x16, p);
                                DataCopy<float, LoadDist::DIST_NORM>(bfv, bfp + off);
                                Add(g, xf, bfv, p);
                                Mul(h, g, g, p);
                                Mul(h, h, g, p);
                                Muls(h, h, 0.044715f, p);
                                Add(h, h, g, p);
                                Muls(h, h, -1.5957691216057308f, p);
                                Exp(h, h, p);
                                Adds(h, h, 1.0f, p);
                                Div(g, g, h, p);
                                Mins(g, g, 448.0f, p);
                                Maxs(g, g, -448.0f, p);
                                Cast<fp8_e4m3fn_t, float, castF32ToFp8>(f8, g, p);
                                DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(op + orow + off, f8, p);
                            }
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>();
                if (nActual == kTN) {
                    DataCopyExtParams oParams{(uint16_t)nr, (uint32_t)kTN, 0,
                                              (int64_t)(kN - kTN), 0};
                    DataCopyPad(gOut[(rowBase + rowStart + rc) * kN + nIdx * kTN],
                                oslot[rc * kTN], oParams);
                } else {
                    DataCopyExtParams oParams{1, (uint32_t)nActual, 0, 0, 0};
                    for (int rr = 0; rr < nr; ++rr) {
                        DataCopyPad(gOut[(rowBase + rowStart + rc + rr) * kN + nIdx * kTN],
                                    oslot[(rc + rr) * kTN], oParams);
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }
            CrossCoreSetFlag<4, PIPE_MTE3>(kReuseBase + slot + laneOff);
            ++count;
        }
        PipeBarrier<PIPE_ALL>();
    }
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_vision_fc1_gelu(
    void* stream, void* a, void* w, void* scale, void* ws, void* bias, void* out) {
    vision_fc1_gelu<<<kBlocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)ws, (GM_ADDR)bias, (GM_ADDR)out,
        (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr, (GM_ADDR)nullptr,
        (GM_ADDR)nullptr, (GM_ADDR)nullptr, 0.0f, 0u);
    return 0;
}
extern "C" int launch_vision_fc1_gelu_norm(
    void* stream, void* a, void* w, void* scale, void* ws, void* bias, void* out,
    void* proj, void* residual, void* out_bias, void* norm_gamma, void* norm_beta,
    void* hidden_out, float norm_eps) {
    vision_fc1_gelu<<<kBlocks, nullptr, stream>>>(
        (GM_ADDR)a, (GM_ADDR)w, (GM_ADDR)scale, (GM_ADDR)ws, (GM_ADDR)bias, (GM_ADDR)out,
        (GM_ADDR)proj, (GM_ADDR)residual, (GM_ADDR)out_bias, (GM_ADDR)norm_gamma,
        (GM_ADDR)norm_beta, (GM_ADDR)hidden_out, norm_eps, 1u);
    return 0;
}
#endif
#ifdef ISSUE_LOAD_CC
#undef ISSUE_LOAD_CC
#endif
