// Elementwise fusions shared by the PI0.5 action expert.  Kept in the
// Catlass kernel library because that library is already built for
// Ascend950PR_9589 and dlopen'ed by the runtime.

#include "kernel_operator.h"
#include "mx_quant_regbase.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void pi05_geglu_small_output(
    GM_ADDR x, GM_ADDR out, uint32_t rows, uint32_t cols)
{
    // 2048 keeps rows*chunks a multiple of the 40 vector cores for the
    // [50,8192] action gate/up output (200 tasks -> exactly 5 waves).
    constexpr uint32_t tile = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ba, bb, bo, bf, bg, bh;
    pipe.InitBuffer(ba, tile * 2);
    pipe.InitBuffer(bb, tile * 2);
    pipe.InitBuffer(bo, tile * 2);
    pipe.InitBuffer(bf, tile * 4);
    pipe.InitBuffer(bg, tile * 4);
    pipe.InitBuffer(bh, tile * 4);
    auto a = ba.Get<bfloat16_t>();
    auto b = bb.Get<bfloat16_t>();
    auto o = bo.Get<bfloat16_t>();
    auto f = bf.Get<float>();
    auto g = bg.Get<float>();
    auto h = bh.Get<float>();
    GlobalTensor<bfloat16_t> gx, go;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    uint32_t chunks = cols / tile;
    for (uint32_t chunk = GetBlockIdx(); chunk < rows * chunks; chunk += GetBlockNum()) {
        uint32_t row = chunk / chunks;
        uint32_t col = (chunk % chunks) * tile;
        DataCopy(a, gx[row * 2 * cols + col], tile);
        DataCopy(b, gx[row * 2 * cols + cols + col], tile);
        PipeBarrier<PIPE_ALL>();
        Cast(f, a, RoundMode::CAST_NONE, tile);
        Cast(g, b, RoundMode::CAST_NONE, tile);
        PipeBarrier<PIPE_V>();
        Mul(h, g, g, tile);
        PipeBarrier<PIPE_V>();
        Muls(h, h, -0.071354814f, tile);
        PipeBarrier<PIPE_V>();
        Adds(h, h, -1.5957691216057308f, tile);
        PipeBarrier<PIPE_V>();
        Mul(h, h, g, tile);
        PipeBarrier<PIPE_V>();
        Exp(h, h, tile);
        PipeBarrier<PIPE_V>();
        Adds(h, h, 1.0f, tile);
        PipeBarrier<PIPE_V>();
        Div(g, g, h, tile);
        PipeBarrier<PIPE_V>();
        Mul(f, f, g, tile);
        PipeBarrier<PIPE_V>();
        Cast(o, f, RoundMode::CAST_RINT, tile);
        PipeBarrier<PIPE_ALL>();
        DataCopy(go[row * cols + col], o, tile);
        PipeBarrier<PIPE_ALL>();
    }
}

// Fused in-place residual add + RMS norm for the PI0.5 action expert
// ([50,1024] BF16).  x1 becomes rms_norm(x1 + x2, weight); x2 becomes the
// BF16 residual sum.
extern "C" __global__ __aicore__ void dit_add_rmsnorm(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR weight, uint32_t rows, uint32_t cols, float eps)
{
    constexpr uint32_t tile = 1024;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ba, bb, bw, bo, bf, bg, bh, br;
    pipe.InitBuffer(ba, tile * 4);
    pipe.InitBuffer(bb, tile * 4);
    pipe.InitBuffer(bw, tile * 4);
    pipe.InitBuffer(bo, tile * 4);
    pipe.InitBuffer(bf, tile * 8);
    pipe.InitBuffer(bg, tile * 8);
    pipe.InitBuffer(bh, tile * 8);
    pipe.InitBuffer(br, tile * 8);
    auto a = ba.Get<bfloat16_t>();
    auto b = bb.Get<bfloat16_t>();
    auto w = bw.Get<bfloat16_t>();
    auto o = bo.Get<bfloat16_t>();
    auto f = bf.Get<float>();
    auto g = bg.Get<float>();
    auto h = bh.Get<float>();
    auto r = br.Get<float>();
    GlobalTensor<bfloat16_t> gx1, gx2, gw, go;
    gx1.SetGlobalBuffer((__gm__ bfloat16_t*)x1);
    gx2.SetGlobalBuffer((__gm__ bfloat16_t*)x2);
    gw.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
    go.SetGlobalBuffer((__gm__ bfloat16_t*)x1);
    DataCopy(w[0], gw[0], tile);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(g, w, RoundMode::CAST_NONE, tile);
    SetFlag<HardEvent::MTE3_MTE2>(3);
    // One row per AIV task.  Ascend 950PR exposes two AIV subblocks per block
    // (GetBlockIdx is already flattened over them); the previous pair-based
    // distribution only used 25 of the 80 vector lanes.
    uint32_t lanes = GetBlockNum() * GetSubBlockNum();
    for (uint32_t row = GetBlockIdx(); row < rows; row += lanes) {
        uint32_t off = row * tile;
        // Previous iteration's output copy must finish before `o` is reused.
        WaitFlag<HardEvent::MTE3_MTE2>(3);
        DataCopy(a, gx1[off], tile);
        DataCopy(b, gx2[off], tile);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(f, a, RoundMode::CAST_NONE, tile);
        Cast(h, b, RoundMode::CAST_NONE, tile);
        Add(f, f, h, tile);
        // Residual is materialised as BF16 before it feeds the norm.
        Cast(o, f, RoundMode::CAST_RINT, tile);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopy(gx2[off], o, tile);
        SetFlag<HardEvent::MTE3_MTE2>(2);
        Mul(h, f, f, tile);
        ReduceSum(r, h, h, tile);
        SetFlag<HardEvent::V_S>(4);
        WaitFlag<HardEvent::V_S>(4);
        float inv = 1.0f / sqrt(r.GetValue(0) / tile + eps);
        SetFlag<HardEvent::S_V>(5);
        WaitFlag<HardEvent::S_V>(5);
        // The residual store reads `o`; wait before overwriting it.
        WaitFlag<HardEvent::MTE3_MTE2>(2);
        Muls(f, f, inv, tile);
        Mul(h, f, g, tile);
        Cast(o, h, RoundMode::CAST_RINT, tile);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopy(go[off], o, tile);
        SetFlag<HardEvent::MTE3_MTE2>(3);
    }
}

// Fused SplitQkv + RoPE for BF16 packed QKV ([rows, (q_heads + 2*kv_heads)*dim]).
// Writes q/k/v separately and rotates the first q_heads+kv_heads heads with the
// cached half-layout cos/sin tables.
extern "C" __global__ __aicore__ void dit_qkv_split_rope(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR offs, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    uint32_t rows, uint32_t qh, uint32_t kh, uint32_t dim)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> bx, bc, bs, bo, bf, bg, bh, bi, bj, bk, boff;
    pipe.InitBuffer(bx, 8192);
    pipe.InitBuffer(bc, 8192);
    pipe.InitBuffer(bs, 8192);
    pipe.InitBuffer(bo, 8192);
    pipe.InitBuffer(bf, 16384);
    pipe.InitBuffer(bg, 16384);
    pipe.InitBuffer(bh, 16384);
    pipe.InitBuffer(bi, 16384);
    pipe.InitBuffer(bj, 16384);
    pipe.InitBuffer(bk, 16384);
    pipe.InitBuffer(boff, 16384);
    auto lx = bx.Get<bfloat16_t>();
    auto lc = bc.Get<bfloat16_t>();
    auto ls = bs.Get<bfloat16_t>();
    auto lo = bo.Get<bfloat16_t>();
    auto f = bf.Get<float>();
    auto c = bg.Get<float>();
    auto s = bh.Get<float>();
    auto g = bi.Get<float>();
    auto swapped = bj.Get<float>();
    auto out = bk.Get<float>();
    auto offsets = boff.Get<uint32_t>();
    GlobalTensor<bfloat16_t> gx, gc, gs, gq, gk, gv;
    GlobalTensor<uint32_t> goffs;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    gc.SetGlobalBuffer((__gm__ bfloat16_t*)cos);
    gs.SetGlobalBuffer((__gm__ bfloat16_t*)sin);
    goffs.SetGlobalBuffer((__gm__ uint32_t*)offs);
    gq.SetGlobalBuffer((__gm__ bfloat16_t*)q);
    gk.SetGlobalBuffer((__gm__ bfloat16_t*)k);
    gv.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    uint32_t heads = qh + 2 * kh;
    uint32_t width = heads * dim;
    uint32_t rot_width = (qh + kh) * dim;
    uint32_t lanes = GetBlockNum() * GetSubBlockNum();
    // The butterfly offsets are identical for every row; upload them once.
    DataCopy(offsets, goffs, rot_width);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    SetFlag<HardEvent::MTE3_MTE2>(2);
    for (uint32_t row = GetBlockIdx(); row < rows; row += lanes) {
        WaitFlag<HardEvent::MTE3_MTE2>(2);
        DataCopy(lx, gx[row * width], width);
        // cos/sin are replicated per rotated head, so one vector multiply
        // replaces the previous per-head Mul loops.
        DataCopy(lc, gc[row * rot_width], rot_width);
        DataCopy(ls, gs[row * rot_width], rot_width);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(f, lx, RoundMode::CAST_NONE, width);
        Cast(c, lc, RoundMode::CAST_NONE, rot_width);
        Cast(s, ls, RoundMode::CAST_NONE, rot_width);
        // Butterfly half-rotation in three whole-row vector ops: gather the
        // partner half into a second vector instead of 2*(qh+kh) tiny slices.
        // sin carries a negated second half, so the butterfly is one add.
        Mul(g, f, s, rot_width);
        Gather(swapped, g, offsets, 0, rot_width);
        Mul(out, f, c, rot_width);
        Add(out, out, swapped, rot_width);
        // Pre-scale Q by 1/sqrt(head_dim) so the flattened action MQA
        // QK/softmax/PV lane can multiply without a separate scale op.
        Muls(out, out, 0.0625f, qh * dim);
        Cast(lo, out, RoundMode::CAST_RINT, rot_width);
        Cast(lo[rot_width], f[rot_width], RoundMode::CAST_RINT, kh * dim);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopy(gq[row * qh * dim], lo, qh * dim);
        DataCopy(gk[row * kh * dim], lo[qh * dim], kh * dim);
        DataCopy(gv[row * kh * dim], lo[(qh + kh) * dim], kh * dim);
        SetFlag<HardEvent::MTE3_MTE2>(2);
    }
}

// Fused Euler integration step: out = state + dt * velocity, BF16.
// Replaces the aclnnMuls + aclnnAdd pair (one launch instead of two).
extern "C" __global__ __aicore__ void dit_euler_update(
    GM_ADDR state, GM_ADDR vel, GM_ADDR out, uint32_t n, float dt)
{
    // 160 divides the [50,32] Euler state (1600 elements) into 10 aligned
    // chunks, i.e. one per vector lane.
    constexpr uint32_t tile = 160;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ba, bb, bo, bf, bg;
    pipe.InitBuffer(ba, tile * 2);
    pipe.InitBuffer(bb, tile * 2);
    pipe.InitBuffer(bo, tile * 2);
    pipe.InitBuffer(bf, tile * 4);
    pipe.InitBuffer(bg, tile * 4);
    auto a = ba.Get<bfloat16_t>();
    auto b = bb.Get<bfloat16_t>();
    auto o = bo.Get<bfloat16_t>();
    auto f = bf.Get<float>();
    auto g = bg.Get<float>();
    GlobalTensor<bfloat16_t> gs, gv, go;
    gs.SetGlobalBuffer((__gm__ bfloat16_t*)state);
    gv.SetGlobalBuffer((__gm__ bfloat16_t*)vel);
    go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    uint32_t chunks = n / tile;
    for (uint32_t chunk = GetBlockIdx(); chunk < chunks; chunk += GetBlockNum()) {
        uint32_t off = chunk * tile;
        DataCopy(a, gs[off], tile);
        DataCopy(b, gv[off], tile);
        PipeBarrier<PIPE_ALL>();
        Cast(f, a, RoundMode::CAST_NONE, tile);
        Cast(g, b, RoundMode::CAST_NONE, tile);
        PipeBarrier<PIPE_V>();
        Muls(g, g, dt, tile);
        PipeBarrier<PIPE_V>();
        Add(f, f, g, tile);
        PipeBarrier<PIPE_V>();
        Cast(o, f, RoundMode::CAST_RINT, tile);
        PipeBarrier<PIPE_ALL>();
        DataCopy(go[off], o, tile);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" int launch_euler_update(
    void* stream, void* state, void* vel, void* out, uint32_t n, float dt, uint32_t blocks)
{
    dit_euler_update<<<blocks, nullptr, stream>>>(
        (GM_ADDR)state, (GM_ADDR)vel, (GM_ADDR)out, n, dt);
    return 0;
}

extern "C" int launch_geglu(
    void* stream, void* x, void* out, uint32_t rows, uint32_t cols, uint32_t blocks)
{
    pi05_geglu_small_output<<<blocks, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)out, rows, cols);
    return 0;
}

extern "C" int launch_add_rmsnorm(
    void* stream, void* x1, void* x2, void* weight,
    uint32_t rows, uint32_t cols, float eps)
{
    dit_add_rmsnorm<<<40, nullptr, stream>>>(
        (GM_ADDR)x1, (GM_ADDR)x2, (GM_ADDR)weight, rows, cols, eps);
    return 0;
}

extern "C" int launch_qkv_split_rope(
    void* stream, void* x, void* cos, void* sin, void* offs, void* q, void* k, void* v,
    uint32_t rows, uint32_t qh, uint32_t kh, uint32_t dim)
{
    dit_qkv_split_rope<<<25, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)offs,
        (GM_ADDR)q, (GM_ADDR)k, (GM_ADDR)v,
        rows, qh, kh, dim);
    return 0;
}


__aicore__ inline void dq_trans_scale_rows_fast(
    __ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, uint16_t rows,
    uint32_t copyBytes, uint32_t srcStride, uint32_t dstStride)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    __VEC_SCOPE__
    {
        using namespace AscendC::Reg;
        MaskReg mask;
        for (uint16_t r = 0; r < rows; ++r) {
            uint32_t elemNum = copyBytes;
            mask = UpdateMask<uint8_t>(elemNum);
            RegTensor<uint8_t> vreg;
            UnalignReg u0;
            __ubuf__ uint8_t* rowSrc = src + r * srcStride;
            LoadUnAlignPre(u0, rowSrc);
            LoadUnAlign(vreg, u0, rowSrc);
            __ubuf__ uint8_t* rowDst = dst + r * dstStride;
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(rowDst, vreg, mask);
        }
    }
#endif
}

extern "C" __global__ __aicore__ void pi05_dynamic_mx_quant_fast(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows, uint32_t cols)
{
    constexpr uint32_t CHUNK = 8;
    constexpr int32_t DEPTH = 2;
    uint32_t padCols = ((cols + 255u) / 256u) * 256u;
    uint32_t rowCodeBytes = cols / 2;
    uint32_t rowScaleBytes = cols / 32;
    uint32_t codeRowStride = padCols / 2;
    uint32_t scaleRowStride = padCols / 32;
    uint32_t scaleDstStride = ((rowScaleBytes + 31u) / 32u) * 32u;
    uint32_t blockNum = GetBlockNum();
    uint32_t aivId = GetBlockIdx();
    uint32_t baseRows = rows / blockNum;
    uint32_t remRows = rows % blockNum;
    uint32_t rowStart = aivId * baseRows + (aivId < remRows ? aivId : remRows);
    uint32_t myRows = baseRows + (aivId < remRows ? 1u : 0u);
    if (myRows == 0u) return;
    uint32_t rowEnd = rowStart + myRows;
    TPipe pipe;
    TQue<QuePosition::VECIN, DEPTH> aQ;
    TQue<QuePosition::VECOUT, DEPTH> cQ, sQ;
    TBuf<TPosition::VECCALC> maxBuf, halfBuf, sbBuf;
    pipe.InitBuffer(aQ, DEPTH, CHUNK * padCols * sizeof(bfloat16_t));
    pipe.InitBuffer(cQ, DEPTH, CHUNK * codeRowStride);
    pipe.InitBuffer(sQ, DEPTH, CHUNK * scaleRowStride);
    pipe.InitBuffer(maxBuf, 2048);
    pipe.InitBuffer(halfBuf, 2048);
    pipe.InitBuffer(sbBuf, CHUNK * scaleDstStride);
    auto maxExp = maxBuf.Get<uint16_t>();
    auto halfScale = halfBuf.Get<uint16_t>();
    auto sb = sbBuf.Get<uint8_t>();
    GlobalTensor<bfloat16_t> gx;
    GlobalTensor<uint8_t> gc, gs;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    gc.SetGlobalBuffer((__gm__ uint8_t*)codes);
    gs.SetGlobalBuffer((__gm__ uint8_t*)scales);
#define DQ_ENQ(rowBase) do { \
        uint32_t _base = (rowBase); \
        uint32_t _nr = rowEnd - _base; if (_nr > CHUNK) _nr = CHUNK; \
        auto _ga = aQ.AllocTensor<bfloat16_t>(); \
        for (uint32_t _r = 0; _r < _nr; ++_r) { \
            uint32_t _srcOff = (_base + _r) * cols; \
            DataCopy(_ga[_r * padCols], gx[_srcOff], cols); \
        } \
        aQ.EnQue(_ga); \
    } while (0)
    DQ_ENQ(rowStart);
    for (uint32_t base = rowStart; base < rowEnd; base += CHUNK) {
        auto a = aQ.DeQue<bfloat16_t>();
        uint32_t ahead = base + CHUNK;
        if (ahead < rowEnd) DQ_ENQ(ahead);
        uint32_t nr = rowEnd - base; if (nr > CHUNK) nr = CHUNK;
        if (padCols > cols) {
            for (uint32_t r = 0; r < nr; ++r) {
                auto tail = a[r * padCols + cols].template ReinterpretCast<uint16_t>();
                Duplicate(tail, static_cast<uint16_t>(0), padCols - cols);
            }
            PipeBarrier<PIPE_V>();
        }
        uint32_t elems = nr * padCols;
        auto qc = cQ.AllocTensor<uint8_t>();
        auto sc = sQ.AllocTensor<uint8_t>();
        ApxMxQuant::MxQuantRowBF16(
            reinterpret_cast<__ubuf__ bfloat16_t*>(a.GetPhyAddr()), elems,
            reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(sc.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(qc.GetPhyAddr()));
        dq_trans_scale_rows_fast(
            reinterpret_cast<__ubuf__ uint8_t*>(sc.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(sb.GetPhyAddr()),
            static_cast<uint16_t>(nr), rowScaleBytes, scaleRowStride, scaleDstStride);
        aQ.FreeTensor(a);
        cQ.EnQue(qc);
        sQ.EnQue(sc);
        auto qco = cQ.DeQue<uint8_t>();
        auto sco = sQ.DeQue<uint8_t>();
        if (codeRowStride == rowCodeBytes) {
            DataCopy(gc[base * rowCodeBytes], qco, nr * rowCodeBytes);
        } else {
            uint32_t srcGapBlocks = (codeRowStride - rowCodeBytes) / 32;
            DataCopyPad(gc[base * rowCodeBytes], qco,
                        DataCopyExtParams{static_cast<uint16_t>(nr), rowCodeBytes,
                                          static_cast<int64_t>(srcGapBlocks), 0, 0});
        }
        DataCopyExtParams sp{static_cast<uint16_t>(nr), rowScaleBytes, 0, 0, 0};
        DataCopyPad<uint8_t>(gs[base * rowScaleBytes], sb, sp);
        cQ.FreeTensor(qco);
        sQ.FreeTensor(sco);
    }
#undef DQ_ENQ
}

extern "C" int launch_dynamic_mx_quant_fast(
    void* stream, void* x, void* codes, void* scales,
    uint32_t rows, uint32_t cols, uint32_t blocks)
{
    pi05_dynamic_mx_quant_fast<<<blocks, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)codes, (GM_ADDR)scales, rows, cols);
    return 0;
}

extern "C" __global__ __aicore__ void pi05_geglu_mx_quant_cat(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows, uint32_t cols)
{
    constexpr uint32_t tile = 4096;
    constexpr int32_t DEPTH = 2;
    uint32_t chunks = cols / tile;
    uint32_t total = rows * chunks;
    uint32_t stride = GetBlockNum();
    TPipe pipe;
    TQue<QuePosition::VECIN, DEPTH> aQ, bQ;
    TQue<QuePosition::VECOUT, DEPTH> cQ, sQ;
    TBuf<TPosition::VECCALC> oBuf, fBuf, gBuf, hBuf, maxBuf, halfBuf;
    pipe.InitBuffer(aQ, DEPTH, tile * sizeof(bfloat16_t));
    pipe.InitBuffer(bQ, DEPTH, tile * sizeof(bfloat16_t));
    pipe.InitBuffer(cQ, DEPTH, tile / 2);
    pipe.InitBuffer(sQ, DEPTH, tile / 32);
    pipe.InitBuffer(oBuf, tile * sizeof(bfloat16_t));
    pipe.InitBuffer(fBuf, tile * sizeof(float));
    pipe.InitBuffer(gBuf, tile * sizeof(float));
    pipe.InitBuffer(hBuf, tile * sizeof(float));
    pipe.InitBuffer(maxBuf, 512);
    pipe.InitBuffer(halfBuf, 512);
    auto o = oBuf.Get<bfloat16_t>();
    auto f = fBuf.Get<float>();
    auto g = gBuf.Get<float>();
    auto h = hBuf.Get<float>();
    auto maxExp = maxBuf.Get<uint16_t>();
    auto halfScale = halfBuf.Get<uint16_t>();
    GlobalTensor<bfloat16_t> gx;
    GlobalTensor<uint8_t> gc, gs;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    gc.SetGlobalBuffer((__gm__ uint8_t*)codes);
    gs.SetGlobalBuffer((__gm__ uint8_t*)scales);
    uint32_t rowCodeBytes = cols / 2;
    uint32_t rowScaleBytes = cols / 32;
    uint32_t ck = GetBlockIdx();
    if (ck >= total) return;
#define NGF_ENQ_GMQ(idx) do { \
        uint32_t _idx = (idx); \
        uint32_t _rr = _idx / chunks; \
        uint32_t _cc = (_idx % chunks) * tile; \
        auto ga = aQ.AllocTensor<bfloat16_t>(); \
        DataCopy(ga, gx[_rr * 2 * cols + _cc], tile); \
        aQ.EnQue(ga); \
        auto gb = bQ.AllocTensor<bfloat16_t>(); \
        DataCopy(gb, gx[_rr * 2 * cols + cols + _cc], tile); \
        bQ.EnQue(gb); \
    } while (0)
    NGF_ENQ_GMQ(ck);
    for (; ck < total; ck += stride) {
        auto a = aQ.DeQue<bfloat16_t>();
        auto b = bQ.DeQue<bfloat16_t>();
        uint32_t rr = ck / chunks;
        uint32_t cc = (ck % chunks) * tile;
        Cast(f, a, RoundMode::CAST_NONE, tile);
        Cast(g, b, RoundMode::CAST_NONE, tile);
        aQ.FreeTensor(a);
        bQ.FreeTensor(b);
        uint32_t ahead = ck + stride;
        if (ahead < total) NGF_ENQ_GMQ(ahead);
        Mul(h, g, g, tile);
        Muls(h, h, -0.071354814f, tile);
        Adds(h, h, -1.5957691216057308f, tile);
        Mul(h, h, g, tile);
        Exp(h, h, tile);
        Adds(h, h, 1.0f, tile);
        Div(g, g, h, tile);
        Mul(f, f, g, tile);
        Cast(o, f, RoundMode::CAST_RINT, tile);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        auto qc = cQ.AllocTensor<uint8_t>();
        auto sc = sQ.AllocTensor<uint8_t>();
        ApxMxQuant::MxQuantRowBF16(
            reinterpret_cast<__ubuf__ bfloat16_t*>(o.GetPhyAddr()), tile,
            reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(sc.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(qc.GetPhyAddr()));
        cQ.EnQue(qc);
        sQ.EnQue(sc);
        auto qco = cQ.DeQue<uint8_t>();
        auto sco = sQ.DeQue<uint8_t>();
        DataCopy(gc[rr * rowCodeBytes + cc / 2], qco, tile / 2);
        DataCopy(gs[rr * rowScaleBytes + cc / 32], sco, tile / 32);
        cQ.FreeTensor(qco);
        sQ.FreeTensor(sco);
#endif
    }
#undef NGF_ENQ_GMQ
}



// RegBase row normalization: bf16_out = RINT(((x - mean) * inv) * gamma + beta)
// over COLS (multiple of 64) floats, one pass through registers per row.
__aicore__ inline void lnq_norm_row_bf16(
    __ubuf__ bfloat16_t* dst, __ubuf__ float* src,
    __ubuf__ float* gamf, __ubuf__ float* betaf,
    float mean, float inv, uint32_t cols)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    __VEC_SCOPE__
    {
        using namespace AscendC::Reg;
        static constexpr CastTrait toBf = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        MaskReg mask;
        RegTensor<float> xReg, gamReg, betaReg, meanReg, invReg;
        RegTensor<bfloat16_t> bfReg;
        Duplicate(meanReg, mean);
        Duplicate(invReg, inv);
        uint16_t nBlocks = static_cast<uint16_t>((cols + 63u) / 64u);
        for (uint16_t c = 0; c < nBlocks; ++c) {
            uint32_t col = static_cast<uint32_t>(c) * 64u;
            uint32_t width = (cols - col > 64u) ? 64u : (cols - col);
            uint32_t tmp = width;
            mask = UpdateMask<float>(tmp);
            LoadAlign(xReg, src + col);
            LoadAlign(gamReg, gamf + col);
            LoadAlign(betaReg, betaf + col);
            Sub(xReg, xReg, meanReg, mask);
            Mul(xReg, xReg, invReg, mask);
            Mul(xReg, xReg, gamReg, mask);
            Add(xReg, xReg, betaReg, mask);
            Cast<bfloat16_t, float, toBf>(bfReg, xReg, mask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + col, bfReg, mask);
        }
    }
#else
    (void)dst; (void)src; (void)gamf; (void)betaf; (void)mean; (void)inv; (void)cols;
#endif
}

// ---------------------------------------------------------------------------
// Vision fused residual-add + LayerNorm + MXFP4 activation quant (width 1152).
// Replaces AddLayerNorm/LayerNorm + DynamicMxQuant with one direct-ASC vector
// kernel while preserving the BF16 rounding points of the original chain:
// hidden = RINT(x1 + x2 + pbias); the LayerNorm input is the BF16-rounded
// hidden (or x1 directly when no x2/pbias); normalized is cast to BF16 before
// the same pad-to-256 MxQuant path used by pi05_dynamic_mx_quant_fast.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void pi05_layernorm_mx_quant_cat(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR pbias, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR hiddenOut, GM_ADDR codes, GM_ADDR scales,
    uint32_t rows, uint32_t cols, float eps)
{
    constexpr uint32_t COLS = 1152;
    constexpr uint32_t CHUNK = 4;
    constexpr uint32_t ROW_SCALE_BYTES = COLS / 32;       // 36
    constexpr uint32_t ROW_CODE_BYTES = COLS / 2;         // 576
    if (cols != COLS || (rows & 1u) != 0u) return;

    TPipe pipe;
    constexpr int32_t DEPTH = 2;
    TQue<QuePosition::VECIN, DEPTH> x1Q, x2Q;
    TQue<QuePosition::VECOUT, DEPTH> hQ, cQ, sQ;
    TBuf<TPosition::VECCALC> bnorm, bgam, bbeta, bbias;
    TBuf<TPosition::VECCALC> bf, bg, bh, bgamf, bbetaf, bbiasf, br;
    TBuf<TPosition::VECCALC> bmax, bhalf;
    pipe.InitBuffer(x1Q, DEPTH, CHUNK * COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(x2Q, DEPTH, CHUNK * COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(hQ, DEPTH, CHUNK * COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(cQ, DEPTH, CHUNK * ROW_CODE_BYTES);
    pipe.InitBuffer(sQ, DEPTH, CHUNK * ROW_SCALE_BYTES + 32);
    pipe.InitBuffer(bnorm, CHUNK * COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(bgam, COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(bbeta, COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(bbias, COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(bf, CHUNK * COLS * sizeof(float));
    pipe.InitBuffer(bg, CHUNK * COLS * sizeof(float));
    pipe.InitBuffer(bh, CHUNK * COLS * sizeof(float));
    pipe.InitBuffer(bgamf, COLS * sizeof(float));
    pipe.InitBuffer(bbetaf, COLS * sizeof(float));
    pipe.InitBuffer(bbiasf, COLS * sizeof(float));
    pipe.InitBuffer(br, CHUNK * 2 * 8 * sizeof(float));
    pipe.InitBuffer(bmax, 2048);
    pipe.InitBuffer(bhalf, 2048);

    auto lnorm = bnorm.Get<bfloat16_t>();
    auto lgam = bgam.Get<bfloat16_t>();
    auto lbeta = bbeta.Get<bfloat16_t>();
    auto lbias = bbias.Get<bfloat16_t>();
    auto f = bf.Get<float>();
    auto g = bg.Get<float>();
    auto h = bh.Get<float>();
    auto gamf = bgamf.Get<float>();
    auto betaf = bbetaf.Get<float>();
    auto biasf = bbiasf.Get<float>();
    auto r = br.Get<float>();
    auto maxExp = bmax.Get<uint16_t>();
    auto halfScale = bhalf.Get<uint16_t>();

    GlobalTensor<bfloat16_t> gx1, gx2, gpb, ggam, gbeta, ghout;
    GlobalTensor<uint8_t> gc, gs;
    gx1.SetGlobalBuffer((__gm__ bfloat16_t*)x1);
    const bool has_x2 = (x2 != nullptr);
    const bool has_bias = (pbias != nullptr);
    const bool write_hidden = (hiddenOut != nullptr);
    if (has_x2) gx2.SetGlobalBuffer((__gm__ bfloat16_t*)x2);
    if (has_bias) gpb.SetGlobalBuffer((__gm__ bfloat16_t*)pbias);
    ggam.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
    gbeta.SetGlobalBuffer((__gm__ bfloat16_t*)beta);
    if (write_hidden) ghout.SetGlobalBuffer((__gm__ bfloat16_t*)hiddenOut);
    gc.SetGlobalBuffer((__gm__ uint8_t*)codes);
    gs.SetGlobalBuffer((__gm__ uint8_t*)scales);

    DataCopy(lgam, ggam[0], COLS);
    DataCopy(lbeta, gbeta[0], COLS);
    if (has_bias) DataCopy(lbias, gpb[0], COLS);
    SetFlag<HardEvent::MTE2_V>(7);
    WaitFlag<HardEvent::MTE2_V>(7);
    Cast(gamf, lgam, RoundMode::CAST_NONE, COLS);
    Cast(betaf, lbeta, RoundMode::CAST_NONE, COLS);
    if (has_bias) Cast(biasf, lbias, RoundMode::CAST_NONE, COLS);
    PipeBarrier<PIPE_V>();

    // Balanced contiguous row-pair ranges: max rows/core is ceil(rows/blocks)
    // instead of the strided-chunk imbalance (16 vs 12 rows on the 768-row
    // vision shape).
    uint32_t blockNum = GetBlockNum();
    uint32_t aivId = GetBlockIdx();
    uint32_t totalPairs = rows >> 1;
    uint32_t pairsPer = totalPairs / blockNum;
    uint32_t remPairs = totalPairs % blockNum;
    uint32_t pairStart = aivId * pairsPer + (aivId < remPairs ? aivId : remPairs);
    uint32_t myPairs = pairsPer + (aivId < remPairs ? 1u : 0u);
    uint32_t rowStart = pairStart << 1;
    uint32_t rowEnd = rowStart + (myPairs << 1);
    if (myPairs == 0u) {
        PipeBarrier<PIPE_ALL>();
        return;
    }
#define LNQ_PREFETCH(rowBase) do { \
        uint32_t _base = (rowBase); \
        uint32_t _nr = rowEnd - _base; if (_nr > CHUNK) _nr = CHUNK; \
        if (_nr > 0u) { \
            auto _g1 = x1Q.AllocTensor<bfloat16_t>(); \
            DataCopy(_g1, gx1[_base * COLS], _nr * COLS); \
            x1Q.EnQue(_g1); \
            if (has_x2) { \
                auto _g2 = x2Q.AllocTensor<bfloat16_t>(); \
                DataCopy(_g2, gx2[_base * COLS], _nr * COLS); \
                x2Q.EnQue(_g2); \
            } \
        } \
    } while (0)
    LNQ_PREFETCH(rowStart);
    for (uint32_t base = rowStart; base < rowEnd; base += CHUNK) {
        uint32_t nr = rowEnd - base;
        if (nr > CHUNK) nr = CHUNK;
        uint32_t elems = nr * COLS;
        auto x1in = x1Q.DeQue<bfloat16_t>();
        Cast(f, x1in, RoundMode::CAST_NONE, elems);
        x1Q.FreeTensor(x1in);
        if (has_x2) {
            auto x2in = x2Q.DeQue<bfloat16_t>();
            Cast(g, x2in, RoundMode::CAST_NONE, elems);
            x2Q.FreeTensor(x2in);
        }
        uint32_t ahead = base + CHUNK;
        if (ahead < rowEnd) LNQ_PREFETCH(ahead);
        if (has_x2) {
            Add(f, f, g, elems);
        }
        if (has_bias) {
            for (uint32_t rr = 0; rr < nr; ++rr) {
                Add(f[rr * COLS], f[rr * COLS], biasf, COLS);
            }
        }
        if (has_x2 || has_bias) {
            auto hout = hQ.AllocTensor<bfloat16_t>();
            Cast(hout, f, RoundMode::CAST_RINT, elems);
            Cast(f, hout, RoundMode::CAST_NONE, elems);
            if (write_hidden) {
                hQ.EnQue(hout);
            } else {
                hQ.FreeTensor(hout);
            }
        }
        Mul(g, f, f, elems);
        for (uint32_t rr = 0; rr < nr; ++rr) {
            ReduceSum(r[(2u * rr) * 8u], f[rr * COLS], h[rr * COLS], COLS);
            ReduceSum(r[(2u * rr + 1u) * 8u], g[rr * COLS], h[rr * COLS], COLS);
        }
        SetFlag<HardEvent::V_S>(4);
        WaitFlag<HardEvent::V_S>(4);
        float meanv[CHUNK];
        float invv[CHUNK];
        for (uint32_t rr = 0; rr < nr; ++rr) {
            float sum = r.GetValue((2u * rr) * 8u);
            float sumsq = r.GetValue((2u * rr + 1u) * 8u);
            float mean = sum / static_cast<float>(COLS);
            float var = sumsq / static_cast<float>(COLS) - mean * mean;
            if (var < 0.0f) var = 0.0f;
            meanv[rr] = mean;
            invv[rr] = 1.0f / sqrt(var + eps);
        }
        SetFlag<HardEvent::S_V>(5);
        WaitFlag<HardEvent::S_V>(5);
        for (uint32_t rr = 0; rr < nr; ++rr) {
            uint32_t off = rr * COLS;
            lnq_norm_row_bf16(
                reinterpret_cast<__ubuf__ bfloat16_t*>(lnorm.GetPhyAddr() + off * sizeof(bfloat16_t)),
                reinterpret_cast<__ubuf__ float*>(f.GetPhyAddr() + off * sizeof(float)),
                reinterpret_cast<__ubuf__ float*>(gamf.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(betaf.GetPhyAddr()),
                meanv[rr], invv[rr], COLS);
        }
        auto qc = cQ.AllocTensor<uint8_t>();
        auto sc = sQ.AllocTensor<uint8_t>();
        PipeBarrier<PIPE_V>();
        ApxMxQuant::MxQuantRowBF16(
            reinterpret_cast<__ubuf__ bfloat16_t*>(lnorm.GetPhyAddr()),
            elems,
            reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(sc.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(qc.GetPhyAddr()));
        cQ.EnQue(qc);
        sQ.EnQue(sc);
        if (write_hidden && (has_x2 || has_bias)) {
            auto ho = hQ.DeQue<bfloat16_t>();
            DataCopy(ghout[base * COLS], ho, elems);
            hQ.FreeTensor(ho);
        }
        auto qco = cQ.DeQue<uint8_t>();
        DataCopy(gc[base * ROW_CODE_BYTES], qco, nr * ROW_CODE_BYTES);
        cQ.FreeTensor(qco);
        auto sco = sQ.DeQue<uint8_t>();
        DataCopyExtParams sp{1, nr * ROW_SCALE_BYTES, 0, 0, 0};
        DataCopyPad<uint8_t>(gs[base * ROW_SCALE_BYTES], sco, sp);
        sQ.FreeTensor(sco);
    }
#undef LNQ_PREFETCH
    PipeBarrier<PIPE_ALL>();
}

extern "C" int launch_layernorm_mx_quant_cat(
    void* stream, void* x1, void* x2, void* pbias, void* gamma, void* beta,
    void* hiddenOut, void* codes, void* scales,
    uint32_t rows, uint32_t cols, float eps, uint32_t blocks)
{
    pi05_layernorm_mx_quant_cat<<<blocks, nullptr, stream>>>(
        (GM_ADDR)x1, (GM_ADDR)x2, (GM_ADDR)pbias, (GM_ADDR)gamma, (GM_ADDR)beta,
        (GM_ADDR)hiddenOut, (GM_ADDR)codes, (GM_ADDR)scales, rows, cols, eps);
    return 0;
}

// Fused RMSNorm (no residual add) + MXFP4 activation quant for the action
// expert first-layer pre-attention normalization ([50,1024]).
extern "C" __global__ __aicore__ void dit_rmsnorm_mx_quant(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR codes, GM_ADDR scales,
    uint32_t rows, uint32_t cols, float eps)
{
    constexpr uint32_t COLS = 1024;
    if (cols != COLS) return;
    uint32_t row = GetBlockIdx();
    if (row >= rows) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> bx, blg, blgam, bgamf, bf, bg, bnorm, br, bmax, bhalf, bcode, bscale;
    pipe.InitBuffer(bx, COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(blg, COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(blgam, COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(bgamf, COLS * sizeof(float));
    pipe.InitBuffer(bf, COLS * sizeof(float));
    pipe.InitBuffer(bg, COLS * sizeof(float));
    pipe.InitBuffer(bnorm, COLS * sizeof(bfloat16_t));
    pipe.InitBuffer(br, 64);
    pipe.InitBuffer(bmax, COLS / 32 * sizeof(uint16_t) + 64);
    pipe.InitBuffer(bhalf, COLS / 32 * sizeof(uint16_t) + 64);
    pipe.InitBuffer(bcode, COLS / 2);
    pipe.InitBuffer(bscale, COLS / 32);
    auto lx = bx.Get<bfloat16_t>();
    auto llg = blg.Get<bfloat16_t>();
    auto lgamma = blgam.Get<bfloat16_t>();
    auto gamf = bgamf.Get<float>();
    auto f = bf.Get<float>();
    auto g = bg.Get<float>();
    auto norm = bnorm.Get<bfloat16_t>();
    auto r = br.Get<float>();
    auto maxExp = bmax.Get<uint16_t>();
    auto halfScale = bhalf.Get<uint16_t>();
    auto code = bcode.Get<uint8_t>();
    auto scale = bscale.Get<uint8_t>();
    GlobalTensor<bfloat16_t> gx, ggamma;
    GlobalTensor<uint8_t> gc, gs;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    ggamma.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
    gc.SetGlobalBuffer((__gm__ uint8_t*)codes);
    gs.SetGlobalBuffer((__gm__ uint8_t*)scales);
    DataCopy(lx, gx[row * COLS], COLS);
    DataCopy(llg, ggamma[0], COLS);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(gamf, llg, RoundMode::CAST_NONE, COLS);
    Cast(f, lx, RoundMode::CAST_NONE, COLS);
    PipeBarrier<PIPE_V>();
    Mul(g, f, f, COLS);
    ReduceSum(r, g, g, COLS);
    SetFlag<HardEvent::V_S>(1);
    WaitFlag<HardEvent::V_S>(1);
    float inv = 1.0f / sqrt(r.GetValue(0) / static_cast<float>(COLS) + eps);
    SetFlag<HardEvent::S_V>(2);
    WaitFlag<HardEvent::S_V>(2);
    Muls(f, f, inv, COLS);
    Mul(g, f, gamf, COLS);
    Cast(norm, g, RoundMode::CAST_RINT, COLS);
    PipeBarrier<PIPE_V>();
    ApxMxQuant::MxQuantRowBF16(
        reinterpret_cast<__ubuf__ bfloat16_t*>(norm.GetPhyAddr()), COLS,
        reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint8_t*>(scale.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint8_t*>(code.GetPhyAddr()));
    PipeBarrier<PIPE_ALL>();
    DataCopy(gc[row * (COLS / 2)], code, COLS / 2);
    DataCopy(gs[row * (COLS / 32)], scale, COLS / 32);
    PipeBarrier<PIPE_ALL>();
}

extern "C" int launch_dit_rmsnorm_mx_quant(
    void* stream, void* x, void* gamma, void* codes, void* scales,
    uint32_t rows, uint32_t cols, float eps)
{
    uint32_t blocks = rows < 56u ? rows : 56u;
    if (blocks == 0u) blocks = 1u;
    dit_rmsnorm_mx_quant<<<blocks, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)gamma, (GM_ADDR)codes, (GM_ADDR)scales, rows, cols, eps);
    return 0;
}

extern "C" __global__ __aicore__ void vit_gelu_pad_mx_quant_cat(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows)
{
    constexpr uint32_t inCols = 4304;
    constexpr uint32_t outCols = 4352;
    constexpr int32_t DEPTH = 2;
    uint32_t stride = GetBlockNum();
    TPipe pipe;
    TQue<QuePosition::VECIN, DEPTH> aQ;
    TQue<QuePosition::VECOUT, DEPTH> cQ, sQ;
    TBuf<TPosition::VECCALC> oBuf, fBuf, gBuf, hBuf, maxBuf, halfBuf;
    pipe.InitBuffer(aQ, DEPTH, outCols * sizeof(bfloat16_t));
    pipe.InitBuffer(cQ, DEPTH, outCols / 2);
    pipe.InitBuffer(sQ, DEPTH, outCols / 32);
    pipe.InitBuffer(oBuf, outCols * sizeof(bfloat16_t));
    pipe.InitBuffer(fBuf, outCols * sizeof(float));
    pipe.InitBuffer(gBuf, outCols * sizeof(float));
    pipe.InitBuffer(hBuf, outCols * sizeof(float));
    pipe.InitBuffer(maxBuf, 512);
    pipe.InitBuffer(halfBuf, 512);
    auto o = oBuf.Get<bfloat16_t>();
    auto f = fBuf.Get<float>();
    auto g = gBuf.Get<float>();
    auto h = hBuf.Get<float>();
    auto maxExp = maxBuf.Get<uint16_t>();
    auto halfScale = halfBuf.Get<uint16_t>();
    GlobalTensor<bfloat16_t> gx;
    GlobalTensor<uint8_t> gc, gs;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    gc.SetGlobalBuffer((__gm__ uint8_t*)codes);
    gs.SetGlobalBuffer((__gm__ uint8_t*)scales);
    uint32_t row = GetBlockIdx();
    if (row >= rows) return;
    Duplicate(f, 0.0f, outCols);
    {
        auto ga = aQ.AllocTensor<bfloat16_t>();
        DataCopy(ga, gx[row * inCols], inCols);
        aQ.EnQue(ga);
    }
    for (; row < rows; row += stride) {
        auto a = aQ.DeQue<bfloat16_t>();
        uint32_t ahead = row + stride;
        if (ahead < rows) {
            auto ga = aQ.AllocTensor<bfloat16_t>();
            DataCopy(ga, gx[ahead * inCols], inCols);
            aQ.EnQue(ga);
        }
        Cast(f, a, RoundMode::CAST_NONE, inCols);
        aQ.FreeTensor(a);
        Mul(g, f, f, inCols);
        Muls(h, g, -0.071354814f, inCols);
        Adds(h, h, -1.5957691216057308f, inCols);
        Mul(h, h, f, inCols);
        Exp(h, h, inCols);
        Adds(h, h, 1.0f, inCols);
        Div(f, f, h, inCols);
        Cast(o, f, RoundMode::CAST_RINT, outCols);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        auto qc = cQ.AllocTensor<uint8_t>();
        auto sc = sQ.AllocTensor<uint8_t>();
        ApxMxQuant::MxQuantRowBF16(
            reinterpret_cast<__ubuf__ bfloat16_t*>(o.GetPhyAddr()), outCols,
            reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(sc.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(qc.GetPhyAddr()));
        cQ.EnQue(qc);
        sQ.EnQue(sc);
        auto qco = cQ.DeQue<uint8_t>();
        auto sco = sQ.DeQue<uint8_t>();
        DataCopy(gc[row * (outCols / 2)], qco, outCols / 2);
        DataCopyExtParams sp{1, static_cast<uint32_t>(outCols / 32), 0, 0, 0};
        DataCopyPad<uint8_t>(gs[row * (outCols / 32)], sco, sp);
        cQ.FreeTensor(qco);
        sQ.FreeTensor(sco);
#endif
    }
}



extern "C" int launch_geglu_mx_quant_cat(
    void* stream, void* x, void* codes, void* scales,
    uint32_t rows, uint32_t cols, uint32_t blocks)
{
    pi05_geglu_mx_quant_cat<<<blocks, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)codes, (GM_ADDR)scales, rows, cols);
    return 0;
}

extern "C" int launch_vit_gelu_pad_mx_quant_cat(
    void* stream, void* x, void* codes, void* scales, uint32_t rows, uint32_t blocks)
{
    vit_gelu_pad_mx_quant_cat<<<blocks, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)codes, (GM_ADDR)scales, rows);
    return 0;
}

// ---------------------------------------------------------------------------
// Language fused QKV split + RoPE (rows > 64), direct-ASC copy of the
// row-blocked 2D gather / tile-wide RoPE / 2D scatter kernel.
// ---------------------------------------------------------------------------
class LanguageQkvRopeKernel {
public:
    __aicore__ inline LanguageQkvRopeKernel(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q,
                                GM_ADDR k, GM_ADDR v, uint32_t rows, uint32_t qh,
                                uint32_t kh, uint32_t dim, uint32_t tileMax) {
        blockIdx_ = GetBlockIdx();
        blockNum_ = GetBlockNum();
        qh_ = qh;
        kh_ = kh;
        dim_ = dim;
        half_ = dim / 2;
        qkHeads_ = qh + kh;
        width_ = (qh + 2 * kh) * dim;
        qkHalf_ = qkHeads_ * half_;            // x1all elements per row (1152)
        kDim_ = kh * dim;                      // v elements per row (256)
        inRowElems_ = 4 * qkHalf_ + kDim_;     // inQue row elements (bf16)
        outRowElems_ = 2 * qkHalf_ + kDim_;    // outQue row elements (bf16)
        tileMax_ = tileMax;
        rowsPerBlock_ = (rows + blockNum_ - 1) / blockNum_;
        rowStart_ = blockIdx_ * rowsPerBlock_;
        // empty-block guard: rowsPerBlock*blockIdx >= rows -> no rows in block,
        // rowEnd_=rowStart_ prevents unsigned underflow (rows=57/183/512...)
        rowEnd_ = (rowStart_ < rows)
                      ? ((rowStart_ + rowsPerBlock_ < rows) ? (rowStart_ + rowsPerBlock_) : rows)
                      : rowStart_;

        gx_.SetGlobalBuffer((__gm__ bfloat16_t*)x);
        gc_.SetGlobalBuffer((__gm__ bfloat16_t*)cos);
        gs_.SetGlobalBuffer((__gm__ bfloat16_t*)sin);
        gq_.SetGlobalBuffer((__gm__ bfloat16_t*)q);
        gk_.SetGlobalBuffer((__gm__ bfloat16_t*)k);
        gv_.SetGlobalBuffer((__gm__ bfloat16_t*)v);

        // UB layout (main shape): inQue slot = tileMax*(4*qkHalf+kDim)*2B
        //   [x1all:n*qkHalf][x2all:n*qkHalf][vall:n*kDim][c1e:n*qkHalf][s1e:n*qkHalf]
        // outQue slot = tileMax*(2*qkHalf+kDim)*2B [q1':n*qkHalf][q2':n*qkHalf][v':n*kDim]
        // FP32 TBufs: bufF12_ [f1:tileMax*qkH][f2:tileMax*qkH]; bufFv_ [tileMax*kD]
        //   bufTA_/bufTB_ each [tileMax*qkH]; bufCS_ [tc1:...][ts1:...]
        pipe_->InitBuffer(inQue_, 2, tileMax_ * inRowElems_ * sizeof(bfloat16_t));
        pipe_->InitBuffer(outQue_, 2, tileMax_ * outRowElems_ * sizeof(bfloat16_t));
        pipe_->InitBuffer(bufF12_, tileMax_ * 2 * qkHalf_ * sizeof(float));
        pipe_->InitBuffer(bufFv_, tileMax_ * kDim_ * sizeof(float));
        pipe_->InitBuffer(bufTA_, tileMax_ * qkHalf_ * sizeof(float));
        pipe_->InitBuffer(bufTB_, tileMax_ * qkHalf_ * sizeof(float));
        pipe_->InitBuffer(bufCS_, tileMax_ * 2 * qkHalf_ * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (rowStart_ >= rowEnd_) {
            return;
        }
        const uint32_t totalRows = rowEnd_ - rowStart_;
        const uint32_t tileNum = (totalRows + tileMax_ - 1) / tileMax_;
        // single-loop three stages (standard AscendC pipeline): depth=2 queues
        // overlap MTE2(t+1)/V(t)/MTE3(t-1). Must NOT be split into three separate
        // loops - CopyIn AllocTensor waits on Compute FreeTensor; a later loop
        // in program order cannot trigger it and would deadlock.
        for (uint32_t t = 0; t < tileNum; ++t) {
            CopyIn(t);
            Compute(t);
            CopyOut(t);
        }
    }

private:
    __aicore__ inline void TileBounds(uint32_t t, uint32_t& rowCursor, uint32_t& tileRows) {
        rowCursor = rowStart_ + t * tileMax_;
        const uint32_t remain = rowEnd_ - rowCursor;
        tileRows = (remain < tileMax_) ? remain : tileMax_;
    }

    // S0: GM -> UB, 2D gather / broadcast expansion (C5 layout rearrangement)
    __aicore__ inline void CopyIn(uint32_t t) {
        uint32_t rowCursor, tileRows;
        TileBounds(t, rowCursor, tileRows);
        LocalTensor<bfloat16_t> in = inQue_.AllocTensor<bfloat16_t>();
        const uint32_t n = tileRows;
        const uint32_t qkH = qkHalf_;
        const uint32_t kD = kDim_;
        const uint32_t nb = n * qkH;                  // x1all/x2all section len (elems)
        const uint32_t halfB = half_ * sizeof(bfloat16_t);  // half block 256B
        const uint32_t headB = dim_ * sizeof(bfloat16_t);   // head stride 512B
        const DataCopyPadExtParams<bfloat16_t> noPad{false, 0, 0, 0};

        // x1all/x2all per-row gather: in-row (h)->(h+1) src step 512B uniform;
        // row-boundary step 1024B non-uniform -> per-row issue (blockCount=qkHeads)
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t g = rowCursor + r;
            const uint32_t b = r * qkH;
            DataCopyPad(in[b], gx_[g * width_],
                        DataCopyExtParams{static_cast<uint16_t>(qkHeads_), halfB,
                                          static_cast<int64_t>(headB - halfB), 0, 0},
                        noPad);
            DataCopyPad(in[nb + b], gx_[g * width_ + half_],
                        DataCopyExtParams{static_cast<uint16_t>(qkHeads_), halfB,
                                          static_cast<int64_t>(headB - halfB), 0, 0},
                        noPad);
        }
        // vall tile-wide 2D: blockLen kh*dim*2B, gap (width-kh*dim)*2B
        DataCopyPad(in[2 * nb], gx_[rowCursor * width_ + qkHeads_ * dim_],
                    DataCopyExtParams{static_cast<uint16_t>(n), kD * (uint32_t)sizeof(bfloat16_t),
                                      static_cast<int64_t>((width_ - kD) *
                                                           (uint32_t)sizeof(bfloat16_t)), 0, 0},
                    noPad);
        // cos/sin broadcast expansion (half-dup contract, only 2 tables): per row
        // 2 small 2D copies repeat the 128-elem half table (256B) qkHeads times:
        // srcStride=-256B -> src step 0 (L2 consecutive re-read)
        const uint32_t tabBase = 2 * nb + n * kD;
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t g = rowCursor + r;
            const uint32_t tb = tabBase + r * qkH;
            DataCopyPad(in[tb], gc_[g * dim_],
                        DataCopyExtParams{static_cast<uint16_t>(qkHeads_), halfB,
                                          -static_cast<int64_t>(halfB), 0, 0},
                        noPad);
            DataCopyPad(in[tb + nb], gs_[g * dim_],
                        DataCopyExtParams{static_cast<uint16_t>(qkHeads_), halfB,
                                          -static_cast<int64_t>(halfB), 0, 0},
                        noPad);
        }
        inQue_.EnQue(in);
    }

    // S1: FP32 tile-wide RoPE + BF16 RINT writeback (9-11 vector calls per tile)
    __aicore__ inline void Compute(uint32_t t) {
        uint32_t rowCursor, tileRows;
        TileBounds(t, rowCursor, tileRows);
        LocalTensor<bfloat16_t> in = inQue_.DeQue<bfloat16_t>();
        LocalTensor<float> f12 = bufF12_.Get<float>();   // [f1:nb][f2:nb]
        LocalTensor<float> fv = bufFv_.Get<float>();
        LocalTensor<float> tA = bufTA_.Get<float>();
        LocalTensor<float> tB = bufTB_.Get<float>();
        LocalTensor<float> cs = bufCS_.Get<float>();     // [tc1:nb][ts1:nb]
        const uint32_t n = tileRows;
        const uint32_t qkH = qkHalf_;
        const uint32_t kD = kDim_;
        const uint32_t nb = n * qkH;
        const uint32_t tabBase = 2 * nb + n * kD;
        // last-tile fast path: v bypasses the V-pipe cast chain; S2 writes it to
        // GM directly from the in slot (inLast_ cached; no t+1 AllocTensor reuse)
        const bool lastTile = (rowCursor + n == rowEnd_);
        // input casts: sources [x1all|x2all] / [c1e|s1e] contiguous, section
        // offsets runtime nb (NOT fixed tileMax*qkH - that corrupts tail tiles)
        LocalTensor<float> f1 = f12;
        LocalTensor<float> f2 = f12[nb];
        LocalTensor<float> tc1 = cs;
        LocalTensor<float> ts1 = cs[nb];
        Cast(f12, in, RoundMode::CAST_NONE, 2 * nb);
        if (!lastTile) {
            Cast(fv, in[2 * nb], RoundMode::CAST_NONE, n * kD);
        }
        Cast(cs, in[tabBase], RoundMode::CAST_NONE, 2 * nb);
        // rope tile-wide (element order same as v1; half-dup: s2==s1, c2==c1):
        // tA=x2*s2 -> tB=x1*s1 -> x1*=c1 -> x1-=tA -> x2*=c2 -> x2+=tB
        Mul(tA, f2, ts1, nb);
        Mul(tB, f1, ts1, nb);
        Mul(f1, f1, tc1, nb);
        Sub(f1, f1, tA, nb);
        Mul(f2, f2, tc1, nb);
        Add(f2, f2, tB, nb);
        // output: [q1'|q2'] source [f1|f2] contiguous, single cast
        LocalTensor<bfloat16_t> out = outQue_.AllocTensor<bfloat16_t>();
        Cast(out, f12, RoundMode::CAST_RINT, 2 * nb);
        if (!lastTile) {
            Cast(out[2 * nb], fv, RoundMode::CAST_RINT, n * kD);
        } else {
            inLast_ = in;
        }
        outQue_.EnQue(out);
        inQue_.FreeTensor(in);
    }

    // S2: UB -> GM, 2D scatter restoring in-head interleave + v contiguous
    __aicore__ inline void CopyOut(uint32_t t) {
        uint32_t rowCursor, tileRows;
        TileBounds(t, rowCursor, tileRows);
        LocalTensor<bfloat16_t> out = outQue_.DeQue<bfloat16_t>();
        const uint32_t n = tileRows;
        const uint32_t qkH = qkHalf_;
        const uint32_t kD = kDim_;
        const uint32_t nb = n * qkH;
        const uint32_t halfB = half_ * sizeof(bfloat16_t);  // 256B
        const uint32_t kOff = qh_ * half_;                  // k head offset in q1/q2
        const int64_t dstGap = static_cast<int64_t>(halfB); // dst gap 256B -> step 512B

        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t g = rowCursor + r;
            const uint32_t b = r * qkH;
            // q: in-head [x1'|x2'] interleave; src contiguous (srcStride=0)
            DataCopyPad(gq_[g * qh_ * dim_], out[b],
                        DataCopyExtParams{static_cast<uint16_t>(qh_), halfB, 0, dstGap, 0});
            DataCopyPad(gq_[g * qh_ * dim_ + half_], out[nb + b],
                        DataCopyExtParams{static_cast<uint16_t>(qh_), halfB, 0, dstGap, 0});
            // k: trailing kh heads of q1'/q2' are k's x1'/x2'
            DataCopyPad(gk_[g * kD], out[b + kOff],
                        DataCopyExtParams{static_cast<uint16_t>(kh_), halfB, 0, dstGap, 0});
            DataCopyPad(gk_[g * kD + half_], out[nb + b + kOff],
                        DataCopyExtParams{static_cast<uint16_t>(kh_), halfB, 0, dstGap, 0});
        }
        // v': contiguous; last tile written directly from in slot (inLast_,
        // cached by S1; no t+1 AllocTensor reuse so slot data stays stable)
        if (rowCursor + n == rowEnd_) {
            DataCopy(gv_[rowCursor * kD], inLast_[2 * nb], n * kD);
        } else {
            DataCopy(gv_[rowCursor * kD], out[2 * nb], n * kD);
        }
        outQue_.FreeTensor(out);
    }

private:
    TPipe* pipe_;
    uint32_t blockIdx_, blockNum_;
    uint32_t qh_, kh_, dim_, half_, qkHeads_, width_;
    uint32_t qkHalf_, kDim_, inRowElems_, outRowElems_;
    uint32_t tileMax_, rowsPerBlock_, rowStart_, rowEnd_;

    GlobalTensor<bfloat16_t> gx_, gc_, gs_, gq_, gk_, gv_;
    LocalTensor<bfloat16_t> inLast_;   // last-tile v direct-write cache
    TQue<TPosition::VECIN, 2> inQue_;
    TQue<TPosition::VECOUT, 2> outQue_;
    TBuf<TPosition::VECCALC> bufF12_, bufFv_, bufTA_, bufTB_, bufCS_;
};


namespace {
constexpr uint64_t kLangRopeUbBudgetBytes = 240000ull;
uint32_t LangRopeTileMax(uint32_t qh, uint32_t kh, uint32_t dim, uint32_t cap) {
    const uint64_t qkHalf = static_cast<uint64_t>(qh + kh) * (dim / 2);
    const uint64_t kDim = static_cast<uint64_t>(kh) * dim;
    const uint64_t perRowBytes = 48ull * qkHalf + 12ull * kDim;
    uint32_t tileMax = cap;
    while (tileMax > 1u && static_cast<uint64_t>(tileMax) * perRowBytes > kLangRopeUbBudgetBytes) {
        --tileMax;
    }
    return tileMax;
}
} // namespace

extern "C" __global__ __aicore__ void pi05_language_qkv_split_rope_direct(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    uint32_t rows, uint32_t qh, uint32_t kh, uint32_t dim, uint32_t tileMax)
{
    if (rows == 0) return;
    TPipe pipe;
    LanguageQkvRopeKernel op(&pipe);
    op.Init(x, cos, sin, q, k, v, rows, qh, kh, dim, tileMax);
    op.Process();
}

extern "C" int launch_language_qkv_split_rope(
    void* stream, void* x, void* cos, void* sin, void* q, void* k, void* v,
    uint32_t rows, uint32_t qh, uint32_t kh, uint32_t dim, uint32_t rotate, uint32_t blocks)
{
    if (stream == nullptr || x == nullptr || cos == nullptr || sin == nullptr ||
        q == nullptr || k == nullptr || v == nullptr || rotate != 1u || dim != 256u ||
        qh == 0u || kh == 0u || qh + 2u * kh > 16u || rows == 0u) {
        return 1;
    }
    uint32_t aiv = blocks == 0u ? 56u : blocks;
    if (aiv > 56u) aiv = 56u;
    uint32_t blockDim = (rows <= aiv) ? rows : aiv;
    uint32_t tileMax = LangRopeTileMax(qh, kh, dim, 3u);
    pi05_language_qkv_split_rope_direct<<<blockDim, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)cos, (GM_ADDR)sin, (GM_ADDR)q, (GM_ADDR)k, (GM_ADDR)v,
        rows, qh, kh, dim, tileMax);
    return 0;
}
