//! MXFP4-fused vector kernels for the PI0.5 950 MXFP4 recipe:
//!   * GeGLU + activation MX quant (action 50x8192 and language 951x32768)
//!   * Vision fc1 GELU + zero pad 4304->4352 + activation MX quant
//!   * Action gate-mul + residual add + RMSNorm + activation MX quant
#include "kernel_operator.h"
#include "mx_quant_regbase.h"

using namespace AscendC;

// ---------------------------------------------------------------------------
// GeGLU + MX quant, double-buffered input queues (tile 4096 output cols).
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void pi05_geglu_mx_quant(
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
        Mul(h, h, g, tile);
        Muls(h, h, 0.044715f, tile);
        Add(h, h, g, tile);
        Muls(h, h, -1.5957691216057308f, tile);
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

// ---------------------------------------------------------------------------
// Large-tile GeGLU + MX quant (tile 8192 output cols, cols multiple of 8192).
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void pi05_geglu_mx_quant_large(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows, uint32_t cols)
{
    constexpr uint32_t tile = 8192;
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
    pipe.InitBuffer(maxBuf, 1024);
    pipe.InitBuffer(halfBuf, 1024);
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
#define NGF_ENQ_GMQL(idx) do { \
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
    NGF_ENQ_GMQL(ck);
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
        if (ahead < total) NGF_ENQ_GMQL(ahead);
        Mul(h, g, g, tile);
        Mul(h, h, g, tile);
        Muls(h, h, 0.044715f, tile);
        Add(h, h, g, tile);
        Muls(h, h, -1.5957691216057308f, tile);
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
#undef NGF_ENQ_GMQL
}

// ---------------------------------------------------------------------------
// Vision fc1 GELU (tanh), zero pad 4304 -> 4352, activation MX quant.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void vit_gelu_pad_mx_quant(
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
        Duplicate(f, 0.0f, outCols);
        Cast(f, a, RoundMode::CAST_NONE, inCols);
        aQ.FreeTensor(a);
        Mul(g, f, f, inCols);
        Mul(h, g, f, inCols);
        Muls(h, h, 0.044715f, inCols);
        Add(h, h, f, inCols);
        Muls(h, h, -1.5957691216057308f, inCols);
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

// ---------------------------------------------------------------------------
// Action expert gate mul + residual add + RMSNorm + MX quant.
// Fixed width 1024. Each block processes a contiguous chunk of rows
// (up to 4) with a single vector/scalar reduce sync per chunk instead of
// one per row, while keeping the exact per-row arithmetic and rounding of
// the previous per-row pipeline.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void dit_gate_add_rmsnorm_mx_quant(
    GM_ADDR proj, GM_ADDR gate, GM_ADDR residual, GM_ADDR gamma,
    GM_ADDR hiddenOut, GM_ADDR codes, GM_ADDR scales, uint32_t rows, float eps)
{
    constexpr uint32_t tile = 1024;
    constexpr uint32_t CHUNK_MAX = 4;
    constexpr uint32_t MAX_ELEMS = CHUNK_MAX * tile;
    TPipe pipe;
    TBuf<TPosition::VECCALC> bproj, bgate, bres, bhout, bgam, bgamf;
    TBuf<TPosition::VECCALC> bgated, bnorm, bf, bg, bh, br, bmax, bhalf;
    TBuf<TPosition::VECCALC> bscale, bcode;
    pipe.InitBuffer(bproj, MAX_ELEMS * 2);
    pipe.InitBuffer(bgate, MAX_ELEMS * 2);
    pipe.InitBuffer(bres, MAX_ELEMS * 2);
    pipe.InitBuffer(bhout, MAX_ELEMS * 2);
    pipe.InitBuffer(bgam, tile * 2);
    pipe.InitBuffer(bgamf, tile * 4);
    pipe.InitBuffer(bgated, MAX_ELEMS * 2);
    pipe.InitBuffer(bnorm, MAX_ELEMS * 2);
    pipe.InitBuffer(bf, MAX_ELEMS * 4);
    pipe.InitBuffer(bg, MAX_ELEMS * 4);
    pipe.InitBuffer(bh, MAX_ELEMS * 4);
    pipe.InitBuffer(br, CHUNK_MAX * 8 * 4);
    pipe.InitBuffer(bmax, CHUNK_MAX * 256);
    pipe.InitBuffer(bhalf, CHUNK_MAX * 256);
    pipe.InitBuffer(bscale, MAX_ELEMS / 32);
    pipe.InitBuffer(bcode, MAX_ELEMS / 2);

    auto lproj = bproj.Get<bfloat16_t>();
    auto lgate = bgate.Get<bfloat16_t>();
    auto lres = bres.Get<bfloat16_t>();
    auto lhout = bhout.Get<bfloat16_t>();
    auto lgam = bgam.Get<bfloat16_t>();
    auto gamf = bgamf.Get<float>();
    auto lgated = bgated.Get<bfloat16_t>();
    auto lnorm = bnorm.Get<bfloat16_t>();
    auto f = bf.Get<float>();
    auto g = bg.Get<float>();
    auto h = bh.Get<float>();
    auto r = br.Get<float>();
    auto maxExp = bmax.Get<uint16_t>();
    auto halfScale = bhalf.Get<uint16_t>();
    auto lscale = bscale.Get<uint8_t>();
    auto lcode = bcode.Get<uint8_t>();

    GlobalTensor<bfloat16_t> gproj, ggate, gres, ggam, ghout;
    GlobalTensor<uint8_t> gc, gs;
    gproj.SetGlobalBuffer((__gm__ bfloat16_t*)proj);
    ggate.SetGlobalBuffer((__gm__ bfloat16_t*)gate);
    gres.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    ggam.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
    ghout.SetGlobalBuffer((__gm__ bfloat16_t*)hiddenOut);
    gc.SetGlobalBuffer((__gm__ uint8_t*)codes);
    gs.SetGlobalBuffer((__gm__ uint8_t*)scales);

    DataCopy(lgam, ggam[0], tile);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(gamf, lgam, RoundMode::CAST_NONE, tile);
    PipeBarrier<PIPE_V>();

    uint32_t bn = GetBlockNum();
    uint32_t chunk = (rows + bn - 1u) / bn;
    if (chunk > CHUNK_MAX) chunk = CHUNK_MAX;
    if (chunk == 0u) chunk = 1u;
    uint32_t stride = bn * chunk;
    for (uint32_t base = GetBlockIdx() * chunk; base < rows; base += stride) {
        uint32_t nr = rows - base;
        if (nr > chunk) nr = chunk;
        uint32_t elems = nr * tile;
        uint32_t off = base * tile;
        DataCopy(lproj, gproj[off], elems);
        DataCopy(lgate, ggate[off], elems);
        DataCopy(lres, gres[off], elems);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        Cast(f, lproj, RoundMode::CAST_NONE, elems);
        Cast(g, lgate, RoundMode::CAST_NONE, elems);
        Mul(f, f, g, elems);
        Cast(lgated, f, RoundMode::CAST_RINT, elems);
        Cast(f, lgated, RoundMode::CAST_NONE, elems);
        Cast(h, lres, RoundMode::CAST_NONE, elems);
        Add(f, f, h, elems);
        Cast(lhout, f, RoundMode::CAST_RINT, elems);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(ghout[off], lhout, elems);

        Mul(g, f, f, elems);
        for (uint32_t rr = 0; rr < nr; ++rr) {
            ReduceSum(r[rr * 8], g[rr * tile], g[rr * tile], tile);
        }
        SetFlag<HardEvent::V_S>(4);
        WaitFlag<HardEvent::V_S>(4);
        float inv[CHUNK_MAX];
        for (uint32_t rr = 0; rr < nr; ++rr) {
            inv[rr] = 1.0f / sqrt(r.GetValue(rr * 8) / tile + eps);
        }
        SetFlag<HardEvent::S_V>(5);
        WaitFlag<HardEvent::S_V>(5);
        for (uint32_t rr = 0; rr < nr; ++rr) {
            Muls(f[rr * tile], f[rr * tile], inv[rr], tile);
            Mul(g[rr * tile], f[rr * tile], gamf, tile);
        }
        Cast(lnorm, g, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        ApxMxQuant::MxQuantRowBF16(
            reinterpret_cast<__ubuf__ bfloat16_t*>(lnorm.GetPhyAddr()), elems,
            reinterpret_cast<__ubuf__ uint16_t*>(maxExp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(halfScale.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(lscale.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(lcode.GetPhyAddr()));
#endif
        SetFlag<HardEvent::V_MTE3>(2);
        WaitFlag<HardEvent::V_MTE3>(2);
        DataCopy(gc[base * (tile / 2)], lcode, nr * (tile / 2));
        DataCopy(gs[base * (tile / 32)], lscale, nr * (tile / 32));
        SetFlag<HardEvent::MTE3_V>(2);
        WaitFlag<HardEvent::MTE3_V>(2);
    }
    PipeBarrier<PIPE_ALL>();
}

extern "C" int launch_geglu_mx_quant(
    void* stream, void* x, void* codes, void* scales,
    uint32_t rows, uint32_t cols, uint32_t blocks)
{
    if (cols >= 8192u && cols % 8192u == 0u) {
        pi05_geglu_mx_quant_large<<<blocks, nullptr, stream>>>(
            (GM_ADDR)x, (GM_ADDR)codes, (GM_ADDR)scales, rows, cols);
    } else {
        pi05_geglu_mx_quant<<<blocks, nullptr, stream>>>(
            (GM_ADDR)x, (GM_ADDR)codes, (GM_ADDR)scales, rows, cols);
    }
    return 0;
}

extern "C" int launch_vit_gelu_pad_mx_quant(
    void* stream, void* x, void* codes, void* scales, uint32_t rows, uint32_t blocks)
{
    vit_gelu_pad_mx_quant<<<blocks, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)codes, (GM_ADDR)scales, rows);
    return 0;
}

extern "C" int launch_dit_gate_add_rmsnorm_mx_quant(
    void* stream, void* proj, void* gate, void* residual, void* gamma,
    void* hiddenOut, void* codes, void* scales, uint32_t rows, float eps, uint32_t blocks)
{
    dit_gate_add_rmsnorm_mx_quant<<<blocks, nullptr, stream>>>(
        (GM_ADDR)proj, (GM_ADDR)gate, (GM_ADDR)residual, (GM_ADDR)gamma,
        (GM_ADDR)hiddenOut, (GM_ADDR)codes, (GM_ADDR)scales, rows, eps);
    return 0;
}
