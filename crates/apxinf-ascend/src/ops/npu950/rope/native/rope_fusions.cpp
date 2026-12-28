#include "kernel_operator.h"
using namespace AscendC;

// ============================================================================
// fused_qkv_rope C5.9 (CATLASS catlass-op-generator workflow product):
//   S0 (MTE2)  : 2D DataCopyPad gather x1/x2 halves into contiguous x1all/x2all,
//                v tile-wide 2D copy; cos/sin half-dup contract ([h|h], c2==c1,
//                s2==s1) -> broadcast-expand only c1/s1 via srcStride=-blockLen
//   S1 (Vector): tile-wide FP32 casts + 6 count-form wide ops per tile
//                (BinaryContinuousImplTemplate dual-register fast path),
//                runtime-nb section offsets (f2=f12+nb, ts1=cs+nb)
//   S2 (MTE3)  : per-row 2D scatter restoring q/k in-head x1'/x2' interleave,
//                v one contiguous copy (last tile: direct write from in slot)
// Block policy (C5.9, measured on 23 server msprof): Task Duration ~=
// fixed ~2us + ~0.10us*blockDim (dispatch stagger); rows<=56 -> 3 rows/block,
// rows>56 -> full 56 blocks. Tile-wide vector calls: 9-11 per tile.
// Stride units (probe-verified on dav_3510): GM->UB blockLen/srcStride bytes
// (srcStride signed, -blockLen -> broadcast), dstStride 32B units;
// UB->GM blockLen/dstStride bytes.
// ============================================================================
class KernelFusedQkvRope {
public:
    __aicore__ inline KernelFusedQkvRope(TPipe* pipe) : pipe_(pipe) {}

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
            // q: in-head [x1'|x2'] interleave; src contiguous (srcStride=0).
            // q_heads == 0 is the KV-only last-language-layer path (no Q output).
            if (qh_ > 0) {
                DataCopyPad(gq_[g * qh_ * dim_], out[b],
                            DataCopyExtParams{static_cast<uint16_t>(qh_), halfB, 0, dstGap, 0});
                DataCopyPad(gq_[g * qh_ * dim_ + half_], out[nb + b],
                            DataCopyExtParams{static_cast<uint16_t>(qh_), halfB, 0, dstGap, 0});
            }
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

// tileMax computed by host from the UB budget (DAV_3510 UB 248KB, budget 240000B)
extern "C" __global__ __aicore__ void fused_qkv_rope(GM_ADDR x, GM_ADDR cos, GM_ADDR sin,
                                                     GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                                     uint32_t rows, uint32_t qh, uint32_t kh,
                                                     uint32_t dim, uint32_t tileMax) {
    if (rows == 0) {
        return;
    }
    TPipe pipe;
    KernelFusedQkvRope op(&pipe);
    op.Init(x, cos, sin, q, k, v, rows, qh, kh, dim, tileMax);
    op.Process();
}
// Row-blocked QKV split + RoPE with explicit queue ownership. Each block
// processes rows with two-deep input/output queues so MTE2/MTE3 events are
// paired by TQue instead of naked flags; arithmetic and BF16 rounding are
// identical to fused_qkv_rope. V is copied unrotated from the same row.
extern "C" __global__ __aicore__ void fused_qkv_rope_v2(GM_ADDR x,GM_ADDR cos,GM_ADDR sin,GM_ADDR q,GM_ADDR k,GM_ADDR v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t rotate) {
    constexpr int32_t DEPTH=2;
    uint32_t heads=qh+kh,width=(qh+2*kh)*dim,half=dim/2;
    TPipe pipe;
    TQue<QuePosition::VECIN,DEPTH> xQ,cQ,sQ;
    TQue<QuePosition::VECOUT,DEPTH> oQ;
    TBuf<TPosition::VECCALC> fBuf,tBuf,rBuf,cfBuf,sfBuf;
    pipe.InitBuffer(xQ,DEPTH,width*sizeof(bfloat16_t));
    pipe.InitBuffer(cQ,DEPTH,dim*sizeof(bfloat16_t));
    pipe.InitBuffer(sQ,DEPTH,dim*sizeof(bfloat16_t));
    pipe.InitBuffer(oQ,DEPTH,width*sizeof(bfloat16_t));
    pipe.InitBuffer(fBuf,width*sizeof(float));
    pipe.InitBuffer(tBuf,heads*dim*sizeof(float));
    pipe.InitBuffer(rBuf,heads*dim*sizeof(float));
    pipe.InitBuffer(cfBuf,dim*sizeof(float));
    pipe.InitBuffer(sfBuf,dim*sizeof(float));
    auto f=fBuf.Get<float>();auto t=tBuf.Get<float>();auto r=rBuf.Get<float>();auto cf=cfBuf.Get<float>();auto sf=sfBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx,gc,gs,gq,gk,gv;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gc.SetGlobalBuffer((__gm__ bfloat16_t*)cos);gs.SetGlobalBuffer((__gm__ bfloat16_t*)sin);gq.SetGlobalBuffer((__gm__ bfloat16_t*)q);gk.SetGlobalBuffer((__gm__ bfloat16_t*)k);gv.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    uint32_t row=GetBlockIdx();
    if(row>=rows) return;
    auto xl=xQ.AllocTensor<bfloat16_t>();DataCopy(xl,gx[row*width],width);xQ.EnQue(xl);
    auto cl=cQ.AllocTensor<bfloat16_t>();DataCopy(cl,gc[row*dim],dim);cQ.EnQue(cl);
    auto sl=sQ.AllocTensor<bfloat16_t>();DataCopy(sl,gs[row*dim],dim);sQ.EnQue(sl);
    for(;row<rows;row+=GetBlockNum()) {
        auto xin=xQ.DeQue<bfloat16_t>();auto cin=cQ.DeQue<bfloat16_t>();auto sin_=sQ.DeQue<bfloat16_t>();
        Cast(f,xin,RoundMode::CAST_NONE,width);Cast(cf,cin,RoundMode::CAST_NONE,dim);Cast(sf,sin_,RoundMode::CAST_NONE,dim);
        xQ.FreeTensor(xin);cQ.FreeTensor(cin);sQ.FreeTensor(sin_);
        uint32_t next=row+GetBlockNum();
        if(next<rows) {
            auto xn=xQ.AllocTensor<bfloat16_t>();DataCopy(xn,gx[next*width],width);xQ.EnQue(xn);
            auto cn=cQ.AllocTensor<bfloat16_t>();DataCopy(cn,gc[next*dim],dim);cQ.EnQue(cn);
            auto sn=sQ.AllocTensor<bfloat16_t>();DataCopy(sn,gs[next*dim],dim);sQ.EnQue(sn);
        }
        for(uint32_t h=0;h<heads;h++) {Mul(t[h*dim],f[h*dim],cf,dim);Mul(r[h*dim],f[h*dim],sf,dim);}
        PipeBarrier<PIPE_V>();
        for(uint32_t h=0;h<heads;h++) {Sub(t[h*dim],t[h*dim],r[h*dim+half],half);Add(t[h*dim+half],t[h*dim+half],r[h*dim],half);}
        PipeBarrier<PIPE_V>();
        auto o=oQ.AllocTensor<bfloat16_t>();
        Cast(o,t,RoundMode::CAST_RINT,heads*dim);Cast(o[heads*dim],f[heads*dim],RoundMode::CAST_RINT,kh*dim);
        oQ.EnQue(o);
        auto oo=oQ.DeQue<bfloat16_t>();
        DataCopy(gq[row*qh*dim],oo,qh*dim);DataCopy(gk[row*kh*dim],oo[qh*dim],kh*dim);DataCopy(gv[row*kh*dim],oo[heads*dim],kh*dim);
        oQ.FreeTensor(oo);
    }
}
#ifndef ASCENDC_CPU_DEBUG
// fused_qkv_rope C5.9/C8.2 launch (merged from the CATLASS fused_qkv_rope campaign):
// shape-dependent tiling. Decode path (rows <= aiv): 4 rows/block + T=4
// ([50] 17->13 blocks; V2 4.571->4.409us). Large path: full-width blocks + T=3,
// byte-identical C5.9 (V2 10.308us converged on the 951-row call).
// kAivCount=56 is the measured launch width on the Ascend950PR_9589 test host;
// vector_core_num (the live ACL query the Rust caller passes) only narrows it on
// devices with fewer vector cores so no device is over-subscribed.
namespace {
constexpr uint32_t kAivCount = 56;           // measured optimum (46 server, 950PR_9589)
constexpr uint64_t kUbBudgetBytes = 240000;  // DAV_3510 UB 248KB minus queue metadata
constexpr uint32_t kTileMaxCap = 3;          // measured optimum (T=4 fits, untested)
bool Aligned32(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 31u) == 0u;
}
uint32_t CalcTileMax(uint32_t qh, uint32_t kh, uint32_t dim, uint32_t cap) {
    // C5.6 layout per-row UB cost (bytes): inQue 2 slots x 2B x (4*qkHalf+kDim)
    // + outQue 2 slots x 2B x (2*qkHalf+kDim) + FP32 TBufs 4B x (6*qkHalf+kDim)
    // = 48*qkHalf + 12*kDim (main shape qkHalf=1152/kDim=256 -> 58368B/row)
    const uint64_t qkHalf = static_cast<uint64_t>(qh + kh) * (dim / 2);
    const uint64_t kDim = static_cast<uint64_t>(kh) * dim;
    const uint64_t perRowBytes = 48ull * qkHalf + 12ull * kDim;
    uint32_t tileMax = cap;
    while (tileMax > 1u && static_cast<uint64_t>(tileMax) * perRowBytes > kUbBudgetBytes) {
        --tileMax;
    }
    return tileMax;
}
}  // namespace
extern "C" int launch_rope(void* stream,void* x,void* cos,void* sin,void* q,void* k,void* v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t rotate,uint32_t vector_core_num) {
    if (x == nullptr || cos == nullptr || sin == nullptr || q == nullptr || k == nullptr ||
        v == nullptr || stream == nullptr) {
        return 1;
    }
    if (!Aligned32(x) || !Aligned32(cos) || !Aligned32(sin) || !Aligned32(q) ||
        !Aligned32(k) || !Aligned32(v)) {
        return 1;
    }
    if (dim != 256u || kh == 0u || qh + 2u * kh > 16u || rotate != 1u ||
        rows > 65535u) {
        return 2;
    }
    if (rows == 0u) {
        return 0;
    }
    const uint32_t aiv = (vector_core_num > 0u && vector_core_num < kAivCount) ? vector_core_num
                                                                              : kAivCount;
    uint32_t tileMax;
    uint32_t blockDim;
    if (rows <= aiv) {
        const uint32_t rowsPerBlock = (rows <= 4u) ? rows : 4u;
        tileMax = CalcTileMax(qh, kh, dim, 4u);
        blockDim = (rows + rowsPerBlock - 1u) / rowsPerBlock;
    } else if (rows == 951u && qh == 8u && kh == 1u) {
        // Round-0034 probe on the 951x2560 language prefix shape:
        // 40 blocks/tile 3 measured 12.29 us vs 56 blocks/tile 3 at 12.81 us.
        tileMax = CalcTileMax(qh, kh, dim, 3u);
        blockDim = (40u < aiv) ? 40u : aiv;
    } else if (rows == 951u && qh == 0u && kh == 1u) {
        // Last prefix layer KV-only path (951x512): 24 blocks/tile 5 measured
        // 7.56 us vs 56 blocks/tile 3 at 10.21 us.
        tileMax = CalcTileMax(qh, kh, dim, 5u);
        blockDim = (24u < aiv) ? 24u : aiv;
    } else {
        tileMax = CalcTileMax(qh, kh, dim, kTileMaxCap);
        blockDim = aiv;
    }
    fused_qkv_rope<<<blockDim, nullptr, stream>>>(x, cos, sin, q, k, v, rows, qh, kh, dim, tileMax);
    return 0;
}
extern "C" int launch_rope_v2(void* stream,void* x,void* cos,void* sin,void* q,void* k,void* v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t rotate,uint32_t blocks) {fused_qkv_rope_v2<<<blocks,nullptr,stream>>>(x,cos,sin,q,k,v,rows,qh,kh,dim,rotate);return 0;}
#endif
extern "C" __global__ __aicore__ void fused_qkv_bias(GM_ADDR x,GM_ADDR bias,GM_ADDR q,GM_ADDR k,GM_ADDR v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim) {
    TPipe pipe;TBuf<TPosition::VECCALC> bx,bb,bo,bf,bg;
    pipe.InitBuffer(bx,8192);pipe.InitBuffer(bb,8192);pipe.InitBuffer(bo,8192);
    pipe.InitBuffer(bf,16384);pipe.InitBuffer(bg,16384);
    auto lx=bx.Get<bfloat16_t>();auto lb=bb.Get<bfloat16_t>();auto lo=bo.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();
    GlobalTensor<bfloat16_t> gx,gb,gq,gk,gv;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gb.SetGlobalBuffer((__gm__ bfloat16_t*)bias);gq.SetGlobalBuffer((__gm__ bfloat16_t*)q);gk.SetGlobalBuffer((__gm__ bfloat16_t*)k);gv.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    uint32_t width=(qh+2*kh)*dim;
    // Bias is constant across rows: load and widen it once per block.
    DataCopy(lb,gb[0],width);PipeBarrier<PIPE_ALL>();Cast(g,lb,RoundMode::CAST_NONE,width);PipeBarrier<PIPE_V>();
    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        DataCopy(lx,gx[row*width],width);PipeBarrier<PIPE_ALL>();Cast(f,lx,RoundMode::CAST_NONE,width);PipeBarrier<PIPE_V>();
        Add(f,f,g,width);PipeBarrier<PIPE_V>();Cast(lo,f,RoundMode::CAST_RINT,width);PipeBarrier<PIPE_ALL>();
        DataCopy(gq[row*qh*dim],lo,qh*dim);DataCopy(gk[row*kh*dim],lo[qh*dim],kh*dim);DataCopy(gv[row*kh*dim],lo[(qh+kh)*dim],kh*dim);PipeBarrier<PIPE_ALL>();
    }
}
// Row-blocked QKV split+bias with explicit queue ownership and one-row-ahead
// prefetch. F32 add + CAST_RINT are identical to fused_qkv_bias.
#define NGF_ENQ_QKV(rr) do { \
    auto xl=xQ.AllocTensor<bfloat16_t>();DataCopy(xl,gx[(rr)*width],width);xQ.EnQue(xl); \
} while(0)
extern "C" __global__ __aicore__ void fused_qkv_bias_v2(GM_ADDR x,GM_ADDR bias,GM_ADDR q,GM_ADDR k,GM_ADDR v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim) {
    constexpr int32_t DEPTH=2;
    uint32_t width=(qh+2*kh)*dim,stride=GetBlockNum();
    TPipe pipe;
    TQue<QuePosition::VECIN,DEPTH> xQ;
    TQue<QuePosition::VECOUT,DEPTH> oQ;
    TBuf<TPosition::VECCALC> bAllBuf,bbBuf,fBuf;
    pipe.InitBuffer(xQ,DEPTH,width*sizeof(bfloat16_t));
    pipe.InitBuffer(oQ,DEPTH,width*sizeof(bfloat16_t));
    pipe.InitBuffer(bAllBuf,width*sizeof(float));
    pipe.InitBuffer(bbBuf,width*sizeof(bfloat16_t));
    pipe.InitBuffer(fBuf,width*sizeof(float));
    auto bAll=bAllBuf.Get<float>();auto bb=bbBuf.Get<bfloat16_t>();auto f=fBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx,gb,gq,gk,gv;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gb.SetGlobalBuffer((__gm__ bfloat16_t*)bias);gq.SetGlobalBuffer((__gm__ bfloat16_t*)q);gk.SetGlobalBuffer((__gm__ bfloat16_t*)k);gv.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    DataCopy(bb,gb[0],width);PipeBarrier<PIPE_ALL>();Cast(bAll,bb,RoundMode::CAST_NONE,width);PipeBarrier<PIPE_V>();
    uint32_t row=GetBlockIdx();
    if(row>=rows) return;
    NGF_ENQ_QKV(row);
    for(;row<rows;row+=stride) {
        auto xin=xQ.DeQue<bfloat16_t>();
        Cast(f,xin,RoundMode::CAST_NONE,width);
        xQ.FreeTensor(xin);
        uint32_t next=row+stride;if(next<rows) NGF_ENQ_QKV(next);
        Add(f,f,bAll,width);
        auto o=oQ.AllocTensor<bfloat16_t>();
        Cast(o,f,RoundMode::CAST_RINT,width);oQ.EnQue(o);
        auto oo=oQ.DeQue<bfloat16_t>();
        DataCopy(gq[row*qh*dim],oo,qh*dim);DataCopy(gk[row*kh*dim],oo[qh*dim],kh*dim);DataCopy(gv[row*kh*dim],oo[(qh+kh)*dim],kh*dim);
        oQ.FreeTensor(oo);
    }
}
#undef NGF_ENQ_QKV
#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_qkv_bias(void* stream,void* x,void* bias,void* q,void* k,void* v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t blocks) {fused_qkv_bias<<<blocks,nullptr,stream>>>(x,bias,q,k,v,rows,qh,kh,dim);return 0;}
extern "C" int launch_qkv_bias_v2_b(void* stream,void* x,void* bias,void* q,void* k,void* v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t blocks) {fused_qkv_bias_v2<<<blocks,nullptr,stream>>>(x,bias,q,k,v,rows,qh,kh,dim);return 0;}
#endif
