#include "kernel_operator.h"
using namespace AscendC;
// Each intermediate cast preserves the BF16 rounding of the original primitives.
extern "C" __global__ __aicore__ void fused_pointwise(GM_ADDR x,GM_ADDR style,GM_ADDR y,GM_ADDR out,uint32_t rows,uint32_t cols,uint32_t mode) {
    // NOTE (iter_2): hoisting the row-invariant `style` segment out of this loop was tried and
    // REVERTED. It removed 2 KB of per-row traffic but cost +0.06 us/launch (median 5.562 ->
    // 5.622 over 1080 launches): the style load used to overlap the x/y DataCopy batch, while a
    // hoisted variant needs a serialising Cast pass before the loop. Kept as-is.
    TPipe pipe;TBuf<TPosition::VECCALC> bx,bs,by,bout,bf,bg,bh;
    pipe.InitBuffer(bx,8192);pipe.InitBuffer(bs,8192);pipe.InitBuffer(by,8192);pipe.InitBuffer(bout,8192);
    pipe.InitBuffer(bf,16384);pipe.InitBuffer(bg,16384);pipe.InitBuffer(bh,16384);
    auto lx=bx.Get<bfloat16_t>();auto ls=bs.Get<bfloat16_t>();auto ly=by.Get<bfloat16_t>();auto lo=bout.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();auto h=bh.Get<float>();
    GlobalTensor<bfloat16_t> gx,gs,gy,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gs.SetGlobalBuffer((__gm__ bfloat16_t*)style);gy.SetGlobalBuffer((__gm__ bfloat16_t*)y);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        uint32_t off=row*cols;
        DataCopy(lx,gx[off],cols);DataCopy(ls,gs[2*cols],cols);DataCopy(ly,gy[off],cols);
        PipeBarrier<PIPE_ALL>();Cast(f,lx,RoundMode::CAST_NONE,cols);Cast(g,ls,RoundMode::CAST_NONE,cols);
        PipeBarrier<PIPE_V>();Mul(h,f,g,cols);PipeBarrier<PIPE_V>();Cast(lo,h,RoundMode::CAST_RINT,cols);
        PipeBarrier<PIPE_V>();Cast(h,lo,RoundMode::CAST_NONE,cols);Cast(g,ly,RoundMode::CAST_NONE,cols);
        PipeBarrier<PIPE_V>();Add(f,h,g,cols);PipeBarrier<PIPE_V>();Cast(lo,f,RoundMode::CAST_RINT,cols);
        PipeBarrier<PIPE_ALL>();DataCopy(go[off],lo,cols);PipeBarrier<PIPE_ALL>();
    }
}
#if defined(APXINF_FUSIONS_ASCEND_950)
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
#else
extern "C" __global__ __aicore__ void fused_qkv_rope(GM_ADDR x,GM_ADDR cos,GM_ADDR sin,GM_ADDR q,GM_ADDR k,GM_ADDR v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t rotate) {
    TPipe pipe;TBuf<TPosition::VECCALC> bx,bc,bs,bo,bf,bg,bh,bi,bx2,bc2,bs2;
    pipe.InitBuffer(bx,8192);pipe.InitBuffer(bc,512);pipe.InitBuffer(bs,512);pipe.InitBuffer(bo,8192);
    // iter_7: second bf16 staging set for the x/cos/sin prefetch (double buffering, only the
    // MTE2 side). UB cost is 5120+512+512 = 6 KB; this kernel is memory-bound with 17 rounds per
    // core on the 951-row call, which is where the prefetch actually pays.
    pipe.InitBuffer(bx2,8192);pipe.InitBuffer(bc2,512);pipe.InitBuffer(bs2,512);
    pipe.InitBuffer(bf,16384);pipe.InitBuffer(bg,1024);pipe.InitBuffer(bh,1024);pipe.InitBuffer(bi,16384);
    auto lx=bx.Get<bfloat16_t>();auto lc=bc.Get<bfloat16_t>();auto ls=bs.Get<bfloat16_t>();auto lo=bo.Get<bfloat16_t>();
    auto lx2=bx2.Get<bfloat16_t>();auto lc2=bc2.Get<bfloat16_t>();auto ls2=bs2.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto c=bg.Get<float>();auto s=bh.Get<float>();auto tmp=bi.Get<float>();
    GlobalTensor<bfloat16_t> gx,gc,gs,gq,gk,gv;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gc.SetGlobalBuffer((__gm__ bfloat16_t*)cos);gs.SetGlobalBuffer((__gm__ bfloat16_t*)sin);gq.SetGlobalBuffer((__gm__ bfloat16_t*)q);gk.SetGlobalBuffer((__gm__ bfloat16_t*)k);gv.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    uint32_t heads=qh+2*kh,width=heads*dim;
    // iter_7: prefetch pattern from ascendc-performance-best-practices/
    // elementwise/double_buffer_design.md §4.2 -- CopyIn(i+1); Compute(i); CopyOut(i-1).
    // Only the MTE2 side is doubled: the store side already runs after a PIPE_ALL that the next
    // iteration's load would have waited on anyway, and doubling it cost more UB than it bought.
    //
    // `p`/`q` alternate between the two staging sets. The prefetch of the NEXT row is issued
    // before the current row's vector work, so MTE2 (which was idling ~80% of the time at the
    // measured 18.4% bandwidth utilisation) overlaps with the rope arithmetic.
    auto lxP  = lx;  auto lcP  = lc;  auto lsP  = ls;      // ping  (row i)
    auto lxQ  = lx2; auto lcQ  = lc2; auto lsQ  = ls2;     // pong  (row i+1)
    (void)lxQ;(void)lcQ;(void)lsQ;
    // The prefetch only pays when a core runs enough rounds to build a pipeline. The 951-row
    // call runs 17 rounds and gains 16.5%; the 50-row call runs 1.6 rounds, cannot overlap, and
    // measured 1.8% slower with the second buffer in place. So gate on rounds-per-core.
    uint32_t rounds=(rows+GetBlockNum()-1)/GetBlockNum();
    if(rounds<8) {
        for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
            DataCopy(lx,gx[row*width],width);DataCopy(lc,gc[row*dim],dim);DataCopy(ls,gs[row*dim],dim);PipeBarrier<PIPE_ALL>();
            Cast(f,lx,RoundMode::CAST_NONE,width);Cast(c,lc,RoundMode::CAST_NONE,dim);Cast(s,ls,RoundMode::CAST_NONE,dim);PipeBarrier<PIPE_V>();
            for(uint32_t h=0;h<qh+kh;h++) Mul(tmp[h*dim],f[h*dim],c,dim);
            PipeBarrier<PIPE_V>();
            for(uint32_t h=0;h<qh+kh;h++) {Mul(f[h*dim],f[h*dim],s,dim);}
            PipeBarrier<PIPE_V>();
            for(uint32_t h=0;h<qh+kh;h++) {Sub(tmp[h*dim],tmp[h*dim],f[h*dim+dim/2],dim/2);Add(tmp[h*dim+dim/2],tmp[h*dim+dim/2],f[h*dim],dim/2);}
            PipeBarrier<PIPE_V>();Cast(lo,tmp,RoundMode::CAST_RINT,(qh+kh)*dim);Cast(lo[(qh+kh)*dim],f[(qh+kh)*dim],RoundMode::CAST_RINT,kh*dim);PipeBarrier<PIPE_ALL>();
            DataCopy(gq[row*qh*dim],lo,qh*dim);DataCopy(gk[row*kh*dim],lo[qh*dim],kh*dim);DataCopy(gv[row*kh*dim],lo[(qh+kh)*dim],kh*dim);PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    // Prime the ping set with the first row this core owns.
    uint32_t first=GetBlockIdx();
    if(first<rows) { DataCopy(lxP,gx[first*width],width);DataCopy(lcP,gc[first*dim],dim);DataCopy(lsP,gs[first*dim],dim); }
    PipeBarrier<PIPE_ALL>();
    bool even=true;
    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        auto curX = even?lxP:lxQ, curC = even?lcP:lcQ, curS = even?lsP:lsQ;
        auto nxtX = even?lxQ:lxP, nxtC = even?lcQ:lcP, nxtS = even?lsQ:lsP;
        // Issue the next row's load first: MTE2 runs while the vector below works on `cur`.
        uint32_t nrow=row+GetBlockNum();
        if(nrow<rows) { DataCopy(nxtX,gx[nrow*width],width);DataCopy(nxtC,gc[nrow*dim],dim);DataCopy(nxtS,gs[nrow*dim],dim); }
        Cast(f,curX,RoundMode::CAST_NONE,width);Cast(c,curC,RoundMode::CAST_NONE,dim);Cast(s,curS,RoundMode::CAST_NONE,dim);PipeBarrier<PIPE_V>();
        for(uint32_t h=0;h<qh+kh;h++) Mul(tmp[h*dim],f[h*dim],c,dim);
        PipeBarrier<PIPE_V>();
        for(uint32_t h=0;h<qh+kh;h++) {Mul(f[h*dim],f[h*dim],s,dim);}
        PipeBarrier<PIPE_V>();
        for(uint32_t h=0;h<qh+kh;h++) {Sub(tmp[h*dim],tmp[h*dim],f[h*dim+dim/2],dim/2);Add(tmp[h*dim+dim/2],tmp[h*dim+dim/2],f[h*dim],dim/2);}
        PipeBarrier<PIPE_V>();Cast(lo,tmp,RoundMode::CAST_RINT,(qh+kh)*dim);Cast(lo[(qh+kh)*dim],f[(qh+kh)*dim],RoundMode::CAST_RINT,kh*dim);PipeBarrier<PIPE_ALL>();
        DataCopy(gq[row*qh*dim],lo,qh*dim);DataCopy(gk[row*kh*dim],lo[qh*dim],kh*dim);DataCopy(gv[row*kh*dim],lo[(qh+kh)*dim],kh*dim);
        // iter_13: the trailing PIPE_ALL that used to sit here drained MTE3 before the next
        // row began. The next iteration opens with its own loads into the *other* staging set
        // and only reads `lo` again after a PIPE_ALL of its own, so the drain is redundant --
        // same shape as the iter_6 win on fused_adarms_gate. Only the last iteration needs it.
        even=!even;
    }
    PipeBarrier<PIPE_ALL>();
}
#endif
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
// NOTE (iter_2): deriving this block count from the row count (50 rows -> 50 blocks) was tried
// and REVERTED. It made the kernel 27.3% SLOWER (5.57 -> 7.08 us/launch over 1080 launches)
// because the loop is serialised by PipeBarrier<PIPE_ALL> (offered-load-factor ~1.0): more
// blocks add launch and UB contention without shortening any critical path. 24 blocks already
// spread 50 rows as 2-3 rows each, which is enough. The bottleneck is the PIPE_ALL
// serialisation, not occupancy.
extern "C" int launch_pointwise(void* stream,void* x,void* style,void* y,void* out,uint32_t rows,uint32_t cols,uint32_t mode) {fused_pointwise<<<24,nullptr,stream>>>(x,style,y,out,rows,cols,mode);return 0;}
#if defined(APXINF_FUSIONS_ASCEND_950)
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
    if (dim != 256u || qh == 0u || kh == 0u || qh + 2u * kh > 16u || rotate != 1u ||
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
    } else {
        tileMax = CalcTileMax(qh, kh, dim, kTileMaxCap);
        blockDim = aiv;
    }
    fused_qkv_rope<<<blockDim, nullptr, stream>>>(x, cos, sin, q, k, v, rows, qh, kh, dim, tileMax);
    return 0;
}
#else
static constexpr uint32_t kRowsAboveCap = 15u;
static constexpr uint32_t kSmallFloor = 32u;
static inline uint32_t blocks_for_rows(uint32_t rows, uint32_t vector_core_num) {
    if (rows == 0u) return 1u;
    if (vector_core_num == 0u) return 1u;
    const uint32_t cap = vector_core_num;
    uint32_t blocks = (rows + kRowsAboveCap - 1u) / kRowsAboveCap;
    if (rows < cap && blocks < kSmallFloor) blocks = kSmallFloor;
    if (blocks > cap) blocks = cap;
    return blocks;
}
extern "C" int launch_rope(void* stream,void* x,void* cos,void* sin,void* q,void* k,void* v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t rotate,uint32_t vector_core_num) {fused_qkv_rope<<<blocks_for_rows(rows,vector_core_num),nullptr,stream>>>(x,cos,sin,q,k,v,rows,qh,kh,dim,rotate);return 0;}
#endif
extern "C" int launch_rope_v2(void* stream,void* x,void* cos,void* sin,void* q,void* k,void* v,uint32_t rows,uint32_t qh,uint32_t kh,uint32_t dim,uint32_t rotate,uint32_t blocks) {fused_qkv_rope_v2<<<blocks,nullptr,stream>>>(x,cos,sin,q,k,v,rows,qh,kh,dim,rotate);return 0;}
#endif
extern "C" __global__ __aicore__ void fused_adarms(GM_ADDR x,GM_ADDR style,GM_ADDR out,uint32_t rows,uint32_t cols,float eps) {
    // iter_2: `style` is an invariant of the row loop (the Rust caller passes one fixed
    // modulation buffer per launch and `cols` is always 1024). The kernel used to reload both
    // of its halves for every row -- 4 KB of the 6 KB moved per row was the same data. Both
    // halves are now fetched and widened once before the loop; the per-row traffic drops to
    // x alone (2 KB).
    //
    // Rounding points are untouched: every CAST_RINT / CAST_NONE pair below is kept in the same
    // order and on the same values as before.
    TPipe pipe;TBuf<TPosition::VECCALC> bx,bs,bo,bf,bg,bh,br,bt;
    pipe.InitBuffer(bx,2048);pipe.InitBuffer(bs,4096);pipe.InitBuffer(bo,2048);pipe.InitBuffer(bf,4096);pipe.InitBuffer(bg,4096);pipe.InitBuffer(bh,4096);pipe.InitBuffer(br,4096);pipe.InitBuffer(bt,4096);
    auto lx=bx.Get<bfloat16_t>();auto ls=bs.Get<bfloat16_t>();auto lo=bo.Get<bfloat16_t>();auto f=bf.Get<float>();auto g=bg.Get<float>();auto h=bh.Get<float>();auto r=br.Get<float>();auto t=bt.Get<float>();
    GlobalTensor<bfloat16_t> gx,gs,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gs.SetGlobalBuffer((__gm__ bfloat16_t*)style);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    // style = [scale(cols) | shift(cols)]; widen both once, keep them in g and t.
    DataCopy(ls,gs,cols);DataCopy(ls[cols],gs[cols],cols);PipeBarrier<PIPE_ALL>();
    Cast(g,ls,RoundMode::CAST_NONE,cols);Cast(t,ls[cols],RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        DataCopy(lx,gx[row*cols],cols);PipeBarrier<PIPE_ALL>();
        Cast(f,lx,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mul(h,f,f,cols);PipeBarrier<PIPE_V>();ReduceSum(r,h,h,cols);PipeBarrier<PIPE_V>();
        float denom=r.GetValue(0)/cols+eps;float inv=1.0f/sqrt(denom);
        Muls(f,f,inv,cols);PipeBarrier<PIPE_V>();Cast(lo,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();Cast(f,lo,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mul(h,f,g,cols);PipeBarrier<PIPE_V>();Cast(lo,h,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();Cast(h,lo,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();Add(h,h,f,cols);PipeBarrier<PIPE_V>();Cast(lo,h,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();Cast(h,lo,RoundMode::CAST_NONE,cols);
        Add(f,h,t,cols);PipeBarrier<PIPE_V>();Cast(lo,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_ALL>();DataCopy(go[row*cols],lo,cols);PipeBarrier<PIPE_ALL>();
    }
}
#ifndef ASCENDC_CPU_DEBUG
// NOTE (iter_2): same experiment and same negative result as launch_pointwise (+18.9%:
// 6.32 -> 7.52 us/launch). Block count left at 24.
extern "C" int launch_adarms(void* stream,void* x,void* style,void* out,uint32_t rows,uint32_t cols,float eps) {fused_adarms<<<24,nullptr,stream>>>(x,style,out,rows,cols,eps);return 0;}
#endif

// iter_4: `ada_gate_residual_rms_norm` runs exactly these two kernels back to back:
//
//     fused_pointwise : hidden     = bf16(x * gate) + residual
//     fused_adarms    : normalized = rms_norm(hidden) * scale + shift
//
// `hidden` is also returned to the caller, so this kernel writes BOTH outputs. It does the work
// of the two kernels in one launch, and `hidden` never leaves UB on its way into the norm.
//
// The rounding points are the important part and are replayed exactly:
//   * `x * gate` is rounded to bf16 (CAST_RINT) before `+ residual`, and the sum is rounded to
//     bf16 again when it is stored -- that stored bf16 value is what the norm must consume.
//   * the norm therefore runs on `Cast(lo, hidden_f32, CAST_RINT)` widened back, NOT on the fp32
//     sum, otherwise the reduction input would differ from the two-kernel path.
//   * scale/shift keep their own CAST_RINT / CAST_NONE pairs, and ReduceSum keeps its position.
//
// Buffers: bx/by bf16 in, bo/bo2 bf16 out (hidden, normalized), lg bf16 staging for gate/scale,
// and five fp32 scratch buffers.
extern "C" __global__ __aicore__ void fused_adarms_gate(GM_ADDR x,GM_ADDR residual,GM_ADDR gate_style,
                                                        GM_ADDR style,GM_ADDR hidden,GM_ADDR out,
                                                        uint32_t rows,uint32_t cols,float eps) {
    // bf16 staging: two inputs, two outputs, plus one reused for the three invariant segments.
    TPipe pipe;
    TBuf<TPosition::VECCALC> bx,by,bo,bo2,bst,bst2,bst3;
    // fp32 scratch, each with a single job for the whole loop:
    //   f   = x (then hidden, then the norm result)   g   = gate (loop invariant)
    //   r   = residual                                sc  = norm scale (loop invariant)
    //   sh  = norm shift (loop invariant)             sq  = x*x for the reduction
    //   red = reduction result
    TBuf<TPosition::VECCALC> bf,bg,br,bsc,bsh,bsq,bred;
    pipe.InitBuffer(bx,2048);pipe.InitBuffer(by,2048);pipe.InitBuffer(bo,2048);
    pipe.InitBuffer(bo2,2048);pipe.InitBuffer(bst,2048);pipe.InitBuffer(bst2,2048);pipe.InitBuffer(bst3,2048);
    pipe.InitBuffer(bf,4096);pipe.InitBuffer(bg,4096);pipe.InitBuffer(br,4096);
    pipe.InitBuffer(bsc,4096);pipe.InitBuffer(bsh,4096);pipe.InitBuffer(bsq,4096);pipe.InitBuffer(bred,4096);
    auto lx=bx.Get<bfloat16_t>();auto ly=by.Get<bfloat16_t>();auto lh=bo.Get<bfloat16_t>();
    auto ln=bo2.Get<bfloat16_t>();auto lt=bst.Get<bfloat16_t>();
    auto st2=bst2.Get<bfloat16_t>();auto st3=bst3.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();auto r=br.Get<float>();
    auto sc=bsc.Get<float>();auto sh=bsh.Get<float>();auto sq=bsq.Get<float>();auto red=bred.Get<float>();

    GlobalTensor<bfloat16_t> GX,GY,GG,GS,GH,GO;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate_style);
    GS.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    GO.SetGlobalBuffer((__gm__ bfloat16_t*)out);

    // Invariants, fetched and widened once: the gate (third segment of gate_style) and the norm's
    // scale/shift. All three are identical for every row.
    // One staging buffer per segment: the three DataCopies are MTE2 work and would otherwise
    // race on a shared buffer. Keep them separate, then widen all three.
    DataCopy(lt,GG[2*cols],cols);DataCopy(st2,GS,cols);DataCopy(st3,GS[cols],cols);PipeBarrier<PIPE_ALL>();
    Cast(g,lt,RoundMode::CAST_NONE,cols);Cast(sc,st2,RoundMode::CAST_NONE,cols);Cast(sh,st3,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();

    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        uint32_t off=row*cols;
        // --- fused_pointwise: hidden = bf16( bf16(x*gate) + residual ) ---
        DataCopy(lx,GX[off],cols);DataCopy(ly,GY[off],cols);PipeBarrier<PIPE_ALL>();
        Cast(f,lx,RoundMode::CAST_NONE,cols);Cast(r,ly,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mul(f,f,g,cols);PipeBarrier<PIPE_V>();
        Cast(lh,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();Cast(f,lh,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Add(f,f,r,cols);PipeBarrier<PIPE_V>();Cast(lt,f,RoundMode::CAST_RINT,cols);
        // `hidden` is a real output; it gets its own bf16 buffer (`lt`) so the norm below can
        // reuse `lh` without touching the bytes that are still being stored.
        // NOTE (iter_6): dropping the PIPE_ALL pair around this store and keeping only PIPE_V
        // was tried and REVERTED. `lt` is reused by the very next statement (`Cast(f,lt,...)`
        // feeding the reduction), so `lt` is overwritten by Vector work that the store has not
        // finished reading yet; the unit test caught it immediately with matched_ratio 0.0156
        // on `hidden`. Extending the life of `lt` by giving it a second buffer would be the way
        // to relax this, but that costs another 2 KB of UB per block for a fence that the
        // profile does not show as dominant.
        // iter_12: the store of `hidden` used to sit here behind a PIPE_ALL pair, because the
        // norm below re-read `lt` (Cast(f,lt,...)) and would have raced the MTE3 that is still
        // draining it. `f` already holds exactly the fp32 value that was rounded into `lt`, so
        // rounding it again with CAST_RINT produces the identical bits without touching `lt`.
        // The norm therefore no longer reads `lt`, the store is free to move to the tail of the
        // loop body, and both stores overlap the next iteration's load.
        Cast(lh,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();
        Cast(f,lh,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mul(sq,f,f,cols);PipeBarrier<PIPE_V>();ReduceSum(red,sq,sq,cols);PipeBarrier<PIPE_V>();
        float denom=red.GetValue(0)/cols+eps;float inv=1.0f/sqrt(denom);
        Muls(f,f,inv,cols);PipeBarrier<PIPE_V>();
        Cast(lh,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();Cast(f,lh,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mul(sq,f,sc,cols);PipeBarrier<PIPE_V>();
        Cast(lh,sq,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();Cast(sq,lh,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Add(sq,sq,f,cols);PipeBarrier<PIPE_V>();
        Cast(lh,sq,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();Cast(sq,lh,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Add(f,sq,sh,cols);PipeBarrier<PIPE_V>();Cast(ln,f,RoundMode::CAST_RINT,cols);
        // iter_6: only one barrier here. The old code drained every pipe twice around this
        // store (PIPE_ALL, DataCopy, PIPE_ALL); the trailing one is redundant because the
        // next iteration opens with its own PIPE_ALL after the x/residual copy, which
        // already waits for this MTE3 to land. The final block still needs a drain, so a
        // single PIPE_ALL sits after the loop.
        // Both stores issued together at the tail: `lt` and `ln` are no longer read after this.
        PipeBarrier<PIPE_ALL>();DataCopy(GH[off],lt,cols);DataCopy(GO[off],ln,cols);
    }
    PipeBarrier<PIPE_ALL>();
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_adarms_gate(void* stream,void* x,void* residual,void* gate_style,void* style,
                                  void* hidden,void* out,uint32_t rows,uint32_t cols,float eps) {
    fused_adarms_gate<<<24,nullptr,stream>>>(x,residual,gate_style,style,hidden,out,rows,cols,eps);return 0;}
#endif

#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void geglu_small_output(GM_ADDR x,GM_ADDR out,uint32_t rows,uint32_t cols) {
    constexpr uint32_t tile=4096;
    TPipe pipe;TBuf<TPosition::VECCALC> ba,bb,bo,bf,bg,bh;
    pipe.InitBuffer(ba,tile*2);pipe.InitBuffer(bb,tile*2);pipe.InitBuffer(bo,tile*2);
    pipe.InitBuffer(bf,tile*4);pipe.InitBuffer(bg,tile*4);pipe.InitBuffer(bh,tile*4);
    auto a=ba.Get<bfloat16_t>();auto b=bb.Get<bfloat16_t>();auto o=bo.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();auto h=bh.Get<float>();
    GlobalTensor<bfloat16_t> gx,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    uint32_t chunks=cols/tile;
    for(uint32_t chunk=GetBlockIdx();chunk<rows*chunks;chunk+=GetBlockNum()) {
        uint32_t row=chunk/chunks,col=(chunk%chunks)*tile;
        DataCopy(a,gx[row*2*cols+col],tile);DataCopy(b,gx[row*2*cols+cols+col],tile);PipeBarrier<PIPE_ALL>();
        Cast(f,a,RoundMode::CAST_NONE,tile);Cast(g,b,RoundMode::CAST_NONE,tile);PipeBarrier<PIPE_V>();
        Mul(h,g,g,tile);PipeBarrier<PIPE_V>();Mul(h,h,g,tile);PipeBarrier<PIPE_V>();Muls(h,h,0.044715f,tile);PipeBarrier<PIPE_V>();Add(h,h,g,tile);PipeBarrier<PIPE_V>();Muls(h,h,-1.5957691216057308f,tile);PipeBarrier<PIPE_V>();Exp(h,h,tile);PipeBarrier<PIPE_V>();Adds(h,h,1.0f,tile);PipeBarrier<PIPE_V>();Div(g,g,h,tile);PipeBarrier<PIPE_V>();Mul(f,f,g,tile);PipeBarrier<PIPE_V>();Cast(o,f,RoundMode::CAST_RINT,tile);PipeBarrier<PIPE_ALL>();DataCopy(go[row*cols+col],o,tile);PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void geglu_single_output(GM_ADDR x,GM_ADDR out,uint32_t rows,uint32_t cols) {
    constexpr uint32_t tile=8192;
    TPipe pipe;TBuf<TPosition::VECCALC> ba,bb,bo,bf,bg,bh;
    pipe.InitBuffer(ba,tile*2);pipe.InitBuffer(bb,tile*2);pipe.InitBuffer(bo,tile*2);
    pipe.InitBuffer(bf,tile*4);pipe.InitBuffer(bg,tile*4);pipe.InitBuffer(bh,tile*4);
    auto a=ba.Get<bfloat16_t>();auto b=bb.Get<bfloat16_t>();auto o=bo.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();auto h=bh.Get<float>();
    GlobalTensor<bfloat16_t> gx,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    uint32_t chunks=cols/tile;
    for(uint32_t chunk=GetBlockIdx();chunk<rows*chunks;chunk+=GetBlockNum()) {
        uint32_t row=chunk/chunks,col=(chunk%chunks)*tile;
        DataCopy(a,gx[row*2*cols+col],tile);DataCopy(b,gx[row*2*cols+cols+col],tile);PipeBarrier<PIPE_ALL>();
        Cast(f,a,RoundMode::CAST_NONE,tile);Cast(g,b,RoundMode::CAST_NONE,tile);PipeBarrier<PIPE_V>();
        Mul(h,g,g,tile);PipeBarrier<PIPE_V>();Mul(h,h,g,tile);PipeBarrier<PIPE_V>();Muls(h,h,0.044715f,tile);PipeBarrier<PIPE_V>();Add(h,h,g,tile);PipeBarrier<PIPE_V>();Muls(h,h,-1.5957691216057308f,tile);PipeBarrier<PIPE_V>();Exp(h,h,tile);PipeBarrier<PIPE_V>();Adds(h,h,1.0f,tile);PipeBarrier<PIPE_V>();Div(g,g,h,tile);PipeBarrier<PIPE_V>();Mul(f,f,g,tile);PipeBarrier<PIPE_V>();Cast(o,f,RoundMode::CAST_RINT,tile);PipeBarrier<PIPE_ALL>();DataCopy(go[row*cols+col],o,tile);
        // iter_14: the trailing PIPE_ALL is redundant -- the next chunk opens with its own
        // PIPE_ALL after the input DataCopy, and `o` is not read again before then. Only the
        // final chunk needs the drain, so it lives after the loop.
    }
    PipeBarrier<PIPE_ALL>();
}
// Vision FC1 bias + GELU, preserving the baseline's two BF16 round points:
// bf16(x + bias) first, then the CANN gelu_compute_v2 formula on that BF16
// value, rounded once more to BF16. One 8K tile per row; bias widened once.
#define NGF_ENQ_BG(ck) do { \
    uint32_t rr=(ck)/chunks,cc=((ck)%chunks)*tile; \
    uint32_t nn=(cc+tile<=cols)?tile:(cols-cc); \
    auto ga=aQ.AllocTensor<bfloat16_t>();DataCopy(ga,gx[rr*cols+cc],nn);aQ.EnQue(ga); \
} while(0)
extern "C" __global__ __aicore__ void fused_bias_gelu(GM_ADDR x,GM_ADDR bias,GM_ADDR out,uint32_t rows,uint32_t cols) {
    constexpr uint32_t tile=8192;
    constexpr int32_t DEPTH=2;
    uint32_t chunks=(cols+tile-1)/tile,total=rows*chunks,stride=GetBlockNum();
    TPipe pipe;
    TQue<QuePosition::VECIN,DEPTH> aQ;
    TQue<QuePosition::VECOUT,DEPTH> oQ;
    TBuf<TPosition::VECCALC> bbBuf,bAllBuf,fBuf,gBuf,hBuf;
    pipe.InitBuffer(aQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(oQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(bbBuf,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(bAllBuf,cols*sizeof(float));
    pipe.InitBuffer(fBuf,tile*sizeof(float));
    pipe.InitBuffer(gBuf,tile*sizeof(float));
    pipe.InitBuffer(hBuf,tile*sizeof(float));
    auto bb=bbBuf.Get<bfloat16_t>();auto bAll=bAllBuf.Get<float>();
    auto f=fBuf.Get<float>();auto g=gBuf.Get<float>();auto h=hBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx,gb,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);gb.SetGlobalBuffer((__gm__ bfloat16_t*)bias);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    DataCopy(bb,gb[0],cols);PipeBarrier<PIPE_ALL>();Cast(bAll,bb,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
    uint32_t ck=GetBlockIdx();
    if(ck>=total) return;
    NGF_ENQ_BG(ck);
    for(;ck<total;ck+=stride) {
        auto a=aQ.DeQue<bfloat16_t>();
        uint32_t rr=ck/chunks,cc=((ck)%chunks)*tile,nn=(cc+tile<=cols)?tile:(cols-cc);
        Cast(f,a,RoundMode::CAST_NONE,nn);
        aQ.FreeTensor(a);
        uint32_t ahead=ck+stride;if(ahead<total) NGF_ENQ_BG(ahead);
        Add(f,f,bAll[cc],nn);
        Cast(bb,f,RoundMode::CAST_RINT,nn);
        Cast(f,bb,RoundMode::CAST_NONE,nn);
        Mul(g,f,f,nn);
        Mul(h,g,f,nn);
        Muls(h,h,0.044715f,nn);
        Add(h,h,f,nn);
        Muls(h,h,-1.5957691f,nn);
        Exp(h,h,nn);
        Adds(h,h,1.0f,nn);
        Div(g,f,h,nn);
        auto o=oQ.AllocTensor<bfloat16_t>();
        Cast(o,g,RoundMode::CAST_RINT,nn);oQ.EnQue(o);
        auto oo=oQ.DeQue<bfloat16_t>();
        DataCopy(go[rr*cols+cc],oo,nn);
        oQ.FreeTensor(oo);
    }
}
#undef NGF_ENQ_BG
// Pipelined single-output GeGLU: same tanh formula and BF16 rounding as
// geglu_single_output, with two-deep queues and one-chunk-ahead prefetch.
#define NGF_ENQ_GG(ck) do { \
    uint32_t rr=(ck)/chunks,cc=((ck)%chunks)*tile,nn=(cc+tile<=cols)?tile:(cols-cc); \
    auto ga=aQ.AllocTensor<bfloat16_t>();DataCopy(ga,gx[rr*2*cols+cc],nn);aQ.EnQue(ga); \
    auto gb=bQ.AllocTensor<bfloat16_t>();DataCopy(gb,gx[rr*2*cols+cols+cc],nn);bQ.EnQue(gb); \
} while(0)
extern "C" __global__ __aicore__ void geglu_single_v2(GM_ADDR x,GM_ADDR out,uint32_t rows,uint32_t cols) {
    constexpr uint32_t tile=4096;
    constexpr int32_t DEPTH=2;
    uint32_t chunks=(cols+tile-1)/tile,total=rows*chunks,stride=GetBlockNum();
    TPipe pipe;
    TQue<QuePosition::VECIN,DEPTH> aQ,bQ;
    TQue<QuePosition::VECOUT,DEPTH> oQ;
    TBuf<TPosition::VECCALC> fBuf,gBuf,hBuf;
    pipe.InitBuffer(aQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(bQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(oQ,DEPTH,tile*sizeof(bfloat16_t));
    pipe.InitBuffer(fBuf,tile*sizeof(float));
    pipe.InitBuffer(gBuf,tile*sizeof(float));
    pipe.InitBuffer(hBuf,tile*sizeof(float));
    auto f=fBuf.Get<float>();auto g=gBuf.Get<float>();auto h=hBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx,go;gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);go.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    uint32_t ck=GetBlockIdx();
    if(ck>=total) return;
    NGF_ENQ_GG(ck);
    for(;ck<total;ck+=stride) {
        auto a=aQ.DeQue<bfloat16_t>();auto b=bQ.DeQue<bfloat16_t>();
        uint32_t rr=ck/chunks,cc=((ck)%chunks)*tile,nn=(cc+tile<=cols)?tile:(cols-cc);
        Cast(f,a,RoundMode::CAST_NONE,nn);Cast(g,b,RoundMode::CAST_NONE,nn);
        aQ.FreeTensor(a);bQ.FreeTensor(b);
        uint32_t ahead=ck+stride;if(ahead<total) NGF_ENQ_GG(ahead);
        Mul(h,g,g,nn);Mul(h,h,g,nn);Muls(h,h,0.044715f,nn);Add(h,h,g,nn);
        Muls(h,h,-1.5957691216057308f,nn);Exp(h,h,nn);Adds(h,h,1.0f,nn);
        Div(g,g,h,nn);Mul(f,f,g,nn);
        auto o=oQ.AllocTensor<bfloat16_t>();Cast(o,f,RoundMode::CAST_RINT,nn);oQ.EnQue(o);
        auto oo=oQ.DeQue<bfloat16_t>();DataCopy(go[rr*cols+cc],oo,nn);oQ.FreeTensor(oo);
    }
}
#undef NGF_ENQ_GG
#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_geglu(void* stream,void* x,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {if(cols==16384) {geglu_single_output<<<blocks,nullptr,stream>>>(x,out,rows,cols);} else {geglu_small_output<<<blocks,nullptr,stream>>>(x,out,rows,cols);} return 0;}
extern "C" int launch_geglu_v2_b(void* stream,void* x,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {geglu_single_v2<<<blocks,nullptr,stream>>>(x,out,rows,cols);return 0;}
extern "C" int launch_fused_bias_gelu(void* stream,void* x,void* bias,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {fused_bias_gelu<<<blocks,nullptr,stream>>>(x,bias,out,rows,cols);return 0;}
#endif

// Vision (SigLIP) QKV split + bias: one bounded vector pass over the packed
// QKV GEMM output. Per-element BF16 rounding matches split-then-aclnnAdd.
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
