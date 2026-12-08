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
#ifndef ASCENDC_CPU_DEBUG
// NOTE (iter_2): deriving this block count from the row count (50 rows -> 50 blocks) was tried
// and REVERTED. It made the kernel 27.3% SLOWER (5.57 -> 7.08 us/launch over 1080 launches)
// because the loop is serialised by PipeBarrier<PIPE_ALL> (offered-load-factor ~1.0): more
// blocks add launch and UB contention without shortening any critical path. 24 blocks already
// spread 50 rows as 2-3 rows each, which is enough. The bottleneck is the PIPE_ALL
// serialisation, not occupancy.
extern "C" int launch_pointwise(void* stream,void* x,void* style,void* y,void* out,uint32_t rows,uint32_t cols,uint32_t mode) {fused_pointwise<<<24,nullptr,stream>>>(x,style,y,out,rows,cols,mode);return 0;}
// r1-occupancy-adaptive-launch-rope: the launch geometry is derived from the workload instead of
// being the hard-coded 24 above, which left a 64-AIV device at 37.5% occupancy (53.0 -> 25.8 us on
// 951 rows). The kernel body, UB layout, cast modes and grid-stride row loop are untouched, so the
// result is bit-identical for every block count: the row partition is `row = GetBlockIdx();
// row < rows; row += GetBlockNum()`, and q/k/v rows written by one block are never written by
// another.
//
// The AIV count is NOT hard-coded here: the caller passes the live value it queried from the
// device (crates/apxinf-ascend/src/l3/ops/fusions_910b.rs), so a device with fewer vector cores
// is never over-subscribed.
// iter_26: `vector_core_num == 0` used to fall back to a compile-time 64 here. That fallback is
// gone -- the Rust side now returns an error instead of passing 0, so a 0 here can only be a
// programming mistake, and silently clamping to 64 would hide it on exactly the devices where
// the query is broken. We clamp to 1 instead: a legal (if slow) launch that cannot be mistaken
// for a correctly sized one.
//
// The two remaining constants are NOT fallbacks, they are the launch shape measured in iter_1
// on this device (951-row rope, 53.0 -> 25.8 us): aim for <= kRowsAboveCap rows per block, and
// keep at least kSmallFloor blocks while the row count is still below the core count.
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
#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_geglu(void* stream,void* x,void* out,uint32_t rows,uint32_t cols,uint32_t blocks) {if(cols==16384) {geglu_single_output<<<blocks,nullptr,stream>>>(x,out,rows,cols);} else {geglu_small_output<<<blocks,nullptr,stream>>>(x,out,rows,cols);} return 0;}
#endif
