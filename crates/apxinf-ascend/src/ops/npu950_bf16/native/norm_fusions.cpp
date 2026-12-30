#include "kernel_operator.h"
using namespace AscendC;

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

// Fused `Mul + InplaceAddRmsNorm` for the action-expert gated residual:
//
//     hidden     = bf16( bf16(x * gate) + residual )
//     normalized = bf16( (hidden / rms(hidden)) * weight )
//
// `gate` and `weight` are [cols] vectors broadcast over every row. This is the
// exact sequence the expert path used to run as two launches (`aclnnMul` +
// `aclnnInplaceAddRmsNorm`); the CAST_RINT points below replay the standalone
// Mul round point before the residual add. `weight` is already `1 + scale`, so
// no third modulation segment is read.
extern "C" __global__ __aicore__ void fused_gate_residual_rms(GM_ADDR x,GM_ADDR residual,GM_ADDR gate,
                                                             GM_ADDR weight,GM_ADDR hidden,GM_ADDR out,
                                                             uint32_t rows,uint32_t cols,float eps) {
    // Contiguous row chunks instead of a cyclic row stride. The gate multiply,
    // residual add and BF16 round point are batched over all rows owned by the
    // block with one DataCopy in and one DataCopy out per direction; only the
    // per-row RMS reduction and final scale stay row-serial. Every arithmetic
    // operation and CAST_RINT point is identical to the former per-row loop,
    // so the stored `hidden` and `normalized` bytes are unchanged.
    constexpr uint32_t MAXROWS = 4;
    constexpr uint32_t MAXCOLS = 1024;
    uint32_t blocks = GetBlockNum();
    uint32_t per = (rows + blocks - 1) / blocks;
    uint32_t start = GetBlockIdx() * per;
    if (start >= rows || per == 0 || per > MAXROWS) return;
    uint32_t nrows = rows - start; if (nrows > per) nrows = per;
    uint32_t elems = nrows * cols;
    TPipe pipe;
    TBuf<TPosition::VECCALC> bx,by,bt,bo,bl,bg,bw;
    TBuf<TPosition::VECCALC> bf,bg32,br,bw32,bsq,bred;
    pipe.InitBuffer(bx,MAXROWS*MAXCOLS*2);pipe.InitBuffer(by,MAXROWS*MAXCOLS*2);
    pipe.InitBuffer(bt,MAXROWS*MAXCOLS*2);pipe.InitBuffer(bo,MAXROWS*MAXCOLS*2);
    pipe.InitBuffer(bl,MAXROWS*MAXCOLS*2);pipe.InitBuffer(bg,MAXROWS*MAXCOLS*2);
    pipe.InitBuffer(bw,MAXCOLS*2);
    pipe.InitBuffer(bf,MAXROWS*MAXCOLS*4);pipe.InitBuffer(bg32,MAXROWS*MAXCOLS*4);
    pipe.InitBuffer(br,MAXROWS*MAXCOLS*4);pipe.InitBuffer(bw32,MAXCOLS*4);
    pipe.InitBuffer(bsq,MAXROWS*MAXCOLS*4);pipe.InitBuffer(bred,MAXCOLS*4);
    auto lx=bx.Get<bfloat16_t>();auto ly=by.Get<bfloat16_t>();auto lh=bt.Get<bfloat16_t>();
    auto ln=bo.Get<bfloat16_t>();auto lg=bg.Get<bfloat16_t>();auto lw=bw.Get<bfloat16_t>();
    auto f=bf.Get<float>();auto g=bg32.Get<float>();auto r=br.Get<float>();
    auto w=bw32.Get<float>();auto sq=bsq.Get<float>();auto red=bred.Get<float>();
    GlobalTensor<bfloat16_t> GX,GY,GG,GW,GH,GO;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate);
    GW.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    GO.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    uint32_t off=start*cols;
    DataCopy(lx,GX[off],elems);DataCopy(ly,GY[off],elems);
    DataCopy(lg,GG,cols);DataCopy(lw,GW,cols);
    for(uint32_t rw=1;rw<nrows;rw++) DataCopy(lg[rw*cols],GG,cols);
    PipeBarrier<PIPE_ALL>();
    Cast(f,lx,RoundMode::CAST_NONE,elems);Cast(r,ly,RoundMode::CAST_NONE,elems);
    Cast(g,lg,RoundMode::CAST_NONE,elems);Cast(w,lw,RoundMode::CAST_NONE,cols);
    // gated = bf16(x * gate), batched over the block's rows
    Mul(f,f,g,elems);
    Cast(lh,f,RoundMode::CAST_RINT,elems);
    Cast(f,lh,RoundMode::CAST_NONE,elems);
    // hidden = bf16(gated + residual), batched
    Add(f,f,r,elems);
    Cast(lh,f,RoundMode::CAST_RINT,elems);
    // Widen and square the stored bf16 hidden over all rows in one pass, then
    // keep the per-row reduction (its scalar feeds a divide). The removed
    // PIPE_V fences only duplicated same-pipe in-order dependencies; measured
    // 5.956 -> 5.872 us on the 360-launch expert gate-residual lane.
    Cast(f,lh,RoundMode::CAST_NONE,elems);
    Mul(sq,f,f,elems);
    PipeBarrier<PIPE_V>();
    for(uint32_t rw=0;rw<nrows;rw++) {
        uint32_t ro=rw*cols;
        ReduceSum(red,sq[ro],sq[ro],cols);
        PipeBarrier<PIPE_V>();
        float denom=red.GetValue(0)/cols+eps;float inv=1.0f/sqrt(denom);
        Muls(f[ro],f[ro],inv,cols);
        Mul(sq[ro],f[ro],w,cols);
        Cast(ln[ro],sq[ro],RoundMode::CAST_RINT,cols);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(GH[off],lh,elems);DataCopy(GO[off],ln,elems);
    PipeBarrier<PIPE_ALL>();
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_gate_residual_rms(void* stream,void* x,void* residual,void* gate,void* weight,
                                        void* hidden,void* out,uint32_t rows,uint32_t cols,float eps,uint32_t blocks) {
    fused_gate_residual_rms<<<blocks,nullptr,stream>>>(x,residual,gate,weight,hidden,out,rows,cols,eps);return 0;}
#endif

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_adarms_gate(void* stream,void* x,void* residual,void* gate_style,void* style,
                                  void* hidden,void* out,uint32_t rows,uint32_t cols,float eps) {
    fused_adarms_gate<<<24,nullptr,stream>>>(x,residual,gate_style,style,hidden,out,rows,cols,eps);return 0;}
#endif
