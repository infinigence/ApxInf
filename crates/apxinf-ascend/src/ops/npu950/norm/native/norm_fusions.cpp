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
// NOTE (iter_2): a 56-block variant of this launch was +18.9% (6.32 -> 7.52 us/launch)
// on the tall language shape; iter_16 scanned the action-expert rows=50 shape and
// found 20 blocks best, so the grid is now passed by the caller.
extern "C" int launch_adarms(void* stream,void* x,void* style,void* out,uint32_t rows,uint32_t cols,float eps,uint32_t blocks) {fused_adarms<<<blocks,nullptr,stream>>>(x,style,out,rows,cols,eps);return 0;}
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
                                  void* hidden,void* out,uint32_t rows,uint32_t cols,float eps,uint32_t blocks) {
    fused_adarms_gate<<<blocks,nullptr,stream>>>(x,residual,gate_style,style,hidden,out,rows,cols,eps);return 0;}
#endif

// iter_13: `fused_adarms_gate` plus the per-token FP8 quantization of its
// `normalized` output. The gate/up projection of the action expert consumed
// `normalized` through a separate aclnnDynamicQuantV2 launch; folding the
// absmax reduction and the E4M3 narrowing into this kernel removes that
// launch while keeping exactly the same BF16-rounded normalized values.
extern "C" __global__ __aicore__ void fused_adarms_gate_quant(GM_ADDR x,GM_ADDR residual,GM_ADDR gate_style,
                                                             GM_ADDR style,GM_ADDR hidden,GM_ADDR out,
                                                             GM_ADDR codes,GM_ADDR scales,
                                                             uint32_t rows,uint32_t cols,float eps) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> bx,by,bo,bo2,bst,bst2,bst3,bqf,bsv;
    TBuf<TPosition::VECCALC> bf,bg,br,bsc,bsh,bsq,bred;
    pipe.InitBuffer(bx,2048);pipe.InitBuffer(by,2048);pipe.InitBuffer(bo,2048);
    pipe.InitBuffer(bo2,2048);pipe.InitBuffer(bst,2048);pipe.InitBuffer(bst2,2048);pipe.InitBuffer(bst3,2048);
    pipe.InitBuffer(bqf,1024);pipe.InitBuffer(bsv,32);
    pipe.InitBuffer(bf,4096);pipe.InitBuffer(bg,4096);pipe.InitBuffer(br,4096);
    pipe.InitBuffer(bsc,4096);pipe.InitBuffer(bsh,4096);pipe.InitBuffer(bsq,4096);pipe.InitBuffer(bred,4096);
    auto lx=bx.Get<bfloat16_t>();auto ly=by.Get<bfloat16_t>();auto lh=bo.Get<bfloat16_t>();
    auto ln=bo2.Get<bfloat16_t>();auto lt=bst.Get<bfloat16_t>();
    auto st2=bst2.Get<bfloat16_t>();auto st3=bst3.Get<bfloat16_t>();
    auto qc=bqf.Get<float8_e4m3_t>();auto sv=bsv.Get<float>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();auto r=br.Get<float>();
    auto sc=bsc.Get<float>();auto sh=bsh.Get<float>();auto sq=bsq.Get<float>();auto red=bred.Get<float>();

    GlobalTensor<bfloat16_t> GX,GY,GG,GS,GH,GO;
    GlobalTensor<float8_e4m3_t> GC;
    GlobalTensor<float> GSC;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate_style);
    GS.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    GO.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    GC.SetGlobalBuffer((__gm__ float8_e4m3_t*)codes);
    GSC.SetGlobalBuffer((__gm__ float*)scales);

    DataCopy(lt,GG[2*cols],cols);DataCopy(st2,GS,cols);DataCopy(st3,GS[cols],cols);PipeBarrier<PIPE_ALL>();
    Cast(g,lt,RoundMode::CAST_NONE,cols);Cast(sc,st2,RoundMode::CAST_NONE,cols);Cast(sh,st3,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();

    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        uint32_t off=row*cols;
        DataCopy(lx,GX[off],cols);DataCopy(ly,GY[off],cols);PipeBarrier<PIPE_ALL>();
        Cast(f,lx,RoundMode::CAST_NONE,cols);Cast(r,ly,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mul(f,f,g,cols);PipeBarrier<PIPE_V>();
        Cast(lh,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();Cast(f,lh,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Add(f,f,r,cols);PipeBarrier<PIPE_V>();Cast(lt,f,RoundMode::CAST_RINT,cols);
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
        Add(f,sq,sh,cols);PipeBarrier<PIPE_V>();Cast(ln,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();
        // Per-token quantization of the same BF16-rounded normalized row.
        Cast(r,ln,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Abs(sq,r,cols);PipeBarrier<PIPE_V>();
        ReduceMax(red,sq,f,cols,false);PipeBarrier<PIPE_V>();
        float amax=red.GetValue(0);if(amax<1e-8f) amax=1e-8f;
        float multiplier=448.0f/amax;
        Muls(r,r,multiplier,cols);PipeBarrier<PIPE_V>();
        Mins(r,r,448.0f,cols);Maxs(r,r,-448.0f,cols);PipeBarrier<PIPE_V>();
        Cast(qc,r,RoundMode::CAST_RINT,cols);
        PipeBarrier<PIPE_ALL>();DataCopy(GH[off],lt,cols);DataCopy(GO[off],ln,cols);
        DataCopy(GC[off],qc,cols);
        sv.SetValue(0,1.0f/multiplier);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(GSC[row],sv,DataCopyExtParams{1,uint32_t{sizeof(float)},0,0,0});
    }
    PipeBarrier<PIPE_ALL>();
}
#ifndef ASCENDC_CPU_DEBUG
// iter_0021: cast-only variant of `fused_adarms_gate_quant` for the action
// expert MLP gate/up weight prepared with the INT64 cast-only scale form.
// The normalized activations are RMS-normalized to roughly unit magnitude, so
// the E4M3 relative precision does not need a per-row absmax rescale. This
// removes the reduction + rescale chain from the 180-per-replay AdaRMS launch
// while keeping the same BF16-rounded normalized values.
extern "C" __global__ __aicore__ void fused_adarms_gate_cast(GM_ADDR x,GM_ADDR residual,GM_ADDR gate_style,
                                                            GM_ADDR style,GM_ADDR hidden,GM_ADDR out,
                                                            GM_ADDR codes,uint32_t rows,uint32_t cols,float eps) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> bx,by,bo,bo2,bst,bst2,bst3,bqf;
    TBuf<TPosition::VECCALC> bf,bg,br,bsc,bsh,bsq,bred;
    pipe.InitBuffer(bx,2048);pipe.InitBuffer(by,2048);pipe.InitBuffer(bo,2048);
    pipe.InitBuffer(bo2,2048);pipe.InitBuffer(bst,2048);pipe.InitBuffer(bst2,2048);pipe.InitBuffer(bst3,2048);
    pipe.InitBuffer(bqf,1024);
    pipe.InitBuffer(bf,4096);pipe.InitBuffer(bg,4096);pipe.InitBuffer(br,4096);
    pipe.InitBuffer(bsc,4096);pipe.InitBuffer(bsh,4096);pipe.InitBuffer(bsq,4096);pipe.InitBuffer(bred,4096);
    auto lx=bx.Get<bfloat16_t>();auto ly=by.Get<bfloat16_t>();auto lh=bo.Get<bfloat16_t>();
    auto ln=bo2.Get<bfloat16_t>();auto lt=bst.Get<bfloat16_t>();
    auto st2=bst2.Get<bfloat16_t>();auto st3=bst3.Get<bfloat16_t>();
    auto qc=bqf.Get<float8_e4m3_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();auto r=br.Get<float>();
    auto sc=bsc.Get<float>();auto sh=bsh.Get<float>();auto sq=bsq.Get<float>();auto red=bred.Get<float>();

    GlobalTensor<bfloat16_t> GX,GY,GG,GS,GH,GO;
    GlobalTensor<float8_e4m3_t> GC;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate_style);
    GS.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    GO.SetGlobalBuffer((__gm__ bfloat16_t*)out);
    GC.SetGlobalBuffer((__gm__ float8_e4m3_t*)codes);

    DataCopy(lt,GG[2*cols],cols);DataCopy(st2,GS,cols);DataCopy(st3,GS[cols],cols);PipeBarrier<PIPE_ALL>();
    Cast(g,lt,RoundMode::CAST_NONE,cols);Cast(sc,st2,RoundMode::CAST_NONE,cols);Cast(sh,st3,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();

    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        uint32_t off=row*cols;
        DataCopy(lx,GX[off],cols);DataCopy(ly,GY[off],cols);PipeBarrier<PIPE_ALL>();
        Cast(f,lx,RoundMode::CAST_NONE,cols);Cast(r,ly,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mul(f,f,g,cols);PipeBarrier<PIPE_V>();
        Cast(lh,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();Cast(f,lh,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Add(f,f,r,cols);PipeBarrier<PIPE_V>();Cast(lt,f,RoundMode::CAST_RINT,cols);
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
        Add(f,sq,sh,cols);PipeBarrier<PIPE_V>();Cast(ln,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();
        PipeBarrier<PIPE_ALL>();DataCopy(GH[off],lt,cols);DataCopy(GO[off],ln,cols);
        // Cast-only activation codes: no absmax reduction or rescale.
        Cast(r,ln,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mins(r,r,448.0f,cols);Maxs(r,r,-448.0f,cols);PipeBarrier<PIPE_V>();
        Cast(qc,r,RoundMode::CAST_RINT,cols);
        PipeBarrier<PIPE_ALL>();DataCopy(GC[off],qc,cols);
    }
    PipeBarrier<PIPE_ALL>();
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_adarms_gate_cast(void* stream,void* x,void* residual,void* gate_style,void* style,
                                        void* hidden,void* out,void* codes,
                                        uint32_t rows,uint32_t cols,float eps,uint32_t blocks) {
    fused_adarms_gate_cast<<<blocks,nullptr,stream>>>(x,residual,gate_style,style,hidden,out,codes,rows,cols,eps);return 0;}
#endif

extern "C" int launch_adarms_gate_quant(void* stream,void* x,void* residual,void* gate_style,void* style,
                                        void* hidden,void* out,void* codes,void* scales,
                                        uint32_t rows,uint32_t cols,float eps,uint32_t blocks) {
    fused_adarms_gate_quant<<<blocks,nullptr,stream>>>(x,residual,gate_style,style,hidden,out,codes,scales,rows,cols,eps);return 0;}

// Lean cast-only AdaRMS gate epilogue: writes `hidden` (bit-identical to
// fused_adarms_gate_cast) and the F8E4M3 `codes` of the BF16-rounded normalized
// row, but skips the normalized BF16 store (unused by the FP8 consumer) and
// drops intermediate BF16 round-trips in the norm arithmetic. Only used when
// the caller does not need the normalized BF16 output.
extern "C" __global__ __aicore__ void fused_adarms_gate_cast_codes(
    GM_ADDR x,GM_ADDR residual,GM_ADDR gate_style,GM_ADDR style,GM_ADDR hidden,
    GM_ADDR codes,uint32_t rows,uint32_t cols,float eps) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> bx,by,bo,bo2,bst,bst2,bst3,bqf;
    TBuf<TPosition::VECCALC> bf,bg,br,bsc,bsh,bsq,bred;
    pipe.InitBuffer(bx,2048);pipe.InitBuffer(by,2048);pipe.InitBuffer(bo,2048);
    pipe.InitBuffer(bo2,2048);pipe.InitBuffer(bst,2048);pipe.InitBuffer(bst2,2048);pipe.InitBuffer(bst3,2048);
    pipe.InitBuffer(bqf,1024);
    pipe.InitBuffer(bf,4096);pipe.InitBuffer(bg,4096);pipe.InitBuffer(br,4096);
    pipe.InitBuffer(bsc,4096);pipe.InitBuffer(bsh,4096);pipe.InitBuffer(bsq,4096);pipe.InitBuffer(bred,4096);
    auto lx=bx.Get<bfloat16_t>();auto ly=by.Get<bfloat16_t>();auto lh=bo.Get<bfloat16_t>();
    auto ln=bo2.Get<bfloat16_t>();auto lt=bst.Get<bfloat16_t>();
    auto st2=bst2.Get<bfloat16_t>();auto st3=bst3.Get<bfloat16_t>();
    auto qc=bqf.Get<float8_e4m3_t>();
    auto f=bf.Get<float>();auto g=bg.Get<float>();auto r=br.Get<float>();
    auto sc=bsc.Get<float>();auto sh=bsh.Get<float>();auto sq=bsq.Get<float>();auto red=bred.Get<float>();
    GlobalTensor<bfloat16_t> GX,GY,GG,GS,GH;
    GlobalTensor<float8_e4m3_t> GC;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate_style);GS.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);GC.SetGlobalBuffer((__gm__ float8_e4m3_t*)codes);
    DataCopy(lt,GG[2*cols],cols);DataCopy(st2,GS,cols);DataCopy(st3,GS[cols],cols);PipeBarrier<PIPE_ALL>();
    Cast(g,lt,RoundMode::CAST_NONE,cols);Cast(sc,st2,RoundMode::CAST_NONE,cols);Cast(sh,st3,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
    Adds(sc,sc,1.0f,cols);PipeBarrier<PIPE_V>();
    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        uint32_t off=row*cols;
        DataCopy(lx,GX[off],cols);DataCopy(ly,GY[off],cols);PipeBarrier<PIPE_ALL>();
        Cast(f,lx,RoundMode::CAST_NONE,cols);Cast(r,ly,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mul(f,f,g,cols);PipeBarrier<PIPE_V>();
        Cast(lh,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();Cast(f,lh,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Add(f,f,r,cols);PipeBarrier<PIPE_V>();Cast(lt,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();
        Cast(f,lt,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mul(sq,f,f,cols);PipeBarrier<PIPE_V>();ReduceSum(red,sq,sq,cols);PipeBarrier<PIPE_V>();
        float denom=red.GetValue(0)/cols+eps;float inv=1.0f/sqrt(denom);
        Muls(f,f,inv,cols);PipeBarrier<PIPE_V>();
        Mul(f,f,sc,cols);PipeBarrier<PIPE_V>();
        Add(f,f,sh,cols);PipeBarrier<PIPE_V>();Cast(ln,f,RoundMode::CAST_RINT,cols);PipeBarrier<PIPE_V>();
        Cast(r,ln,RoundMode::CAST_NONE,cols);PipeBarrier<PIPE_V>();
        Mins(r,r,448.0f,cols);Maxs(r,r,-448.0f,cols);PipeBarrier<PIPE_V>();
        Cast(qc,r,RoundMode::CAST_RINT,cols);
        PipeBarrier<PIPE_ALL>();DataCopy(GH[off],lt,cols);DataCopy(GC[off],qc,cols);
    }
    PipeBarrier<PIPE_ALL>();
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_adarms_gate_cast_codes(void* stream,void* x,void* residual,void* gate_style,void* style,
                                             void* hidden,void* codes,uint32_t rows,uint32_t cols,float eps,uint32_t blocks) {
    fused_adarms_gate_cast_codes<<<blocks,nullptr,stream>>>(x,residual,gate_style,style,hidden,codes,rows,cols,eps);return 0;}
#endif
#endif

// RegBase (MicroAPI) fused AdaRMS gate + cast-only FP8 codes.
// Processes 1024-column rows entirely in vector registers, keeping the
// row-invariant gate/scale/shift segments widened once per block and the
// sum-of-squares reduction in a vector register (no per-row scalar sync).
namespace adarms_v2 {
using namespace AscendC::Reg;
constexpr CastTrait castBf16ToF32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castF32ToBf16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait castF32ToFp8 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr int kCols = 1024;
constexpr int kVL = 64;      // 256-byte vector register / 4-byte float
constexpr uint16_t kChunks = kCols / kVL;
} // namespace adarms_v2

// Round-0029: double-buffered row I/O and lean RegBase epilogue.
// Hidden is computed as h = bf16(x*gate + residual) (one fewer BF16 round
// trip than the previous version), and cast-only F8 codes are emitted directly
// from the f32 normalized value. The 14-block launch in the previous version
// was launch-bound; a scan on the real 50-row shape gives 8 blocks as the
// minimum (3.44 us isolated vs 4.36 us for v2, 5.14 us in-graph vs 6.44 us).
extern "C" __global__ __aicore__ void fused_adarms_gate_cast_codes_v2(
    GM_ADDR x,GM_ADDR residual,GM_ADDR gate_style,GM_ADDR style,GM_ADDR hidden,
    GM_ADDR codes,uint32_t rows,uint32_t cols,float eps) {
    using namespace AscendC::Reg;
    using namespace adarms_v2;
    TPipe pipe;
    constexpr int DEPTH = 2;
    TQue<QuePosition::VECIN, DEPTH> xQ, yQ;
    TQue<QuePosition::VECOUT, DEPTH> hQ, cQ;
    TBuf<TPosition::VECCALC> bg16, bsc16, bsh16, bgf, bscf, bshf, bhf, bsum;
    pipe.InitBuffer(xQ, DEPTH, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(yQ, DEPTH, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(hQ, DEPTH, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(cQ, DEPTH, kCols * sizeof(float8_e4m3_t));
    pipe.InitBuffer(bg16, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(bsc16, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(bsh16, kCols * sizeof(bfloat16_t));
    pipe.InitBuffer(bgf, kCols * sizeof(float));
    pipe.InitBuffer(bscf, kCols * sizeof(float));
    pipe.InitBuffer(bshf, kCols * sizeof(float));
    pipe.InitBuffer(bhf, kCols * sizeof(float));
    pipe.InitBuffer(bsum, 256);
    auto lg16 = bg16.Get<bfloat16_t>();
    auto lsc16 = bsc16.Get<bfloat16_t>();
    auto lsh16 = bsh16.Get<bfloat16_t>();
    auto lgf = bgf.Get<float>();
    auto lscf = bscf.Get<float>();
    auto lshf = bshf.Get<float>();
    auto lhf = bhf.Get<float>();
    auto lsum = bsum.Get<float>();
    GlobalTensor<bfloat16_t> GX, GY, GG, GS, GH;
    GlobalTensor<float8_e4m3_t> GC;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate_style);
    GS.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    GC.SetGlobalBuffer((__gm__ float8_e4m3_t*)codes);

    DataCopy(lg16, GG[2 * kCols], kCols);
    DataCopy(lsc16, GS, kCols);
    DataCopy(lsh16, GS[kCols], kCols);
    PipeBarrier<PIPE_ALL>();
    __local_mem__ bfloat16_t* g16p = (__local_mem__ bfloat16_t*)lg16.GetPhyAddr();
    __local_mem__ bfloat16_t* sc16p = (__local_mem__ bfloat16_t*)lsc16.GetPhyAddr();
    __local_mem__ bfloat16_t* sh16p = (__local_mem__ bfloat16_t*)lsh16.GetPhyAddr();
    __local_mem__ float* gfp = (__local_mem__ float*)lgf.GetPhyAddr();
    __local_mem__ float* scfp = (__local_mem__ float*)lscf.GetPhyAddr();
    __local_mem__ float* shfp = (__local_mem__ float*)lshf.GetPhyAddr();
    __local_mem__ float* hfp = (__local_mem__ float*)lhf.GetPhyAddr();
    __local_mem__ float* sump = (__local_mem__ float*)lsum.GetPhyAddr();
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> t16g, t16s, t16h;
        RegTensor<float> tg, ts, th;
        MaskReg p = CreateMask<float>();
        for (uint16_t i = 0; i < kChunks; ++i) {
            uint32_t off = i * kVL;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16g, g16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(tg, t16g, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(gfp + off, tg, p);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16s, sc16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(ts, t16s, p);
            Adds(ts, ts, 1.0f, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(scfp + off, ts, p);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16h, sh16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(th, t16h, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(shfp + off, th, p);
        }
    }
    PipeBarrier<PIPE_V>();

    const uint32_t stride = GetBlockNum();
    uint32_t row = GetBlockIdx();
    if (row >= rows) return;
    {
        auto x0 = xQ.AllocTensor<bfloat16_t>();
        auto y0 = yQ.AllocTensor<bfloat16_t>();
        DataCopy(x0, GX[row * kCols], kCols);
        DataCopy(y0, GY[row * kCols], kCols);
        xQ.EnQue(x0); yQ.EnQue(y0);
    }
    for (; row < rows; row += stride) {
        auto xi = xQ.DeQue<bfloat16_t>();
        auto yi = yQ.DeQue<bfloat16_t>();
        uint32_t next = row + stride;
        if (next < rows) {
            auto xn = xQ.AllocTensor<bfloat16_t>();
            auto yn = yQ.AllocTensor<bfloat16_t>();
            DataCopy(xn, GX[next * kCols], kCols);
            DataCopy(yn, GY[next * kCols], kCols);
            xQ.EnQue(xn); yQ.EnQue(yn);
        }
        auto ho = hQ.AllocTensor<bfloat16_t>();
        auto co = cQ.AllocTensor<float8_e4m3_t>();
        __local_mem__ bfloat16_t* xp = (__local_mem__ bfloat16_t*)xi.GetPhyAddr();
        __local_mem__ bfloat16_t* yp = (__local_mem__ bfloat16_t*)yi.GetPhyAddr();
        __local_mem__ bfloat16_t* hp = (__local_mem__ bfloat16_t*)ho.GetPhyAddr();
        __local_mem__ fp8_e4m3fn_t* cp = (__local_mem__ fp8_e4m3fn_t*)co.GetPhyAddr();
        __VEC_SCOPE__ {
            RegTensor<bfloat16_t> b16, r16, h16;
            RegTensor<float> xf, rf, gf, hf, sq, acc, sum, var, rstd, one, scv, shv, nrm;
            RegTensor<fp8_e4m3fn_t> f8;
            MaskReg p = CreateMask<float>();
            uint32_t oneCount = 1;
            MaskReg pOne = UpdateMask<float>(oneCount);
            Duplicate(acc, 0.0f, p);
            for (uint16_t i = 0; i < kChunks; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b16, xp + cof);
                Cast<float, bfloat16_t, castBf16ToF32>(xf, b16, p);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(r16, yp + cof);
                Cast<float, bfloat16_t, castBf16ToF32>(rf, r16, p);
                DataCopy<float, LoadDist::DIST_NORM>(gf, gfp + cof);
                MulAddDst(rf, xf, gf, p);
                Cast<bfloat16_t, float, castF32ToBf16>(h16, rf, p);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(hp + cof, h16, p);
                DataCopy<float, StoreDist::DIST_NORM_B32>(hfp + cof, rf, p);
                MulAddDst(acc, rf, rf, p);
            }
            ReduceSum(sum, acc, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(sump, sum, pOne);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            DataCopy<float, LoadDist::DIST_BRC_B32>(var, sump);
            Muls(var, var, 1.0f / (float)kCols, p);
            Adds(var, var, eps, p);
            Duplicate(one, 1.0f, p);
            Sqrt(sq, var, p);
            Div(rstd, one, sq, p);
            for (uint16_t i = 0; i < kChunks; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<float, LoadDist::DIST_NORM>(hf, hfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(scv, scfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(shv, shfp + cof);
                Mul(nrm, scv, rstd, p);
                MulAddDst(shv, hf, nrm, p);
                Cast<fp8_e4m3fn_t, float, castF32ToFp8>(f8, shv, p);
                DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(cp + cof, f8, p);
            }
        }
        xQ.FreeTensor(xi);
        yQ.FreeTensor(yi);
        hQ.EnQue(ho);
        cQ.EnQue(co);
        auto hoo = hQ.DeQue<bfloat16_t>();
        auto coo = cQ.DeQue<float8_e4m3_t>();
        DataCopy(GH[row * kCols], hoo, kCols);
        DataCopy(GC[row * kCols], coo, kCols);
        hQ.FreeTensor(hoo);
        cQ.FreeTensor(coo);
    }
}

namespace r30 {
using namespace AscendC::Reg;
constexpr CastTrait castBf16ToF32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castF32ToBf16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait castF32ToFp8 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr uint32_t kVL = 64;
constexpr int kAcolm = 1024;
} // namespace r30

// ---------------- RegBase adaptive RMS norm -> BF16 + F8 codes ----------------
// normalized_bf16 = bf16(rms_norm(x) * (1+scale) + shift)
// codes = f8(rms_norm(x) * (1+scale) + shift)  (from f32)
extern "C" __global__ __aicore__ void adarms_cast_codes_reg(
    GM_ADDR x, GM_ADDR style, GM_ADDR norm_out, GM_ADDR codes,
    uint32_t rows, uint32_t cols, float eps) {
    using namespace AscendC::Reg;
    using namespace r30;
    TPipe pipe;
    constexpr int DEPTH = 2;
    TQue<QuePosition::VECIN, DEPTH> xQ;
    TQue<QuePosition::VECOUT, DEPTH> nQ, cQ;
    TBuf<TPosition::VECCALC> bsc16, bsh16, bscf, bshf, bhf, bsum;
    pipe.InitBuffer(xQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(nQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(cQ, DEPTH, kAcolm * sizeof(float8_e4m3_t));
    pipe.InitBuffer(bsc16, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bsh16, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bscf, kAcolm * sizeof(float));
    pipe.InitBuffer(bshf, kAcolm * sizeof(float));
    pipe.InitBuffer(bhf, kAcolm * sizeof(float));
    pipe.InitBuffer(bsum, 256);
    auto lsc16 = bsc16.Get<bfloat16_t>();
    auto lsh16 = bsh16.Get<bfloat16_t>();
    auto lscf = bscf.Get<float>();
    auto lshf = bshf.Get<float>();
    auto lhf = bhf.Get<float>();
    auto lsum = bsum.Get<float>();
    GlobalTensor<bfloat16_t> GX, GS, GN;
    GlobalTensor<float8_e4m3_t> GC;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GS.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    GN.SetGlobalBuffer((__gm__ bfloat16_t*)norm_out);
    GC.SetGlobalBuffer((__gm__ float8_e4m3_t*)codes);
    DataCopy(lsc16, GS, kAcolm);
    DataCopy(lsh16, GS[kAcolm], kAcolm);
    PipeBarrier<PIPE_ALL>();
    __local_mem__ bfloat16_t* sc16p = (__local_mem__ bfloat16_t*)lsc16.GetPhyAddr();
    __local_mem__ bfloat16_t* sh16p = (__local_mem__ bfloat16_t*)lsh16.GetPhyAddr();
    __local_mem__ float* scfp = (__local_mem__ float*)lscf.GetPhyAddr();
    __local_mem__ float* shfp = (__local_mem__ float*)lshf.GetPhyAddr();
    __local_mem__ float* hfp = (__local_mem__ float*)lhf.GetPhyAddr();
    __local_mem__ float* sump = (__local_mem__ float*)lsum.GetPhyAddr();
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> t16s, t16h;
        RegTensor<float> ts, th;
        MaskReg p = CreateMask<float>();
        for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
            uint32_t off = i * kVL;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16s, sc16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(ts, t16s, p);
            Adds(ts, ts, 1.0f, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(scfp + off, ts, p);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16h, sh16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(th, t16h, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(shfp + off, th, p);
        }
    }
    PipeBarrier<PIPE_V>();
    const uint32_t stride = GetBlockNum();
    uint32_t row = GetBlockIdx();
    if (row >= rows) return;
    {
        auto x0 = xQ.AllocTensor<bfloat16_t>();
        DataCopy(x0, GX[row * kAcolm], kAcolm);
        xQ.EnQue(x0);
    }
    for (; row < rows; row += stride) {
        auto xi = xQ.DeQue<bfloat16_t>();
        uint32_t next = row + stride;
        if (next < rows) {
            auto xn = xQ.AllocTensor<bfloat16_t>();
            DataCopy(xn, GX[next * kAcolm], kAcolm);
            xQ.EnQue(xn);
        }
        auto no = nQ.AllocTensor<bfloat16_t>();
        auto co = cQ.AllocTensor<float8_e4m3_t>();
        __local_mem__ bfloat16_t* xp = (__local_mem__ bfloat16_t*)xi.GetPhyAddr();
        __local_mem__ bfloat16_t* np = (__local_mem__ bfloat16_t*)no.GetPhyAddr();
        __local_mem__ fp8_e4m3fn_t* cp = (__local_mem__ fp8_e4m3fn_t*)co.GetPhyAddr();
        __VEC_SCOPE__ {
            RegTensor<bfloat16_t> x16, n16;
            RegTensor<float> xf, sq, acc, sum, var, rstd, one, scv, shv, nrm, v;
            RegTensor<fp8_e4m3fn_t> f8;
            MaskReg p = CreateMask<float>();
            uint32_t oneCount = 1;
            MaskReg pOne = UpdateMask<float>(oneCount);
            Duplicate(acc, 0.0f, p);
            for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x16, xp + cof);
                Cast<float, bfloat16_t, castBf16ToF32>(xf, x16, p);
                DataCopy<float, StoreDist::DIST_NORM_B32>(hfp + cof, xf, p);
                MulAddDst(acc, xf, xf, p);
            }
            ReduceSum(sum, acc, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(sump, sum, pOne);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            DataCopy<float, LoadDist::DIST_BRC_B32>(var, sump);
            Muls(var, var, 1.0f / (float)kAcolm, p);
            Adds(var, var, eps, p);
            Duplicate(one, 1.0f, p);
            Sqrt(sq, var, p);
            Div(rstd, one, sq, p);
            for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<float, LoadDist::DIST_NORM>(xf, hfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(scv, scfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(shv, shfp + cof);
                Mul(nrm, scv, rstd, p);
                MulAddDst(shv, xf, nrm, p);
                Cast<bfloat16_t, float, castF32ToBf16>(n16, shv, p);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(np + cof, n16, p);
                Cast<fp8_e4m3fn_t, float, castF32ToFp8>(f8, shv, p);
                DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(cp + cof, f8, p);
            }
        }
        xQ.FreeTensor(xi);
        nQ.EnQue(no);
        cQ.EnQue(co);
        auto noo = nQ.DeQue<bfloat16_t>();
        auto coo = cQ.DeQue<float8_e4m3_t>();
        DataCopy(GN[row * kAcolm], noo, kAcolm);
        DataCopy(GC[row * kAcolm], coo, kAcolm);
        nQ.FreeTensor(noo);
        cQ.FreeTensor(coo);
    }
}

// ---------------- RegBase AdaRMS gate + cast (writes hidden, normalized BF16, codes) ----------------
extern "C" __global__ __aicore__ void adarms_gate_cast_reg(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gate_style, GM_ADDR style,
    GM_ADDR hidden, GM_ADDR norm_out, GM_ADDR codes,
    uint32_t rows, uint32_t cols, float eps) {
    using namespace AscendC::Reg;
    using namespace r30;
    TPipe pipe;
    constexpr int DEPTH = 2;
    TQue<QuePosition::VECIN, DEPTH> xQ, yQ;
    TQue<QuePosition::VECOUT, DEPTH> hQ, nQ, cQ;
    TBuf<TPosition::VECCALC> bg16, bsc16, bsh16, bgf, bscf, bshf, bhf, bsum;
    pipe.InitBuffer(xQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(yQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(hQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(nQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(cQ, DEPTH, kAcolm * sizeof(float8_e4m3_t));
    pipe.InitBuffer(bg16, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bsc16, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bsh16, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bgf, kAcolm * sizeof(float));
    pipe.InitBuffer(bscf, kAcolm * sizeof(float));
    pipe.InitBuffer(bshf, kAcolm * sizeof(float));
    pipe.InitBuffer(bhf, kAcolm * sizeof(float));
    pipe.InitBuffer(bsum, 256);
    auto lg16 = bg16.Get<bfloat16_t>();
    auto lsc16 = bsc16.Get<bfloat16_t>();
    auto lsh16 = bsh16.Get<bfloat16_t>();
    auto lgf = bgf.Get<float>();
    auto lscf = bscf.Get<float>();
    auto lshf = bshf.Get<float>();
    auto lhf = bhf.Get<float>();
    auto lsum = bsum.Get<float>();
    GlobalTensor<bfloat16_t> GX, GY, GG, GS, GH, GN;
    GlobalTensor<float8_e4m3_t> GC;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate_style);
    GS.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    GN.SetGlobalBuffer((__gm__ bfloat16_t*)norm_out);
    GC.SetGlobalBuffer((__gm__ float8_e4m3_t*)codes);
    DataCopy(lg16, GG[2 * kAcolm], kAcolm);
    DataCopy(lsc16, GS, kAcolm);
    DataCopy(lsh16, GS[kAcolm], kAcolm);
    PipeBarrier<PIPE_ALL>();
    __local_mem__ bfloat16_t* g16p = (__local_mem__ bfloat16_t*)lg16.GetPhyAddr();
    __local_mem__ bfloat16_t* sc16p = (__local_mem__ bfloat16_t*)lsc16.GetPhyAddr();
    __local_mem__ bfloat16_t* sh16p = (__local_mem__ bfloat16_t*)lsh16.GetPhyAddr();
    __local_mem__ float* gfp = (__local_mem__ float*)lgf.GetPhyAddr();
    __local_mem__ float* scfp = (__local_mem__ float*)lscf.GetPhyAddr();
    __local_mem__ float* shfp = (__local_mem__ float*)lshf.GetPhyAddr();
    __local_mem__ float* hfp = (__local_mem__ float*)lhf.GetPhyAddr();
    __local_mem__ float* sump = (__local_mem__ float*)lsum.GetPhyAddr();
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> t16g, t16s, t16h;
        RegTensor<float> tg, ts, th;
        MaskReg p = CreateMask<float>();
        for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
            uint32_t off = i * kVL;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16g, g16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(tg, t16g, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(gfp + off, tg, p);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16s, sc16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(ts, t16s, p);
            Adds(ts, ts, 1.0f, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(scfp + off, ts, p);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16h, sh16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(th, t16h, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(shfp + off, th, p);
        }
    }
    PipeBarrier<PIPE_V>();
    const uint32_t stride = GetBlockNum();
    uint32_t row = GetBlockIdx();
    if (row >= rows) return;
    {
        auto x0 = xQ.AllocTensor<bfloat16_t>();
        auto y0 = yQ.AllocTensor<bfloat16_t>();
        DataCopy(x0, GX[row * kAcolm], kAcolm);
        DataCopy(y0, GY[row * kAcolm], kAcolm);
        xQ.EnQue(x0); yQ.EnQue(y0);
    }
    for (; row < rows; row += stride) {
        auto xi = xQ.DeQue<bfloat16_t>();
        auto yi = yQ.DeQue<bfloat16_t>();
        uint32_t next = row + stride;
        if (next < rows) {
            auto xn = xQ.AllocTensor<bfloat16_t>();
            auto yn = yQ.AllocTensor<bfloat16_t>();
            DataCopy(xn, GX[next * kAcolm], kAcolm);
            DataCopy(yn, GY[next * kAcolm], kAcolm);
            xQ.EnQue(xn); yQ.EnQue(yn);
        }
        auto ho = hQ.AllocTensor<bfloat16_t>();
        auto no = nQ.AllocTensor<bfloat16_t>();
        auto co = cQ.AllocTensor<float8_e4m3_t>();
        __local_mem__ bfloat16_t* xp = (__local_mem__ bfloat16_t*)xi.GetPhyAddr();
        __local_mem__ bfloat16_t* yp = (__local_mem__ bfloat16_t*)yi.GetPhyAddr();
        __local_mem__ bfloat16_t* hp = (__local_mem__ bfloat16_t*)ho.GetPhyAddr();
        __local_mem__ bfloat16_t* np = (__local_mem__ bfloat16_t*)no.GetPhyAddr();
        __local_mem__ fp8_e4m3fn_t* cp = (__local_mem__ fp8_e4m3fn_t*)co.GetPhyAddr();
        __VEC_SCOPE__ {
            RegTensor<bfloat16_t> b16, r16, h16, n16;
            RegTensor<float> xf, rf, gf, hf, sq, acc, sum, var, rstd, one, scv, shv, nrm;
            RegTensor<fp8_e4m3fn_t> f8;
            MaskReg p = CreateMask<float>();
            uint32_t oneCount = 1;
            MaskReg pOne = UpdateMask<float>(oneCount);
            Duplicate(acc, 0.0f, p);
            for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b16, xp + cof);
                Cast<float, bfloat16_t, castBf16ToF32>(xf, b16, p);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(r16, yp + cof);
                Cast<float, bfloat16_t, castBf16ToF32>(rf, r16, p);
                DataCopy<float, LoadDist::DIST_NORM>(gf, gfp + cof);
                MulAddDst(rf, xf, gf, p);
                Cast<bfloat16_t, float, castF32ToBf16>(h16, rf, p);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(hp + cof, h16, p);
                DataCopy<float, StoreDist::DIST_NORM_B32>(hfp + cof, rf, p);
                MulAddDst(acc, rf, rf, p);
            }
            ReduceSum(sum, acc, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(sump, sum, pOne);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            DataCopy<float, LoadDist::DIST_BRC_B32>(var, sump);
            Muls(var, var, 1.0f / (float)kAcolm, p);
            Adds(var, var, eps, p);
            Duplicate(one, 1.0f, p);
            Sqrt(sq, var, p);
            Div(rstd, one, sq, p);
            for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<float, LoadDist::DIST_NORM>(hf, hfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(scv, scfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(shv, shfp + cof);
                Mul(nrm, scv, rstd, p);
                MulAddDst(shv, hf, nrm, p);
                Cast<bfloat16_t, float, castF32ToBf16>(n16, shv, p);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(np + cof, n16, p);
                Cast<fp8_e4m3fn_t, float, castF32ToFp8>(f8, shv, p);
                DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(cp + cof, f8, p);
            }
        }
        xQ.FreeTensor(xi);
        yQ.FreeTensor(yi);
        hQ.EnQue(ho);
        nQ.EnQue(no);
        cQ.EnQue(co);
        auto hoo = hQ.DeQue<bfloat16_t>();
        auto noo = nQ.DeQue<bfloat16_t>();
        auto coo = cQ.DeQue<float8_e4m3_t>();
        DataCopy(GH[row * kAcolm], hoo, kAcolm);
        DataCopy(GN[row * kAcolm], noo, kAcolm);
        DataCopy(GC[row * kAcolm], coo, kAcolm);
        hQ.FreeTensor(hoo);
        nQ.FreeTensor(noo);
        cQ.FreeTensor(coo);
    }
}


extern "C" __global__ __aicore__ void adarms_cast_codes_only_reg(
    GM_ADDR x, GM_ADDR style, GM_ADDR codes,
    uint32_t rows, uint32_t cols, float eps) {
    using namespace AscendC::Reg;
    using namespace r30;
    TPipe pipe;
    constexpr int DEPTH = 2;
    TQue<QuePosition::VECIN, DEPTH> xQ;
    TQue<QuePosition::VECOUT, DEPTH> cQ;
    TBuf<TPosition::VECCALC> bsc16, bsh16, bscf, bshf, bhf, bsum;
    pipe.InitBuffer(xQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(cQ, DEPTH, kAcolm * sizeof(float8_e4m3_t));
    pipe.InitBuffer(bsc16, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bsh16, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bscf, kAcolm * sizeof(float));
    pipe.InitBuffer(bshf, kAcolm * sizeof(float));
    pipe.InitBuffer(bhf, kAcolm * sizeof(float));
    pipe.InitBuffer(bsum, 256);
    auto lsc16 = bsc16.Get<bfloat16_t>();
    auto lsh16 = bsh16.Get<bfloat16_t>();
    auto lscf = bscf.Get<float>();
    auto lshf = bshf.Get<float>();
    auto lhf = bhf.Get<float>();
    auto lsum = bsum.Get<float>();
    GlobalTensor<bfloat16_t> GX, GS;
    GlobalTensor<float8_e4m3_t> GC;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GS.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    GC.SetGlobalBuffer((__gm__ float8_e4m3_t*)codes);
    DataCopy(lsc16, GS, kAcolm);
    DataCopy(lsh16, GS[kAcolm], kAcolm);
    PipeBarrier<PIPE_ALL>();
    __local_mem__ bfloat16_t* sc16p = (__local_mem__ bfloat16_t*)lsc16.GetPhyAddr();
    __local_mem__ bfloat16_t* sh16p = (__local_mem__ bfloat16_t*)lsh16.GetPhyAddr();
    __local_mem__ float* scfp = (__local_mem__ float*)lscf.GetPhyAddr();
    __local_mem__ float* shfp = (__local_mem__ float*)lshf.GetPhyAddr();
    __local_mem__ float* hfp = (__local_mem__ float*)lhf.GetPhyAddr();
    __local_mem__ float* sump = (__local_mem__ float*)lsum.GetPhyAddr();
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> t16s, t16h;
        RegTensor<float> ts, th;
        MaskReg p = CreateMask<float>();
        for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
            uint32_t off = i * kVL;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16s, sc16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(ts, t16s, p);
            Adds(ts, ts, 1.0f, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(scfp + off, ts, p);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16h, sh16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(th, t16h, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(shfp + off, th, p);
        }
    }
    PipeBarrier<PIPE_V>();
    const uint32_t stride = GetBlockNum();
    uint32_t row = GetBlockIdx();
    if (row >= rows) return;
    {
        auto x0 = xQ.AllocTensor<bfloat16_t>();
        DataCopy(x0, GX[row * kAcolm], kAcolm);
        xQ.EnQue(x0);
    }
    for (; row < rows; row += stride) {
        auto xi = xQ.DeQue<bfloat16_t>();
        uint32_t next = row + stride;
        if (next < rows) {
            auto xn = xQ.AllocTensor<bfloat16_t>();
            DataCopy(xn, GX[next * kAcolm], kAcolm);
            xQ.EnQue(xn);
        }
        auto co = cQ.AllocTensor<float8_e4m3_t>();
        __local_mem__ bfloat16_t* xp = (__local_mem__ bfloat16_t*)xi.GetPhyAddr();
        __local_mem__ fp8_e4m3fn_t* cp = (__local_mem__ fp8_e4m3fn_t*)co.GetPhyAddr();
        __VEC_SCOPE__ {
            RegTensor<bfloat16_t> x16;
            RegTensor<float> xf, sq, acc, sum, var, rstd, one, scv, shv, nrm, v;
            RegTensor<fp8_e4m3fn_t> f8;
            MaskReg p = CreateMask<float>();
            uint32_t oneCount = 1;
            MaskReg pOne = UpdateMask<float>(oneCount);
            Duplicate(acc, 0.0f, p);
            for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x16, xp + cof);
                Cast<float, bfloat16_t, castBf16ToF32>(xf, x16, p);
                DataCopy<float, StoreDist::DIST_NORM_B32>(hfp + cof, xf, p);
                MulAddDst(acc, xf, xf, p);
            }
            ReduceSum(sum, acc, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(sump, sum, pOne);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            DataCopy<float, LoadDist::DIST_BRC_B32>(var, sump);
            Muls(var, var, 1.0f / (float)kAcolm, p);
            Adds(var, var, eps, p);
            Duplicate(one, 1.0f, p);
            Sqrt(sq, var, p);
            Div(rstd, one, sq, p);
            for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<float, LoadDist::DIST_NORM>(xf, hfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(scv, scfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(shv, shfp + cof);
                Mul(nrm, scv, rstd, p);
                MulAddDst(shv, xf, nrm, p);
                Cast<fp8_e4m3fn_t, float, castF32ToFp8>(f8, shv, p);
                DataCopy<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(cp + cof, f8, p);
            }
        }
        xQ.FreeTensor(xi);
        cQ.EnQue(co);
        auto coo = cQ.DeQue<float8_e4m3_t>();
        DataCopy(GC[row * kAcolm], coo, kAcolm);
        cQ.FreeTensor(coo);
    }
}


extern "C" __global__ __aicore__ void adarms_gate_cast_norm_reg(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gate_style, GM_ADDR style,
    GM_ADDR hidden, GM_ADDR norm_out,
    uint32_t rows, uint32_t cols, float eps) {
    using namespace AscendC::Reg;
    using namespace r30;
    TPipe pipe;
    constexpr int DEPTH = 2;
    TQue<QuePosition::VECIN, DEPTH> xQ, yQ;
    TQue<QuePosition::VECOUT, DEPTH> hQ, nQ;
    TBuf<TPosition::VECCALC> bg16, bsc16, bsh16, bgf, bscf, bshf, bhf, bsum;
    pipe.InitBuffer(xQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(yQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(hQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(nQ, DEPTH, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bg16, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bsc16, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bsh16, kAcolm * sizeof(bfloat16_t));
    pipe.InitBuffer(bgf, kAcolm * sizeof(float));
    pipe.InitBuffer(bscf, kAcolm * sizeof(float));
    pipe.InitBuffer(bshf, kAcolm * sizeof(float));
    pipe.InitBuffer(bhf, kAcolm * sizeof(float));
    pipe.InitBuffer(bsum, 256);
    auto lg16 = bg16.Get<bfloat16_t>();
    auto lsc16 = bsc16.Get<bfloat16_t>();
    auto lsh16 = bsh16.Get<bfloat16_t>();
    auto lgf = bgf.Get<float>();
    auto lscf = bscf.Get<float>();
    auto lshf = bshf.Get<float>();
    auto lhf = bhf.Get<float>();
    auto lsum = bsum.Get<float>();
    GlobalTensor<bfloat16_t> GX, GY, GG, GS, GH, GN;
    GX.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    GY.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    GG.SetGlobalBuffer((__gm__ bfloat16_t*)gate_style);
    GS.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    GH.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    GN.SetGlobalBuffer((__gm__ bfloat16_t*)norm_out);
    DataCopy(lg16, GG[2 * kAcolm], kAcolm);
    DataCopy(lsc16, GS, kAcolm);
    DataCopy(lsh16, GS[kAcolm], kAcolm);
    PipeBarrier<PIPE_ALL>();
    __local_mem__ bfloat16_t* g16p = (__local_mem__ bfloat16_t*)lg16.GetPhyAddr();
    __local_mem__ bfloat16_t* sc16p = (__local_mem__ bfloat16_t*)lsc16.GetPhyAddr();
    __local_mem__ bfloat16_t* sh16p = (__local_mem__ bfloat16_t*)lsh16.GetPhyAddr();
    __local_mem__ float* gfp = (__local_mem__ float*)lgf.GetPhyAddr();
    __local_mem__ float* scfp = (__local_mem__ float*)lscf.GetPhyAddr();
    __local_mem__ float* shfp = (__local_mem__ float*)lshf.GetPhyAddr();
    __local_mem__ float* hfp = (__local_mem__ float*)lhf.GetPhyAddr();
    __local_mem__ float* sump = (__local_mem__ float*)lsum.GetPhyAddr();
    __VEC_SCOPE__ {
        RegTensor<bfloat16_t> t16g, t16s, t16h;
        RegTensor<float> tg, ts, th;
        MaskReg p = CreateMask<float>();
        for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
            uint32_t off = i * kVL;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16g, g16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(tg, t16g, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(gfp + off, tg, p);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16s, sc16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(ts, t16s, p);
            Adds(ts, ts, 1.0f, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(scfp + off, ts, p);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(t16h, sh16p + off);
            Cast<float, bfloat16_t, castBf16ToF32>(th, t16h, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(shfp + off, th, p);
        }
    }
    PipeBarrier<PIPE_V>();
    const uint32_t stride = GetBlockNum();
    uint32_t row = GetBlockIdx();
    if (row >= rows) return;
    {
        auto x0 = xQ.AllocTensor<bfloat16_t>();
        auto y0 = yQ.AllocTensor<bfloat16_t>();
        DataCopy(x0, GX[row * kAcolm], kAcolm);
        DataCopy(y0, GY[row * kAcolm], kAcolm);
        xQ.EnQue(x0); yQ.EnQue(y0);
    }
    for (; row < rows; row += stride) {
        auto xi = xQ.DeQue<bfloat16_t>();
        auto yi = yQ.DeQue<bfloat16_t>();
        uint32_t next = row + stride;
        if (next < rows) {
            auto xn = xQ.AllocTensor<bfloat16_t>();
            auto yn = yQ.AllocTensor<bfloat16_t>();
            DataCopy(xn, GX[next * kAcolm], kAcolm);
            DataCopy(yn, GY[next * kAcolm], kAcolm);
            xQ.EnQue(xn); yQ.EnQue(yn);
        }
        auto ho = hQ.AllocTensor<bfloat16_t>();
        auto no = nQ.AllocTensor<bfloat16_t>();
        __local_mem__ bfloat16_t* xp = (__local_mem__ bfloat16_t*)xi.GetPhyAddr();
        __local_mem__ bfloat16_t* yp = (__local_mem__ bfloat16_t*)yi.GetPhyAddr();
        __local_mem__ bfloat16_t* hp = (__local_mem__ bfloat16_t*)ho.GetPhyAddr();
        __local_mem__ bfloat16_t* np = (__local_mem__ bfloat16_t*)no.GetPhyAddr();
        __VEC_SCOPE__ {
            RegTensor<bfloat16_t> b16, r16, h16, n16;
            RegTensor<float> xf, rf, gf, hf, sq, acc, sum, var, rstd, one, scv, shv, nrm;
            MaskReg p = CreateMask<float>();
            uint32_t oneCount = 1;
            MaskReg pOne = UpdateMask<float>(oneCount);
            Duplicate(acc, 0.0f, p);
            for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b16, xp + cof);
                Cast<float, bfloat16_t, castBf16ToF32>(xf, b16, p);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(r16, yp + cof);
                Cast<float, bfloat16_t, castBf16ToF32>(rf, r16, p);
                DataCopy<float, LoadDist::DIST_NORM>(gf, gfp + cof);
                MulAddDst(rf, xf, gf, p);
                Cast<bfloat16_t, float, castF32ToBf16>(h16, rf, p);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(hp + cof, h16, p);
                DataCopy<float, StoreDist::DIST_NORM_B32>(hfp + cof, rf, p);
                MulAddDst(acc, rf, rf, p);
            }
            ReduceSum(sum, acc, p);
            DataCopy<float, StoreDist::DIST_NORM_B32>(sump, sum, pOne);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            DataCopy<float, LoadDist::DIST_BRC_B32>(var, sump);
            Muls(var, var, 1.0f / (float)kAcolm, p);
            Adds(var, var, eps, p);
            Duplicate(one, 1.0f, p);
            Sqrt(sq, var, p);
            Div(rstd, one, sq, p);
            for (uint16_t i = 0; i < kAcolm / kVL; ++i) {
                uint32_t cof = i * kVL;
                DataCopy<float, LoadDist::DIST_NORM>(hf, hfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(scv, scfp + cof);
                DataCopy<float, LoadDist::DIST_NORM>(shv, shfp + cof);
                Mul(nrm, scv, rstd, p);
                MulAddDst(shv, hf, nrm, p);
                Cast<bfloat16_t, float, castF32ToBf16>(n16, shv, p);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(np + cof, n16, p);
            }
        }
        xQ.FreeTensor(xi);
        yQ.FreeTensor(yi);
        hQ.EnQue(ho);
        nQ.EnQue(no);
        auto hoo = hQ.DeQue<bfloat16_t>();
        auto noo = nQ.DeQue<bfloat16_t>();
        DataCopy(GH[row * kAcolm], hoo, kAcolm);
        DataCopy(GN[row * kAcolm], noo, kAcolm);
        hQ.FreeTensor(hoo);
        nQ.FreeTensor(noo);
    }
}


#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_adarms_gate_cast_codes_v2(void* stream,void* x,void* residual,void* gate_style,void* style,
                                                void* hidden,void* codes,uint32_t rows,uint32_t cols,float eps,uint32_t blocks) {
    fused_adarms_gate_cast_codes_v2<<<blocks,nullptr,stream>>>(x,residual,gate_style,style,hidden,codes,rows,cols,eps);return 0;}
extern "C" int launch_adarms_cast_codes_reg(void* stream, void* x, void* style, void* norm_out, void* codes, uint32_t rows, uint32_t cols, float eps, uint32_t blocks) {
    adarms_cast_codes_reg<<<blocks, nullptr, stream>>>(x, style, norm_out, codes, rows, cols, eps); return 0; }
extern "C" int launch_adarms_gate_cast_reg(void* stream, void* x, void* residual, void* gate_style, void* style, void* hidden, void* norm_out, void* codes, uint32_t rows, uint32_t cols, float eps, uint32_t blocks) {
    adarms_gate_cast_reg<<<blocks, nullptr, stream>>>(x, residual, gate_style, style, hidden, norm_out, codes, rows, cols, eps); return 0; }
extern "C" int launch_adarms_cast_codes_only_reg(void* stream, void* x, void* style, void* codes, uint32_t rows, uint32_t cols, float eps, uint32_t blocks) {
    adarms_cast_codes_only_reg<<<blocks, nullptr, stream>>>(x, style, codes, rows, cols, eps); return 0; }
extern "C" int launch_adarms_gate_cast_norm_reg(void* stream, void* x, void* residual, void* gate_style, void* style, void* hidden, void* norm_out, uint32_t rows, uint32_t cols, float eps, uint32_t blocks) {
    adarms_gate_cast_norm_reg<<<blocks, nullptr, stream>>>(x, residual, gate_style, style, hidden, norm_out, rows, cols, eps); return 0; }
#endif
