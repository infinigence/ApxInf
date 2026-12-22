.p2align 4,,15

/* Independent v79 HMX minimal fp16 tile matmul kernel.
 * C prototypes (internal to the apxinf cDSP skeleton):
 *   void apx_hmx_f16_tile(const void *act, uint32_t ctrl, const void *wt,
 *                         void *out, const void *bias, uint32_t zero);
 *   void apx_hmx_f16_begin(const void *bias);
 *   void apx_hmx_f16_accum(const void *act, const void *wt, uint32_t range);
 *   void apx_hmx_f16_store(void *out, uint32_t zero);
 * Hexagon C calling convention: R0..R5.  ctrl/range = 2048*K_tiles - 1.
 * fp16 HMX accumulates products; bias block holds the fp32->fp16 output
 * scale/bias pairing.  Callers issue syncht after an output batch.
 */
.global apx_hmx_f16_tile
.hidden apx_hmx_f16_tile
.type apx_hmx_f16_tile, @function
apx_hmx_f16_tile:
{
    bias = mxmem2(R4)
}
{
    mxclracc.hf
}
{
    activation.hf = mxmem(R0, R1):deep
    weight.hf = mxmem(R2, R1)
}
{
    mxmem(R3, R5):after.hf = acc
}
{
    jumpr R31
}
.size apx_hmx_f16_tile, .-apx_hmx_f16_tile

.p2align 4,,15
.global apx_hmx_f16_begin
.hidden apx_hmx_f16_begin
.type apx_hmx_f16_begin, @function
apx_hmx_f16_begin:
{
    bias = mxmem2(R0)
}
{
    mxclracc.hf
}
{
    jumpr R31
}
.size apx_hmx_f16_begin, .-apx_hmx_f16_begin

.p2align 4,,15
.global apx_hmx_f16_accum
.hidden apx_hmx_f16_accum
.type apx_hmx_f16_accum, @function
apx_hmx_f16_accum:
{
    activation.hf = mxmem(R0, R2):deep
    weight.hf = mxmem(R1, R2)
}
{
    jumpr R31
}
.size apx_hmx_f16_accum, .-apx_hmx_f16_accum

.p2align 4,,15
.global apx_hmx_f16_store
.hidden apx_hmx_f16_store
.type apx_hmx_f16_store, @function
apx_hmx_f16_store:
{
    mxmem(R0, R1):after.hf = acc
}
{
    jumpr R31
}
.size apx_hmx_f16_store, .-apx_hmx_f16_store
