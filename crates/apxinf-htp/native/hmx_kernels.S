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
.global apx_hmx_f16_load_bias
.hidden apx_hmx_f16_load_bias
.type apx_hmx_f16_load_bias, @function
apx_hmx_f16_load_bias:
{
    bias = mxmem2(R0)
}
{
    jumpr R31
}
.size apx_hmx_f16_load_bias, .-apx_hmx_f16_load_bias

.p2align 4,,15
.global apx_hmx_f16_tile_nobias
.hidden apx_hmx_f16_tile_nobias
.type apx_hmx_f16_tile_nobias, @function
apx_hmx_f16_tile_nobias:
{
    mxclracc.hf
    R4 = #0
}
{
    activation.hf = mxmem(R0, R1):deep
    weight.hf = mxmem(R2, R1)
}
{
    mxmem(R3, R4):after.hf = acc
}
{
    jumpr R31
}
.size apx_hmx_f16_tile_nobias, .-apx_hmx_f16_tile_nobias

/* v79 HMX fp16 tile matmul for 33..64 K-tiles (splits 16-bit mxmem range).
 *   void apx_hmx_f16_tile2_nobias(const void *act, const void *wt,
 *                                 uint32_t ctrl2, void *out);
 * Hexagon C calling convention: R0=act, R1=wt, R2=ctrl2, R3=out.
 */
.p2align 4,,15
.global apx_hmx_f16_tile2_nobias
.hidden apx_hmx_f16_tile2_nobias
.type apx_hmx_f16_tile2_nobias, @function
apx_hmx_f16_tile2_nobias:
{
    R4 = ##0xFFFF
    R5 = #0
    mxclracc.hf
}
{
    activation.hf = mxmem(R0, R4):deep
    weight.hf = mxmem(R1, R4)
}
{
    R0 = add(R0, ##65536)
    R1 = add(R1, ##65536)
}
{
    activation.hf = mxmem(R0, R2):deep
    weight.hf = mxmem(R1, R2)
}
{
    mxmem(R3, R5):after.hf = acc
}
{
    jumpr R31
}
.size apx_hmx_f16_tile2_nobias, .-apx_hmx_f16_tile2_nobias

/* Tight hardware loop for QK^T (K=4 tiles = 8192 B per key block).
 *   void apx_hmx_f16_qk_row(const void *qa_g, const void *kw,
 *                           void *sp_g, uint32_t hl_nblk);
 * Requires hl_nblk > 0.
 */
.p2align 4,,15
.global apx_hmx_f16_qk_row
.hidden apx_hmx_f16_qk_row
.type apx_hmx_f16_qk_row, @function
apx_hmx_f16_qk_row:
{
    R4 = ##8191
    R5 = #0
    R6 = #8192
    R7 = #2048
}
{
    loop0(.Lqk_row_loop, R3)
}
.falign
.Lqk_row_loop:
{
    mxclracc.hf
}
{
    activation.hf = mxmem(R0, R4):deep
    weight.hf = mxmem(R1, R4)
}
{
    mxmem(R2, R5):after.hf = acc
}
{
    R1 = add(R1, R6)
    R2 = add(R2, R7)
}:endloop0
{
    jumpr R31
}
.size apx_hmx_f16_qk_row, .-apx_hmx_f16_qk_row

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

/* v79 INT-HMX W8A8 paired 64-col x 64-row kernel (64 K-tiles = 2048 elems).
 *   void apx_hmx_w8a8_load_bias4(const void *bias4);
 *   void apx_hmx_w8a8_64x64_2k(const void *act, const void *wt_pair, void *out4);
 */
.p2align 4,,15
.global apx_hmx_w8a8_load_bias4
.hidden apx_hmx_w8a8_load_bias4
.type apx_hmx_w8a8_load_bias4, @function
apx_hmx_w8a8_load_bias4:
{
    R1 = add(R0, #256)
    R2 = add(R0, #512)
}
{
    R3 = add(R0, #768)
    R1 = or(R1, #1)
}
{
    R2 = or(R2, #2)
    R3 = or(R3, #3)
}
{
    bias = mxmem2(R0)
}
{
    bias = mxmem2(R1)
}
{
    bias = mxmem2(R2)
}
{
    bias = mxmem2(R3)
}
{
    jumpr R31
}
.size apx_hmx_w8a8_load_bias4, .-apx_hmx_w8a8_load_bias4

.p2align 4,,15
.global apx_hmx_w8a8_64x64_2k
.hidden apx_hmx_w8a8_64x64_2k
.type apx_hmx_w8a8_64x64_2k, @function
apx_hmx_w8a8_64x64_2k:
{
    R3 = ##0xFFFF
    R4 = ##0xFFFF
}
{
    R5 = #0x7E0
    R6 = ##0x8001
}
{
    R7 = ##0x9002
    R8 = ##0xA001
}
{
    R9 = ##0xB002
    mxclracc
}
{
    activation.ub = mxmem(R0, R3):deep:cm
    weight.b = mxmem(R1, R4):deep
}
{
    R0 = add(R0, ##65536)
    R1 = add(R1, ##65536)
}
{
    activation.ub = mxmem(R0, R3):deep:cm
    weight.b = mxmem(R1, R4):deep
}
{
    cvt.ub = acc(R6)
}
{
    mxmem(R2, R5):cm = cvt
    R2 = add(R2, #2048)
}
{
    cvt.ub = acc(R7)
}
{
    mxmem(R2, R5):cm = cvt
    R2 = add(R2, #2048)
}
{
    cvt.ub = acc(R8)
}
{
    mxmem(R2, R5):cm = cvt
    R2 = add(R2, #2048)
}
{
    cvt.ub = acc(R9)
}
{
    mxmem(R2, R5):cm = cvt
}
{
    jumpr R31
}
.size apx_hmx_w8a8_64x64_2k, .-apx_hmx_w8a8_64x64_2k
