/* D-track revised decode GQA (3+3+2 single-row schedule) as a standalone
 * translation unit.  The out-of-line kernels live in the private section
 * .apx_gqa_d3 (placed after .apx_gqa_fixed by the linker), so the legacy R20
 * ops.o and every other existing object keep their exact code bytes,
 * addresses and alignment in the linked shared library.
 *
 * Only d3_gqa_lane_decode is externally visible (hidden); all helpers are
 * local copies of the R20 ops.c GQA helpers (same qf32 multiply/add tree,
 * horizontal sum, softmax and V accumulation order, so outputs stay bitwise
 * identical to the original tiles).  For any input outside the 3+3+2 fast
 * path, d3_gqa_lane_decode calls the original apx_gqa_lane_decode. */
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include "gqa_decode_d3.h"

typedef uint32_t u32v __attribute__((vector_size(128)));

#define D3_SECTION __attribute__((section(".apx_gqa_d3")))

extern __attribute__((visibility("hidden")))
void apx_gqa_lane_decode(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                         float *scratch, unsigned hq, unsigned hk, unsigned d,
                         unsigned visible, unsigned lane, unsigned lanes);

static inline u32v d3_vu(HVX_Vector v) { u32v r; __builtin_memcpy(&r,&v,128); return r; }
static inline HVX_Vector d3_loadu128(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v,p,128);
    return v;
}
static inline HVX_Vector d3_hv_sf_to_qf(HVX_Vector sf,HVX_Vector z) {
    return Q6_Vqf32_vadd_VsfVsf(sf,z);
}
static inline HVX_Vector d3_hv_qf_add(HVX_Vector a,HVX_Vector b) {
    return Q6_Vqf32_vadd_Vqf32Vqf32(a,b);
}
static inline HVX_Vector d3_hv_sf_add(HVX_Vector a,HVX_Vector b) {
    return Q6_Vsf_vadd_VsfVsf(a,b);
}
static inline HVX_Vector d3_hv_sf_sub(HVX_Vector a,HVX_Vector b) {
    return Q6_Vsf_vsub_VsfVsf(a,b);
}
static inline HVX_Vector d3_hv_sf_mul(HVX_Vector a,HVX_Vector b) {
    return Q6_Vsf_vmpy_VsfVsf(a,b);
}
static inline HVX_Vector d3_hv_from_u32v(u32v v) {
    HVX_Vector r; __builtin_memcpy(&r,&v,128); return r;
}
static inline HVX_Vector d3_loadv_aligned(const float *p) {
    HVX_Vector v; __builtin_memcpy(&v,__builtin_assume_aligned(p,128),128); return v;
}
static inline HVX_Vector d3_hv_qf_horiz_sum(HVX_Vector d) {
    d=d3_hv_qf_add(d,Q6_V_vror_VR(d,64));
    d=d3_hv_qf_add(d,Q6_V_vror_VR(d,32));
    d=d3_hv_qf_add(d,Q6_V_vror_VR(d,16));
    d=d3_hv_qf_add(d,Q6_V_vror_VR(d,8));
    d=d3_hv_qf_add(d,Q6_V_vror_VR(d,4));
    return d;
}
static inline HVX_Vector d3_hv_exp_poly_sf(HVX_Vector r) {
    HVX_Vector p=Q6_V_vsplat_R((int)0x3ab60b61u);
    p=d3_hv_sf_add(d3_hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3c088889u));
    p=d3_hv_sf_add(d3_hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3d2aaaabu));
    p=d3_hv_sf_add(d3_hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3e2aaaabu));
    p=d3_hv_sf_add(d3_hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3f000000u));
    p=d3_hv_sf_add(d3_hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3f800000u));
    p=d3_hv_sf_add(d3_hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3f800000u));
    return p;
}
static inline void d3_gqa_deint_pair(HVX_Vector a,HVX_Vector b,HVX_Vector *e,HVX_Vector *o) {
    HVX_VectorPair p=Q6_W_vdeal_VVR(b,a,64);
    HVX_Vector lo=Q6_V_lo_W(p), hi=Q6_V_hi_W(p);
    p=Q6_W_vdeal_VVR(hi,lo,32); lo=Q6_V_lo_W(p); hi=Q6_V_hi_W(p);
    p=Q6_W_vdeal_VVR(hi,lo,16); lo=Q6_V_lo_W(p); hi=Q6_V_hi_W(p);
    p=Q6_W_vdeal_VVR(hi,lo,8); lo=Q6_V_lo_W(p); hi=Q6_V_hi_W(p);
    p=Q6_W_vdeal_VVR(hi,lo,4); lo=Q6_V_lo_W(p); hi=Q6_V_hi_W(p);
    *e=lo; *o=hi;
}
static inline void d3_gqa_reint_pair(HVX_Vector e,HVX_Vector o,HVX_Vector *a,HVX_Vector *b) {
    HVX_VectorPair p=Q6_W_vdeal_VVR(o,e,4);
    HVX_Vector lo=Q6_V_lo_W(p), hi=Q6_V_hi_W(p);
    p=Q6_W_vdeal_VVR(hi,lo,8); lo=Q6_V_lo_W(p); hi=Q6_V_hi_W(p);
    p=Q6_W_vdeal_VVR(hi,lo,16); lo=Q6_V_lo_W(p); hi=Q6_V_hi_W(p);
    p=Q6_W_vdeal_VVR(hi,lo,32); lo=Q6_V_lo_W(p); hi=Q6_V_hi_W(p);
    p=Q6_W_vdeal_VVR(hi,lo,64); lo=Q6_V_lo_W(p); hi=Q6_V_hi_W(p);
    *a=lo; *b=hi;
}
static inline HVX_Vector d3_gqa_qf_add(HVX_Vector a,HVX_Vector b) {
    return Q6_Vqf32_vadd_Vqf32Vqf32(a,b);
}
static inline HVX_Vector d3_gqa_qf_mul(HVX_Vector a,HVX_Vector b) {
    return Q6_Vqf32_vmpy_Vqf32Vqf32(a,b);
}
static inline HVX_Vector d3_gqa_sf_to_qf(HVX_Vector sf,HVX_Vector z) {
    return Q6_Vqf32_vadd_VsfVsf(sf,z);
}
static inline void d3_gqa_hf_to_qf_pair(HVX_Vector raw,HVX_Vector ones,
                                        HVX_Vector *e,HVX_Vector *o) {
    const HVX_VectorPair p=Q6_Wqf32_vmpy_VhfVhf(raw,ones);
    *e=Q6_V_lo_W(p); *o=Q6_V_hi_W(p);
}
static inline float d3_gqa_sf_lane0(HVX_Vector v) {
    const int32_t bits=Q6_R_vextract_VR(v,0);
    float f; __builtin_memcpy(&f,&bits,4); return f;
}
static inline HVX_Vector d3_gqa_load_wq(const float *sc,unsigned p) {
    int32_t bits; __builtin_memcpy(&bits,&sc[p],4);
    return Q6_V_vsplat_R((int)bits);
}
static inline void d3_gqa_load_q(const float *p,HVX_Vector zero,HVX_Vector *q0,HVX_Vector *q1,
                                 HVX_Vector *q2,HVX_Vector *q3) {
    HVX_Vector e,o;
    d3_gqa_deint_pair(d3_loadu128(p),d3_loadu128(p+32),&e,&o);
    *q0=d3_gqa_sf_to_qf(e,zero); *q1=d3_gqa_sf_to_qf(o,zero);
    d3_gqa_deint_pair(d3_loadu128(p+64),d3_loadu128(p+96),&e,&o);
    *q2=d3_gqa_sf_to_qf(e,zero); *q3=d3_gqa_sf_to_qf(o,zero);
}
static inline void d3_gqa_store4(float *op,HVX_Vector a0,HVX_Vector a1,HVX_Vector a2,HVX_Vector a3,
                                 HVX_Vector invq) {
    HVX_Vector s0=Q6_Vsf_equals_Vqf32(d3_gqa_qf_mul(a0,invq));
    HVX_Vector s1=Q6_Vsf_equals_Vqf32(d3_gqa_qf_mul(a1,invq));
    HVX_Vector s2=Q6_Vsf_equals_Vqf32(d3_gqa_qf_mul(a2,invq));
    HVX_Vector s3=Q6_Vsf_equals_Vqf32(d3_gqa_qf_mul(a3,invq));
    HVX_Vector r0,r1,r2,r3;
    d3_gqa_reint_pair(s0,s1,&r0,&r1);
    d3_gqa_reint_pair(s2,s3,&r2,&r3);
    __builtin_memcpy(op,&r0,128);
    __builtin_memcpy(op+32,&r1,128);
    __builtin_memcpy(op+64,&r2,128);
    __builtin_memcpy(op+96,&r3,128);
}
static inline float d3_gqa_vec_hmax(const float *sc,unsigned stride) {
    HVX_Vector mx=d3_loadv_aligned(sc);
    for (unsigned off=32;off<stride;off+=32) {
        const HVX_Vector v=d3_loadv_aligned(sc+off);
        mx=Q6_Vsf_vfmax_VsfVsf(mx,v);
    }
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,64));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,32));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,16));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,8));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,4));
    return d3_gqa_sf_lane0(mx);
}
// Vector softmax over visible padded to stride (multiple of 32). Raw scores
// are converted in place to qf32 exp weights; returns 1/sum(weights).
static __attribute__((noinline)) D3_SECTION float d3_gqa_softmax_q(float *sc,unsigned visible,unsigned stride) {
    const float neg_big=-1.0e30f;
    for (unsigned p=visible;p<stride;p++) sc[p]=neg_big;
    const HVX_Vector zero=Q6_V_vzero();
    const float mx=d3_gqa_vec_hmax(sc,stride);
    int32_t mxbits; __builtin_memcpy(&mxbits,&mx,4);
    const HVX_Vector max_sf=Q6_V_vsplat_R((int)mxbits);
    const float scale=1.0f/sqrtf(128.0f);
    int32_t scbits; __builtin_memcpy(&scbits,&scale,4);
    const HVX_Vector scale_sf=Q6_V_vsplat_R((int)scbits);
    const HVX_Vector log2e_sf=Q6_V_vsplat_R((int)0x3fb8aa3bu);
    const HVX_Vector magic_sf=Q6_V_vsplat_R((int)0x4b400000u);
    const HVX_Vector hi_sf=Q6_V_vsplat_R((int)0x3f317200u);
    const HVX_Vector lo_sf=Q6_V_vsplat_R((int)0x35bfbe8eu);
    const HVX_Vector neg80_sf=Q6_V_vsplat_R((int)0xC2A00000u);
    const HVX_Vector bias127=Q6_V_vsplat_R(127);
    HVX_Vector sum_q=Q6_Vqf32_vadd_VsfVsf(zero,zero);
    for (unsigned off=0;off<stride;off+=32) {
        const HVX_Vector s=d3_loadv_aligned(sc+off);
        const HVX_Vector d=Q6_Vsf_vfmax_VsfVsf(
            d3_hv_sf_mul(d3_hv_sf_sub(s,max_sf),scale_sf),neg80_sf);
        const HVX_Vector y=d3_hv_sf_mul(d,log2e_sf);
        const HVX_Vector z=d3_hv_sf_add(y,magic_sf);
        const HVX_Vector nf=d3_hv_sf_sub(z,magic_sf);
        HVX_Vector r=d3_hv_sf_sub(d,d3_hv_sf_mul(nf,hi_sf));
        r=d3_hv_sf_sub(r,d3_hv_sf_mul(nf,lo_sf));
        const HVX_Vector p=d3_hv_exp_poly_sf(r);
        const u32v sb=(d3_vu(z)+d3_vu(bias127))<<23;
        const HVX_Vector w_sf=d3_hv_sf_mul(p,d3_hv_from_u32v(sb));
        const HVX_Vector w_q=d3_hv_sf_to_qf(w_sf,zero);
        sum_q=d3_hv_qf_add(sum_q,w_q);
        __builtin_memcpy(__builtin_assume_aligned(sc+off,128),&w_q,128);
    }
    const HVX_Vector sum_sf=Q6_Vsf_equals_Vqf32(d3_hv_qf_horiz_sum(sum_q));
    return 1.0f/d3_gqa_sf_lane0(sum_sf);
}
// Split pass helpers keep each loop's live HVX set below 32 registers so the
// qf32 accumulators stay in registers without conversions or spills.
static __attribute__((noinline)) D3_SECTION void d3_apx_gqa_p1_2(const float *q,const uint16_t *kp,
    unsigned stride,unsigned visible,float *sc0,float *sc1) {
    const HVX_Vector zero=Q6_V_vzero();
    const HVX_Vector ones=Q6_V_vsplat_R(0x3c003c00);
    HVX_Vector q00,q01,q02,q03,q10,q11,q12,q13;
    d3_gqa_load_q(q,zero,&q00,&q01,&q02,&q03);
    d3_gqa_load_q(q+128,zero,&q10,&q11,&q12,&q13);
    for (unsigned p=0;p<visible;p++) {
        const uint16_t *row=kp+(size_t)p*stride;
        HVX_Vector k0,k1,k2,k3;
        d3_gqa_hf_to_qf_pair(d3_loadu128(row),ones,&k0,&k1);
        d3_gqa_hf_to_qf_pair(d3_loadu128(row+64),ones,&k2,&k3);
        HVX_Vector a=d3_gqa_qf_mul(q00,k0);
        HVX_Vector b=d3_gqa_qf_mul(q10,k0);
        a=d3_gqa_qf_add(a,d3_gqa_qf_mul(q01,k1));
        b=d3_gqa_qf_add(b,d3_gqa_qf_mul(q11,k1));
        a=d3_gqa_qf_add(a,d3_gqa_qf_mul(q02,k2));
        b=d3_gqa_qf_add(b,d3_gqa_qf_mul(q12,k2));
        a=d3_gqa_qf_add(a,d3_gqa_qf_mul(q03,k3));
        b=d3_gqa_qf_add(b,d3_gqa_qf_mul(q13,k3));
        const HVX_Vector s0=Q6_Vsf_equals_Vqf32(d3_hv_qf_horiz_sum(a));
        const HVX_Vector s1=Q6_Vsf_equals_Vqf32(d3_hv_qf_horiz_sum(b));
        const int32_t b0=Q6_R_vextract_VR(s0,0);
        const int32_t b1=Q6_R_vextract_VR(s1,0);
        __builtin_memcpy(&sc0[p],&b0,4);
        __builtin_memcpy(&sc1[p],&b1,4);
    }
}
static __attribute__((noinline)) D3_SECTION void d3_apx_gqa_p2_2(float *out,const uint16_t *vp,
    unsigned stride,unsigned visible,const float *sc0,const float *sc1,
    float inv0,float inv1) {
    const HVX_Vector zero=Q6_V_vzero();
    const HVX_Vector ones=Q6_V_vsplat_R(0x3c003c00);
    HVX_Vector a00,a01,a02,a03,a10,a11,a12,a13;
    {
        HVX_Vector v0,v1,v2,v3;
        d3_gqa_hf_to_qf_pair(d3_loadu128(vp),ones,&v0,&v1);
        d3_gqa_hf_to_qf_pair(d3_loadu128(vp+64),ones,&v2,&v3);
        const HVX_Vector w0q=d3_gqa_load_wq(sc0,0);
        a00=d3_gqa_qf_mul(w0q,v0); a01=d3_gqa_qf_mul(w0q,v1);
        a02=d3_gqa_qf_mul(w0q,v2); a03=d3_gqa_qf_mul(w0q,v3);
        const HVX_Vector w1q=d3_gqa_load_wq(sc1,0);
        a10=d3_gqa_qf_mul(w1q,v0); a11=d3_gqa_qf_mul(w1q,v1);
        a12=d3_gqa_qf_mul(w1q,v2); a13=d3_gqa_qf_mul(w1q,v3);
    }
    for (unsigned p=1;p<visible;p++) {
        const uint16_t *row=vp+(size_t)p*stride;
        HVX_Vector v0,v1,v2,v3;
        d3_gqa_hf_to_qf_pair(d3_loadu128(row),ones,&v0,&v1);
        d3_gqa_hf_to_qf_pair(d3_loadu128(row+64),ones,&v2,&v3);
        const HVX_Vector w0q=d3_gqa_load_wq(sc0,p);
        a00=d3_gqa_qf_add(a00,d3_gqa_qf_mul(w0q,v0)); a01=d3_gqa_qf_add(a01,d3_gqa_qf_mul(w0q,v1));
        a02=d3_gqa_qf_add(a02,d3_gqa_qf_mul(w0q,v2)); a03=d3_gqa_qf_add(a03,d3_gqa_qf_mul(w0q,v3));
        const HVX_Vector w1q=d3_gqa_load_wq(sc1,p);
        a10=d3_gqa_qf_add(a10,d3_gqa_qf_mul(w1q,v0)); a11=d3_gqa_qf_add(a11,d3_gqa_qf_mul(w1q,v1));
        a12=d3_gqa_qf_add(a12,d3_gqa_qf_mul(w1q,v2)); a13=d3_gqa_qf_add(a13,d3_gqa_qf_mul(w1q,v3));
    }
    int32_t i0,i1;
    __builtin_memcpy(&i0,&inv0,4); __builtin_memcpy(&i1,&inv1,4);
    const HVX_Vector inv0q=d3_gqa_sf_to_qf(Q6_V_vsplat_R((int)i0),zero);
    const HVX_Vector inv1q=d3_gqa_sf_to_qf(Q6_V_vsplat_R((int)i1),zero);
    d3_gqa_store4(out,a00,a01,a02,a03,inv0q);
    d3_gqa_store4(out+128,a10,a11,a12,a13,inv1q);
}
/* Three query heads sharing one KV head.  Each head keeps the exact qf32
 * multiply/add tree, horizontal sum, softmax and V accumulation order of the
 * pair/single tiles above; only the per-position K and V loads and their
 * fp16->qf32 conversions are shared by three heads instead of two. */
static __attribute__((noinline)) D3_SECTION void d3_apx_gqa_p1_3(const float *q,const uint16_t *kp,
    unsigned stride,unsigned visible,float *sc0,float *sc1,float *sc2) {
    const HVX_Vector zero=Q6_V_vzero();
    const HVX_Vector ones=Q6_V_vsplat_R(0x3c003c00);
    HVX_Vector q00,q01,q02,q03,q10,q11,q12,q13,q20,q21,q22,q23;
    d3_gqa_load_q(q,zero,&q00,&q01,&q02,&q03);
    d3_gqa_load_q(q+128,zero,&q10,&q11,&q12,&q13);
    d3_gqa_load_q(q+256,zero,&q20,&q21,&q22,&q23);
    for (unsigned p=0;p<visible;p++) {
        const uint16_t *row=kp+(size_t)p*stride;
        HVX_Vector k0,k1,k2,k3;
        d3_gqa_hf_to_qf_pair(d3_loadu128(row),ones,&k0,&k1);
        d3_gqa_hf_to_qf_pair(d3_loadu128(row+64),ones,&k2,&k3);
        HVX_Vector a=d3_gqa_qf_mul(q00,k0);
        HVX_Vector b=d3_gqa_qf_mul(q10,k0);
        HVX_Vector c=d3_gqa_qf_mul(q20,k0);
        a=d3_gqa_qf_add(a,d3_gqa_qf_mul(q01,k1));
        b=d3_gqa_qf_add(b,d3_gqa_qf_mul(q11,k1));
        c=d3_gqa_qf_add(c,d3_gqa_qf_mul(q21,k1));
        a=d3_gqa_qf_add(a,d3_gqa_qf_mul(q02,k2));
        b=d3_gqa_qf_add(b,d3_gqa_qf_mul(q12,k2));
        c=d3_gqa_qf_add(c,d3_gqa_qf_mul(q22,k2));
        a=d3_gqa_qf_add(a,d3_gqa_qf_mul(q03,k3));
        b=d3_gqa_qf_add(b,d3_gqa_qf_mul(q13,k3));
        c=d3_gqa_qf_add(c,d3_gqa_qf_mul(q23,k3));
        const HVX_Vector s0=Q6_Vsf_equals_Vqf32(d3_hv_qf_horiz_sum(a));
        const HVX_Vector s1=Q6_Vsf_equals_Vqf32(d3_hv_qf_horiz_sum(b));
        const HVX_Vector s2=Q6_Vsf_equals_Vqf32(d3_hv_qf_horiz_sum(c));
        const int32_t b0=Q6_R_vextract_VR(s0,0);
        const int32_t b1=Q6_R_vextract_VR(s1,0);
        const int32_t b2=Q6_R_vextract_VR(s2,0);
        __builtin_memcpy(&sc0[p],&b0,4);
        __builtin_memcpy(&sc1[p],&b1,4);
        __builtin_memcpy(&sc2[p],&b2,4);
    }
}
static __attribute__((noinline)) D3_SECTION void d3_apx_gqa_p2_3(float *out,const uint16_t *vp,
    unsigned stride,unsigned visible,const float *sc0,const float *sc1,const float *sc2,
    float inv0,float inv1,float inv2) {
    const HVX_Vector zero=Q6_V_vzero();
    const HVX_Vector ones=Q6_V_vsplat_R(0x3c003c00);
    HVX_Vector a00,a01,a02,a03,a10,a11,a12,a13,a20,a21,a22,a23;
    {
        HVX_Vector v0,v1,v2,v3;
        d3_gqa_hf_to_qf_pair(d3_loadu128(vp),ones,&v0,&v1);
        d3_gqa_hf_to_qf_pair(d3_loadu128(vp+64),ones,&v2,&v3);
        const HVX_Vector w0q=d3_gqa_load_wq(sc0,0);
        a00=d3_gqa_qf_mul(w0q,v0); a01=d3_gqa_qf_mul(w0q,v1);
        a02=d3_gqa_qf_mul(w0q,v2); a03=d3_gqa_qf_mul(w0q,v3);
        const HVX_Vector w1q=d3_gqa_load_wq(sc1,0);
        a10=d3_gqa_qf_mul(w1q,v0); a11=d3_gqa_qf_mul(w1q,v1);
        a12=d3_gqa_qf_mul(w1q,v2); a13=d3_gqa_qf_mul(w1q,v3);
        const HVX_Vector w2q=d3_gqa_load_wq(sc2,0);
        a20=d3_gqa_qf_mul(w2q,v0); a21=d3_gqa_qf_mul(w2q,v1);
        a22=d3_gqa_qf_mul(w2q,v2); a23=d3_gqa_qf_mul(w2q,v3);
    }
    for (unsigned p=1;p<visible;p++) {
        const uint16_t *row=vp+(size_t)p*stride;
        HVX_Vector v0,v1,v2,v3;
        d3_gqa_hf_to_qf_pair(d3_loadu128(row),ones,&v0,&v1);
        d3_gqa_hf_to_qf_pair(d3_loadu128(row+64),ones,&v2,&v3);
        const HVX_Vector w0q=d3_gqa_load_wq(sc0,p);
        a00=d3_gqa_qf_add(a00,d3_gqa_qf_mul(w0q,v0)); a01=d3_gqa_qf_add(a01,d3_gqa_qf_mul(w0q,v1));
        a02=d3_gqa_qf_add(a02,d3_gqa_qf_mul(w0q,v2)); a03=d3_gqa_qf_add(a03,d3_gqa_qf_mul(w0q,v3));
        const HVX_Vector w1q=d3_gqa_load_wq(sc1,p);
        a10=d3_gqa_qf_add(a10,d3_gqa_qf_mul(w1q,v0)); a11=d3_gqa_qf_add(a11,d3_gqa_qf_mul(w1q,v1));
        a12=d3_gqa_qf_add(a12,d3_gqa_qf_mul(w1q,v2)); a13=d3_gqa_qf_add(a13,d3_gqa_qf_mul(w1q,v3));
        const HVX_Vector w2q=d3_gqa_load_wq(sc2,p);
        a20=d3_gqa_qf_add(a20,d3_gqa_qf_mul(w2q,v0)); a21=d3_gqa_qf_add(a21,d3_gqa_qf_mul(w2q,v1));
        a22=d3_gqa_qf_add(a22,d3_gqa_qf_mul(w2q,v2)); a23=d3_gqa_qf_add(a23,d3_gqa_qf_mul(w2q,v3));
    }
    int32_t i0,i1,i2;
    __builtin_memcpy(&i0,&inv0,4); __builtin_memcpy(&i1,&inv1,4); __builtin_memcpy(&i2,&inv2,4);
    const HVX_Vector inv0q=d3_gqa_sf_to_qf(Q6_V_vsplat_R((int)i0),zero);
    const HVX_Vector inv1q=d3_gqa_sf_to_qf(Q6_V_vsplat_R((int)i1),zero);
    const HVX_Vector inv2q=d3_gqa_sf_to_qf(Q6_V_vsplat_R((int)i2),zero);
    d3_gqa_store4(out,a00,a01,a02,a03,inv0q);
    d3_gqa_store4(out+128,a10,a11,a12,a13,inv1q);
    d3_gqa_store4(out+256,a20,a21,a22,a23,inv2q);
}
static void d3_apx_gqa_tile2(float *out,const float *q,const uint16_t *kp,const uint16_t *vp,
                             unsigned stride,unsigned visible,float *scratch) {
    const unsigned sp=(visible+31u)&~31u;
    float *sc0=scratch,*sc1=scratch+sp;
    d3_apx_gqa_p1_2(q,kp,stride,visible,sc0,sc1);
    const float inv0=d3_gqa_softmax_q(sc0,visible,sp);
    const float inv1=d3_gqa_softmax_q(sc1,visible,sp);
    d3_apx_gqa_p2_2(out,vp,stride,visible,sc0,sc1,inv0,inv1);
}
static void d3_apx_gqa_tile3(float *out,const float *q,const uint16_t *kp,const uint16_t *vp,
                             unsigned stride,unsigned visible,float *scratch) {
    const unsigned sp=(visible+31u)&~31u;
    float *sc0=scratch,*sc1=scratch+sp,*sc2=scratch+2u*sp;
    d3_apx_gqa_p1_3(q,kp,stride,visible,sc0,sc1,sc2);
    const float inv0=d3_gqa_softmax_q(sc0,visible,sp);
    const float inv1=d3_gqa_softmax_q(sc1,visible,sp);
    const float inv2=d3_gqa_softmax_q(sc2,visible,sp);
    d3_apx_gqa_p2_3(out,vp,stride,visible,sc0,sc1,sc2,inv0,inv1,inv2);
}
__attribute__((visibility("hidden"))) D3_SECTION
void d3_gqa_lane_decode(float *out,const float *q,const uint16_t *k,const uint16_t *v,
                        float *scratch,unsigned hq,unsigned hk,unsigned d,unsigned visible,
                        unsigned lane,unsigned lanes) {
    if (d==128u && visible && hk && hq%hk==0) {
        const unsigned sp=(visible+31u)&~31u;
        if (hq==16u && hk==2u && 3u*sp<=4096u && (lanes==6u || lanes<=3u)) {
            const unsigned group=hq/hk, stride=hk*d;
            for (unsigned task=0;task<6u;task++) {
                if ((task % lanes)!=lane) continue;
                const unsigned kv=task/3u, slot=task%3u;
                const unsigned base=kv*group+slot*3u;
                const uint16_t *kp=k+kv*d, *vp=v+kv*d;
                if (slot<2u)
                    d3_apx_gqa_tile3(out+(size_t)base*d,q+(size_t)base*d,kp,vp,stride,visible,scratch);
                else
                    d3_apx_gqa_tile2(out+(size_t)base*d,q+(size_t)base*d,kp,vp,stride,visible,scratch);
            }
            return;
        }
    }
    apx_gqa_lane_decode(out,q,k,v,scratch,hq,hk,d,visible,lane,lanes);
}
