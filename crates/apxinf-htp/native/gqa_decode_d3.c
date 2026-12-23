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
/* ---- v0.2b: Split-KV FlashDecoding (2 KV heads x 3 splits = 6 workers) ----
 * Each worker processes [p0, p1) for all 8 Q heads of its KV head in ONE pass
 * over K (direct fp16 x fp16 -> qf32 dot product, zero K conversion) and one
 * L1/L2-cached pass over V (two 4-head tiles sharing fp16->qf32 V loads),
 * then d3_gqa_split_merge combines the 3 splits via online softmax. */
enum { D3_SPLIT_MAX_LEN = 704, D3_SPLITS = 3 };
static _Alignas(128) float d3_split_sc[6][8][D3_SPLIT_MAX_LEN];
static _Alignas(128) float d3_split_out[6][8][128];
static _Alignas(128) float d3_split_max[6][32];
static _Alignas(128) float d3_split_sum[6][32];

static inline int d3_gqa_split_eligible(unsigned hq, unsigned hk, unsigned d,
                                        unsigned visible, unsigned lanes) {
    return d == 128u && hq == 16u && hk == 2u && lanes == 6u &&
           visible >= 24u && visible <= 2048u;
}

static inline float d3_scalar_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >= 0.0f) return 1.0f;
    const float log2e = 1.4426950408889634f;
    const float magic = 12582912.0f; /* 1.5 * 2^23: rounds to nearest int */
    const float ln2_hi = 0.693145751953125f;
    const float ln2_lo = 1.428606765330187e-6f;
    const float y = x * log2e;
    const float z = y + magic;
    const float nf = z - magic;
    float r = x - nf * ln2_hi;
    r = r - nf * ln2_lo;
    float p = 0x1.6c16c2p-10f; /* 1/720 (0x3ab60b61) */
    p = p * r + 0x1.111112p-7f;  /* 1/120 (0x3c088889) */
    p = p * r + 0x1.555556p-5f;  /* 1/24  (0x3d2aaaab) */
    p = p * r + 0x1.555556p-3f;  /* 1/6   (0x3e2aaaab) */
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    uint32_t zbits;
    __builtin_memcpy(&zbits, &z, 4);
    const uint32_t sbits = (zbits + 127u) << 23;
    float scale;
    __builtin_memcpy(&scale, &sbits, 4);
    return p * scale;
}

static __attribute__((noinline)) D3_SECTION float d3_gqa_softmax_split_q(
    float *sc, unsigned len, unsigned sp, float *out_max) {
    const float neg_big = -1.0e30f;
    for (unsigned p = len; p < sp; ++p) sc[p] = neg_big;
    const HVX_Vector zero = Q6_V_vzero();
    const float mx = d3_gqa_vec_hmax(sc, sp);
    *out_max = mx;
    int32_t mxbits; __builtin_memcpy(&mxbits, &mx, 4);
    const HVX_Vector max_sf = Q6_V_vsplat_R((int)mxbits);
    const float scale = 1.0f / sqrtf(128.0f);
    int32_t scbits; __builtin_memcpy(&scbits, &scale, 4);
    const HVX_Vector scale_sf = Q6_V_vsplat_R((int)scbits);
    const HVX_Vector log2e_sf = Q6_V_vsplat_R((int)0x3fb8aa3bu);
    const HVX_Vector magic_sf = Q6_V_vsplat_R((int)0x4b400000u);
    const HVX_Vector hi_sf = Q6_V_vsplat_R((int)0x3f317200u);
    const HVX_Vector lo_sf = Q6_V_vsplat_R((int)0x35bfbe8eu);
    const HVX_Vector neg80_sf = Q6_V_vsplat_R((int)0xC2A00000u);
    const HVX_Vector bias127 = Q6_V_vsplat_R(127);
    HVX_Vector sum_q = Q6_Vqf32_vadd_VsfVsf(zero, zero);
    for (unsigned off = 0; off < sp; off += 32u) {
        const HVX_Vector s = d3_loadv_aligned(sc + off);
        const HVX_Vector d = Q6_Vsf_vfmax_VsfVsf(
            d3_hv_sf_mul(d3_hv_sf_sub(s, max_sf), scale_sf), neg80_sf);
        const HVX_Vector y = d3_hv_sf_mul(d, log2e_sf);
        const HVX_Vector z = d3_hv_sf_add(y, magic_sf);
        const HVX_Vector nf = d3_hv_sf_sub(z, magic_sf);
        HVX_Vector r = d3_hv_sf_sub(d, d3_hv_sf_mul(nf, hi_sf));
        r = d3_hv_sf_sub(r, d3_hv_sf_mul(nf, lo_sf));
        const HVX_Vector p = d3_hv_exp_poly_sf(r);
        const u32v sb = (d3_vu(z) + d3_vu(bias127)) << 23;
        const HVX_Vector w_sf = d3_hv_sf_mul(p, d3_hv_from_u32v(sb));
        const HVX_Vector w_q = d3_hv_sf_to_qf(w_sf, zero);
        sum_q = d3_hv_qf_add(sum_q, w_q);
        __builtin_memcpy(__builtin_assume_aligned(sc + off, 128), &w_q, 128);
    }
    const HVX_Vector sum_sf = Q6_Vsf_equals_Vqf32(d3_hv_qf_horiz_sum(sum_q));
    return d3_gqa_sf_lane0(sum_sf);
}

static inline void d3_l2fetch(const void *p, uint32_t width, uint32_t stride, uint32_t height) {
    const uint64_t ctrl = Q6_P_combine_RR((int)stride, Q6_R_combine_RlRl((int)width, (int)height));
    Q6_l2fetch_AP((void *)(uintptr_t)p, ctrl);
}

static __attribute__((noinline)) D3_SECTION void d3_gqa_p1_4_hf(
    const float *q4, const uint16_t *kp, unsigned stride,
    unsigned p0, unsigned len, unsigned lane, unsigned h_base) {
    HVX_Vector qh0[4], qh1[4];
    for (unsigned h = 0; h < 4u; ++h) {
        const float *qp = q4 + (size_t)h * 128u;
        HVX_Vector e, o;
        d3_gqa_deint_pair(d3_loadu128(qp), d3_loadu128(qp + 32u), &e, &o);
        qh0[h] = Q6_Vhf_vcvt_VsfVsf(e, o);
        d3_gqa_deint_pair(d3_loadu128(qp + 64u), d3_loadu128(qp + 96u), &e, &o);
        qh1[h] = Q6_Vhf_vcvt_VsfVsf(e, o);
    }
    for (unsigned t = 0; t < len; ++t) {
        const uint16_t *row = kp + (size_t)(p0 + t) * stride;
        const HVX_Vector k0 = d3_loadu128(row);
        const HVX_Vector k1 = d3_loadu128(row + 64u);
        HVX_Vector s[4];
        for (unsigned h = 0; h < 4u; ++h) {
            const HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(qh0[h], k0);
            const HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(qh1[h], k1);
            s[h] = d3_hv_qf_add(d3_hv_qf_add(Q6_V_lo_W(m0), Q6_V_hi_W(m0)),
                                d3_hv_qf_add(Q6_V_lo_W(m1), Q6_V_hi_W(m1)));
        }
        /* Interleave horizontal reductions across all 4 heads to hide latency. */
        for (unsigned h = 0; h < 4u; ++h) s[h] = d3_hv_qf_add(s[h], Q6_V_vror_VR(s[h], 64));
        for (unsigned h = 0; h < 4u; ++h) s[h] = d3_hv_qf_add(s[h], Q6_V_vror_VR(s[h], 32));
        for (unsigned h = 0; h < 4u; ++h) s[h] = d3_hv_qf_add(s[h], Q6_V_vror_VR(s[h], 16));
        for (unsigned h = 0; h < 4u; ++h) s[h] = d3_hv_qf_add(s[h], Q6_V_vror_VR(s[h], 8));
        for (unsigned h = 0; h < 4u; ++h) s[h] = d3_hv_qf_add(s[h], Q6_V_vror_VR(s[h], 4));
        for (unsigned h = 0; h < 4u; ++h) {
            const HVX_Vector sf = Q6_Vsf_equals_Vqf32(s[h]);
            const int32_t bits = Q6_R_vextract_VR(sf, 0);
            __builtin_memcpy(&d3_split_sc[lane][h_base + h][t], &bits, 4);
        }
    }
}

static __attribute__((noinline)) D3_SECTION void d3_gqa_p2_3(
    float *out3, const uint16_t *vp, unsigned stride,
    unsigned p0, unsigned len, unsigned lane, unsigned h_base) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector ones = Q6_V_vsplat_R(0x3c003c00);
    const HVX_Vector one_q = d3_gqa_sf_to_qf(Q6_V_vsplat_R(0x3f800000), zero);
    const float *s0 = d3_split_sc[lane][h_base + 0u];
    const float *s1 = d3_split_sc[lane][h_base + 1u];
    const float *s2 = d3_split_sc[lane][h_base + 2u];
    HVX_Vector a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
    {
        const uint16_t *row = vp + (size_t)p0 * stride;
        HVX_Vector v0, v1, v2, v3;
        d3_gqa_hf_to_qf_pair(d3_loadu128(row), ones, &v0, &v1);
        d3_gqa_hf_to_qf_pair(d3_loadu128(row + 64u), ones, &v2, &v3);
        const HVX_Vector w0q = d3_gqa_load_wq(s0, 0);
        a00 = d3_gqa_qf_mul(w0q, v0); a01 = d3_gqa_qf_mul(w0q, v1);
        a02 = d3_gqa_qf_mul(w0q, v2); a03 = d3_gqa_qf_mul(w0q, v3);
        const HVX_Vector w1q = d3_gqa_load_wq(s1, 0);
        a10 = d3_gqa_qf_mul(w1q, v0); a11 = d3_gqa_qf_mul(w1q, v1);
        a12 = d3_gqa_qf_mul(w1q, v2); a13 = d3_gqa_qf_mul(w1q, v3);
        const HVX_Vector w2q = d3_gqa_load_wq(s2, 0);
        a20 = d3_gqa_qf_mul(w2q, v0); a21 = d3_gqa_qf_mul(w2q, v1);
        a22 = d3_gqa_qf_mul(w2q, v2); a23 = d3_gqa_qf_mul(w2q, v3);
    }
    for (unsigned t = 1u; t < len; ++t) {
        const uint16_t *row = vp + (size_t)(p0 + t) * stride;
        HVX_Vector v0, v1, v2, v3;
        d3_gqa_hf_to_qf_pair(d3_loadu128(row), ones, &v0, &v1);
        d3_gqa_hf_to_qf_pair(d3_loadu128(row + 64u), ones, &v2, &v3);
        const HVX_Vector w0q = d3_gqa_load_wq(s0, t);
        a00 = d3_gqa_qf_add(a00, d3_gqa_qf_mul(w0q, v0)); a01 = d3_gqa_qf_add(a01, d3_gqa_qf_mul(w0q, v1));
        a02 = d3_gqa_qf_add(a02, d3_gqa_qf_mul(w0q, v2)); a03 = d3_gqa_qf_add(a03, d3_gqa_qf_mul(w0q, v3));
        const HVX_Vector w1q = d3_gqa_load_wq(s1, t);
        a10 = d3_gqa_qf_add(a10, d3_gqa_qf_mul(w1q, v0)); a11 = d3_gqa_qf_add(a11, d3_gqa_qf_mul(w1q, v1));
        a12 = d3_gqa_qf_add(a12, d3_gqa_qf_mul(w1q, v2)); a13 = d3_gqa_qf_add(a13, d3_gqa_qf_mul(w1q, v3));
        const HVX_Vector w2q = d3_gqa_load_wq(s2, t);
        a20 = d3_gqa_qf_add(a20, d3_gqa_qf_mul(w2q, v0)); a21 = d3_gqa_qf_add(a21, d3_gqa_qf_mul(w2q, v1));
        a22 = d3_gqa_qf_add(a22, d3_gqa_qf_mul(w2q, v2)); a23 = d3_gqa_qf_add(a23, d3_gqa_qf_mul(w2q, v3));
    }
    d3_gqa_store4(out3 + 0u,   a00, a01, a02, a03, one_q);
    d3_gqa_store4(out3 + 128u, a10, a11, a12, a13, one_q);
    d3_gqa_store4(out3 + 256u, a20, a21, a22, a23, one_q);
}

static __attribute__((noinline)) D3_SECTION void d3_gqa_p2_2(
    float *out2, const uint16_t *vp, unsigned stride,
    unsigned p0, unsigned len, unsigned lane, unsigned h_base) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector ones = Q6_V_vsplat_R(0x3c003c00);
    const HVX_Vector one_q = d3_gqa_sf_to_qf(Q6_V_vsplat_R(0x3f800000), zero);
    const float *s0 = d3_split_sc[lane][h_base + 0u];
    const float *s1 = d3_split_sc[lane][h_base + 1u];
    HVX_Vector a00, a01, a02, a03, a10, a11, a12, a13;
    {
        const uint16_t *row = vp + (size_t)p0 * stride;
        HVX_Vector v0, v1, v2, v3;
        d3_gqa_hf_to_qf_pair(d3_loadu128(row), ones, &v0, &v1);
        d3_gqa_hf_to_qf_pair(d3_loadu128(row + 64u), ones, &v2, &v3);
        const HVX_Vector w0q = d3_gqa_load_wq(s0, 0);
        a00 = d3_gqa_qf_mul(w0q, v0); a01 = d3_gqa_qf_mul(w0q, v1);
        a02 = d3_gqa_qf_mul(w0q, v2); a03 = d3_gqa_qf_mul(w0q, v3);
        const HVX_Vector w1q = d3_gqa_load_wq(s1, 0);
        a10 = d3_gqa_qf_mul(w1q, v0); a11 = d3_gqa_qf_mul(w1q, v1);
        a12 = d3_gqa_qf_mul(w1q, v2); a13 = d3_gqa_qf_mul(w1q, v3);
    }
    for (unsigned t = 1u; t < len; ++t) {
        const uint16_t *row = vp + (size_t)(p0 + t) * stride;
        HVX_Vector v0, v1, v2, v3;
        d3_gqa_hf_to_qf_pair(d3_loadu128(row), ones, &v0, &v1);
        d3_gqa_hf_to_qf_pair(d3_loadu128(row + 64u), ones, &v2, &v3);
        const HVX_Vector w0q = d3_gqa_load_wq(s0, t);
        a00 = d3_gqa_qf_add(a00, d3_gqa_qf_mul(w0q, v0)); a01 = d3_gqa_qf_add(a01, d3_gqa_qf_mul(w0q, v1));
        a02 = d3_gqa_qf_add(a02, d3_gqa_qf_mul(w0q, v2)); a03 = d3_gqa_qf_add(a03, d3_gqa_qf_mul(w0q, v3));
        const HVX_Vector w1q = d3_gqa_load_wq(s1, t);
        a10 = d3_gqa_qf_add(a10, d3_gqa_qf_mul(w1q, v0)); a11 = d3_gqa_qf_add(a11, d3_gqa_qf_mul(w1q, v1));
        a12 = d3_gqa_qf_add(a12, d3_gqa_qf_mul(w1q, v2)); a13 = d3_gqa_qf_add(a13, d3_gqa_qf_mul(w1q, v3));
    }
    d3_gqa_store4(out2 + 0u,   a00, a01, a02, a03, one_q);
    d3_gqa_store4(out2 + 128u, a10, a11, a12, a13, one_q);
}

__attribute__((visibility("hidden"))) D3_SECTION
void d3_gqa_split_merge(float *out, unsigned hq, unsigned hk, unsigned d,
                        unsigned visible, unsigned lanes) {
    if (!d3_gqa_split_eligible(hq, hk, d, visible, lanes)) return;
    const float scale = 1.0f / sqrtf(128.0f);
    for (unsigned kv = 0; kv < 2u; ++kv) {
        const unsigned l0 = kv * 3u;
        for (unsigned h = 0; h < 8u; ++h) {
            const float m0 = d3_split_max[l0 + 0u][h];
            const float m1 = d3_split_max[l0 + 1u][h];
            const float m2 = d3_split_max[l0 + 2u][h];
            float mx = m0 > m1 ? m0 : m1;
            if (m2 > mx) mx = m2;
            const float a0 = d3_scalar_expf((m0 - mx) * scale);
            const float a1 = d3_scalar_expf((m1 - mx) * scale);
            const float a2 = d3_scalar_expf((m2 - mx) * scale);
            const float denom = a0 * d3_split_sum[l0 + 0u][h] +
                                a1 * d3_split_sum[l0 + 1u][h] +
                                a2 * d3_split_sum[l0 + 2u][h];
            const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            const float w0 = a0 * inv, w1 = a1 * inv, w2 = a2 * inv;
            int32_t b0, b1, b2;
            __builtin_memcpy(&b0, &w0, 4);
            __builtin_memcpy(&b1, &w1, 4);
            __builtin_memcpy(&b2, &w2, 4);
            const HVX_Vector vw0 = Q6_V_vsplat_R((int)b0);
            const HVX_Vector vw1 = Q6_V_vsplat_R((int)b1);
            const HVX_Vector vw2 = Q6_V_vsplat_R((int)b2);
            const float *o0 = d3_split_out[l0 + 0u][h];
            const float *o1 = d3_split_out[l0 + 1u][h];
            const float *o2 = d3_split_out[l0 + 2u][h];
            float *dst = out + (size_t)(kv * 8u + h) * 128u;
            for (unsigned c = 0; c < 128u; c += 32u) {
                HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(d3_loadv_aligned(o0 + c), vw0);
                acc = d3_gqa_qf_add(acc, Q6_Vqf32_vmpy_VsfVsf(d3_loadv_aligned(o1 + c), vw1));
                acc = d3_gqa_qf_add(acc, Q6_Vqf32_vmpy_VsfVsf(d3_loadv_aligned(o2 + c), vw2));
                const HVX_Vector sf = Q6_Vsf_equals_Vqf32(acc);
                __builtin_memcpy(dst + c, &sf, 128);
            }
        }
    }
}

__attribute__((visibility("hidden"))) D3_SECTION
void d3_gqa_lane_decode(float *out,const float *q,const uint16_t *k,const uint16_t *v,
                        float *scratch,unsigned hq,unsigned hk,unsigned d,unsigned visible,
                        unsigned lane,unsigned lanes) {
    if (d3_gqa_split_eligible(hq, hk, d, visible, lanes)) {
        const unsigned kv = lane / D3_SPLITS;
        const unsigned split = lane % D3_SPLITS;
        const unsigned p0 = (visible * split) / D3_SPLITS;
        const unsigned p1 = (visible * (split + 1u)) / D3_SPLITS;
        const unsigned len = p1 - p0;
        const unsigned sp = (len + 31u) & ~31u;
        const unsigned stride = hk * d;
        const uint16_t *kp = k + kv * d;
        const uint16_t *vp = v + kv * d;
        const float *qb = q + (size_t)(kv * 8u) * d;
        d3_l2fetch(kp + (size_t)p0 * stride, 256u, stride * 2u, len);
        d3_gqa_p1_4_hf(qb, kp, stride, p0, len, lane, 0u);
        d3_gqa_p1_4_hf(qb + 4u * 128u, kp, stride, p0, len, lane, 4u);
        d3_l2fetch(vp + (size_t)p0 * stride, 256u, stride * 2u, len);
        for (unsigned h = 0; h < 8u; ++h) {
            d3_split_sum[lane][h] = d3_gqa_softmax_split_q(
                d3_split_sc[lane][h], len, sp, &d3_split_max[lane][h]);
        }
        d3_gqa_p2_3(d3_split_out[lane][0], vp, stride, p0, len, lane, 0u);
        d3_gqa_p2_3(d3_split_out[lane][3], vp, stride, p0, len, lane, 3u);
        d3_gqa_p2_2(d3_split_out[lane][6], vp, stride, p0, len, lane, 6u);
        return;
    }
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
