#include "ops.h"
#include <math.h>
#include <string.h>

float apx_f16_value(uint16_t h) {
    unsigned e=(h>>10)&31, f=h&1023;
    uint32_t bits=(uint32_t)(h&0x8000)<<16;
    if (e==31) bits|=0x7f800000u|(f<<13);
    else if (e) bits|=((e+112)<<23)|(f<<13);
    else if (f) {
        unsigned shift=(unsigned)__builtin_clz(f)-21;
        bits|=((113-shift)<<23)|(((f<<shift)&1023)<<13);
    }
    float x; memcpy(&x,&bits,4); return x;
}
uint16_t apx_f16_bits(float x) {
    uint32_t b; memcpy(&b,&x,4);
    unsigned s=(b>>16)&0x8000, e=(b>>23)&255, f=b&0x7fffff;
    if (e==255) return (uint16_t)(s|0x7c00|(f?0x200:0));
    if (e>=143) return (uint16_t)(s|0x7c00);
    if (e<102) return (uint16_t)s;
    if (e<113) {
        unsigned shift=126-e, m=f|0x800000;
        return (uint16_t)(s|((m+((1u<<(shift-1))-1)+((m>>shift)&1))>>shift));
    }
    return (uint16_t)(s|(((b&0x7fffffff)-0x38000000+0xfff+((f>>13)&1))>>13));
}
static float hread(const uint8_t *p) {
    return apx_f16_value((uint16_t)(p[0]|p[1]<<8));
}
// Branchless, bitwise-exact fp16 -> fp32 conversion for Q6_K block scales.
// Normal, subnormal/zero, and Inf/NaN encodings are selected with integer
// masks so the hot loops have no data-dependent branches or helper calls.
static inline float q6_hread(const uint8_t *p) {
    const uint32_t h=(uint32_t)p[0]|((uint32_t)p[1]<<8);
    const uint32_t e=(h>>10)&31u;
    const uint32_t f=h&1023u;
    const uint32_t sign=(h&0x8000u)<<16;
    const uint32_t nb=sign+((h&0x7fffu)<<13)+0x38000000u;
    const uint32_t clz=(uint32_t)__builtin_clz(f|1u);
    const uint32_t shift=clz-21u;
    const uint32_t mant=((f<<shift)&1023u)<<13;
    const uint32_t exp=(134u-clz)<<23;
    const uint32_t nz=((f-1u)>>31)-1u;
    const uint32_t sb=sign|((mant|exp)&nz);
    const uint32_t ib=sign|0x7f800000u|(f<<13);
    const uint32_t m0=(uint32_t)0-((e-1u)>>31);
    const uint32_t m31=(uint32_t)0-((e+1u)>>5);
    const uint32_t bits=(nb&~m0&~m31)|(sb&m0)|(ib&m31);
    float x; memcpy(&x,&bits,4); return x;
}
size_t apx_row_bytes(unsigned type,unsigned n) {
    if (type==APX_F32) return (size_t)n*4;
    if (n%256) return 0;
    if (type==APX_Q4_K) return (size_t)(n/256)*144;
    if (type==APX_Q6_K) return (size_t)(n/256)*210;
    return 0;
}
size_t apx_row_bytes_hdr(unsigned type,unsigned n) {
    if (type!=APX_Q4_K||n%256) return 0;
    const size_t nb=n/256;
    return (nb*152u+127u)&~(size_t)127u;
}
struct apx_q4_hdr { float d,m; uint8_t s[8],n[8]; };
_Static_assert(sizeof(struct apx_q4_hdr)==24,"q4 header layout");
void apx_q8_pack(const float *x,unsigned cols,struct apx_q8_block *pack) {
    const unsigned nb=cols/256;
    for (unsigned b=0;b<nb;b++) {
        struct apx_q8_block *blk=&pack[b];
        for (unsigned g=0;g<8;g++) {
            const float *src=x+(size_t)b*256+g*32;
            float maxabs=0.0f;
            for (unsigned i=0;i<32;i++) {
                const float a=fabsf(src[i]);
                if (a>maxabs) maxabs=a;
            }
            const float ax=maxabs/127.0f;
            const float inv=maxabs>0.0f?127.0f/maxabs:0.0f;
            int sumq=0;
            int8_t q[32];
            for (unsigned i=0;i<32;i++) {
                const float v=src[i]*inv;
                int qi=(int)(v>=0.0f?v+0.5f:v-0.5f);
                if (qi>127) qi=127;
                if (qi<-127) qi=-127;
                q[i]=(int8_t)qi;
                sumq+=qi;
            }
            const unsigned vec=g&1u, slot=g>>1u;
            memcpy(&blk->q[vec][slot*32],q,32);
            blk->bs[g]=ax*(float)sumq;
            for (unsigned l=0;l<8;l++) blk->ax[vec][slot*8+l]=ax;
        }
    }
}

// Treat the GGUF block packing as a wire format; weights are never converted
// through a third-party tensor or kernel implementation.
static inline unsigned q4_scale(const uint8_t *s,unsigned i) {
    return i<4 ? s[i]&63u : (s[i+4]&15u)|((s[i-4]>>6)<<4);
}
static inline unsigned q4_min(const uint8_t *s,unsigned i) {
    return i<4 ? s[i+4]&63u : ((unsigned)s[i+4]>>4)|((unsigned)(s[i]>>6)<<4);
}
static inline unsigned q4_value(const uint8_t *b,unsigned g,unsigned i) {
    return (b[16+32*(g/2)+i]>>(4*(g%2)))&15u;
}
static inline int q6_value(const uint8_t *b,unsigned g,unsigned i) {
    const unsigned low=b[64*(g/4)+32*(g%2)+i];
    const unsigned high=b[128+32*(g/4)+i];
    return (int)(((low>>(4*((g%4)/2)))&15u)|(((high>>(2*(g%4)))&3u)<<4))-32;
}
#if defined(APX_HVX)
static void apx_row_f32_hvx(float *out, const uint8_t *p, unsigned n, unsigned type);
#endif
void apx_row_f32(float *out,const uint8_t *p,unsigned n,unsigned type) {
    if (type==APX_F32) { memcpy(out,p,(size_t)n*4); return; }
#if defined(APX_HVX)
    if (type==APX_Q4_K || type==APX_Q6_K) { apx_row_f32_hvx(out, p, n, type); return; }
#endif
    for (unsigned k=0;k<n;k+=256) {
        if (type==APX_Q4_K) {
            const float d=hread(p), m=hread(p+2);
            for (unsigned g=0;g<8;g++) {
                float a=d*q4_scale(p+4,g), z=m*q4_min(p+4,g);
                for (unsigned i=0;i<32;i++) out[k+32*g+i]=a*q4_value(p,g,i)-z;
            }
            p+=144;
        } else {
            const float d=hread(p+208);
            for (unsigned g=0;g<8;g++) {
                float a=d*(int8_t)p[192+2*g], b=d*(int8_t)p[193+2*g];
                for (unsigned i=0;i<16;i++) out[k+32*g+i]=a*q6_value(p,g,i);
                for (unsigned i=16;i<32;i++) out[k+32*g+i]=b*q6_value(p,g,i);
            }
            p+=210;
        }
    }
}

// Fast sigmoid(g)*up: exp(-g) uses a magic-number range reduction with a
// Cody-Waite ln(2) split and degree-6 polynomial, then 1/(1+exp) uses a bit
// estimate refined by three Newton steps. The exp argument is clamped to
// [-80,80] to keep the scale and reciprocal normal; the numerator keeps the
// original g. Host unit tests hold this to <=2e-6 relative + 1e-6 absolute
// error against the scalar FP32 expf reference.
static inline float apx_swiglu_fast_scalar(float g,float up) {
    float x=-g;
    if (x>80.0f) x=80.0f;
    if (x<-80.0f) x=-80.0f;
    const float log2e=1.4426950408889634f, magic=12582912.0f;
    const float y=x*log2e, z=y+magic, nf=z-magic;
    const float r=(x-nf*0.693145751953125f)-nf*1.428606765330187e-6f;
    float p=1.0f/720.0f;
    p=p*r+1.0f/120.0f;
    p=p*r+1.0f/24.0f;
    p=p*r+1.0f/6.0f;
    p=p*r+0.5f;
    p=p*r+1.0f;
    p=p*r+1.0f;
    uint32_t zb; __builtin_memcpy(&zb,&z,4);
    const uint32_t sb=(zb-0x4b400000u+127u)<<23;
    float scale; __builtin_memcpy(&scale,&sb,4);
    const float d=1.0f+p*scale;
    uint32_t db; __builtin_memcpy(&db,&d,4);
    const uint32_t rb=0x7EF311C3u-db;
    float rec; __builtin_memcpy(&rec,&rb,4);
    rec=rec*(2.0f-d*rec);
    rec=rec*(2.0f-d*rec);
    rec=rec*(2.0f-d*rec);
    return (g*rec)*up;
}

size_t apx_tile_bytes(unsigned type,unsigned cols) {
    if(!cols||cols%256u) return 0;
    const size_t G=cols/32u;
    if(type==APX_Q4_K) return G*APX_TILE_Q4_GROUP_BYTES;
    if(type==APX_Q6_K) return G*APX_TILE_Q6_GROUP_BYTES;
    return 0;
}
size_t apx_tile_span_bytes(unsigned type,unsigned cols,unsigned rows) {
    if(!rows||rows%APX_TILE_ROWS) return 0;
    const size_t tb=apx_tile_bytes(type,cols);
    if(!tb) return 0;
    return (size_t)(rows/APX_TILE_ROWS)*tb;
}
size_t apx_tile_act_bytes(unsigned cols) {
    if(!cols||cols%256u||cols>6144u) return 0;
    return (size_t)(cols/32u)*APX_TILE_VTCM_GROUP_VECS*128u;
}
size_t apx_compact_tile_bytes(unsigned type,unsigned cols) {
    if(!cols) return 0;
    if(type==APX_Q4_K){
        if(cols%256u) return 0;
        return (size_t)(cols/256u)*APX_COMPACT_Q4_SB_BYTES;
    }
    if(type==APX_Q6_K){
        if(cols%512u) return 0;
        return (size_t)(cols/512u)*APX_COMPACT_Q6_PAIR_BYTES;
    }
    return 0;
}
size_t apx_compact_span_bytes(unsigned type,unsigned cols,unsigned rows) {
    if(!rows||rows%APX_TILE_ROWS) return 0;
    const size_t tb=apx_compact_tile_bytes(type,cols);
    if(!tb) return 0;
    return (size_t)(rows/APX_TILE_ROWS)*tb;
}
int apx_w8a8_has_meta(unsigned cols,unsigned rows) {
    return (cols==2048u||cols==6144u)&&rows>0u&&(rows%64u)==0u&&rows<=6144u;
}
size_t apx_w8a8_meta_bytes(unsigned type,unsigned cols,unsigned rows) {
    if((type!=APX_Q4_K&&type!=APX_Q6_K)||!apx_w8a8_has_meta(cols,rows)) return 0;
    return (size_t)(rows/64u)*(size_t)(cols/2048u)*APX_W8A8_META_PAIR_BYTES;
}
size_t apx_compact_total_bytes(unsigned type,unsigned cols,unsigned rows) {
    const size_t span=apx_compact_span_bytes(type,cols,rows);
    if(!span) return 0;
    return span+apx_w8a8_meta_bytes(type,cols,rows);
}

#if !defined(APX_HVX)
static inline void htile_wr16(uint8_t *p,uint16_t v) {
    p[0]=(uint8_t)v;p[1]=(uint8_t)(v>>8);
}
static inline uint32_t htile_rd32(const uint8_t *p) {
    uint32_t v;memcpy(&v,p,4);return v;
}
static inline void htile_wr32(uint8_t *p,uint32_t v) { memcpy(p,&v,4); }

// Convert 32 consecutive raw GGUF rows into one compact 32-row tile.
void apx_tile_convert_rows(const uint8_t *src,uint8_t *dst,unsigned type,unsigned cols) {
    if(!src||!dst||!cols||cols%256u||cols>6144u) return;
    const unsigned nb=cols/256u,G=cols/32u;
    if(type==APX_Q4_K) {
        const size_t raw_rb=(size_t)nb*144u;
        for(unsigned g=0;g<G;g++){
            const unsigned b=g/8u,gb=g%8u;
            uint8_t *grp=dst+(size_t)g*APX_TILE_Q4_GROUP_BYTES;
            for(unsigned r=0;r<32;r++){
                const uint8_t *blk=src+(size_t)r*raw_rb+(size_t)b*144u;
                const float d=hread(blk),m=hread(blk+2);
                const unsigned s=q4_scale(blk+4,gb),n=q4_min(blk+4,gb);
                htile_wr16(grp+4u*r,apx_f16_bits(d*(float)s));
                htile_wr16(grp+4u*r+2u,apx_f16_bits(m*(float)n));
                for(unsigned j=0;j<4;j++){
                    uint8_t bytes[4];
                    for(unsigned tt=0;tt<4;tt++){
                        const int q0=(int)q4_value(blk,gb,8u*j+2u*tt);
                        const int q1=(int)q4_value(blk,gb,8u*j+2u*tt+1u);
                        bytes[tt]=(uint8_t)(q0|(q1<<4));
                    }
                    htile_wr32(grp+128u+j*128u+4u*r,
                               (uint32_t)bytes[0]|(uint32_t)bytes[1]<<8|
                               (uint32_t)bytes[2]<<16|(uint32_t)bytes[3]<<24);
                }
            }
        }
    } else if(type==APX_Q6_K) {
        const size_t raw_rb=(size_t)nb*210u;
        for(unsigned g=0;g<G;g++){
            const unsigned b=g/8u,gb=g%8u;
            uint8_t *grp=dst+(size_t)g*APX_TILE_Q6_GROUP_BYTES;
            for(unsigned r=0;r<32;r++){
                const uint8_t *blk=src+(size_t)r*raw_rb+(size_t)b*210u;
                const float d=hread(blk+208);
                const int8_t *sc=(const int8_t *)(const void *)(blk+192);
                for(unsigned h=0;h<2;h++)
                    htile_wr16(grp+4u*r+2u*h,apx_f16_bits(d*(float)sc[2u*gb+h]));
                for(unsigned h=0;h<2;h++){
                    uint8_t *sbase=grp+128u+h*384u;
                    uint8_t hb[4]={0,0,0,0};
                    for(unsigned cj=0;cj<2;cj++){
                        const unsigned j=2u*h+cj;
                        uint8_t lowbytes[4];
                        uint8_t be=0,bo=0;
                        for(unsigned tt=0;tt<4;tt++){
                            const unsigned u0=(unsigned)(q6_value(blk,gb,8u*j+2u*tt)+32);
                            const unsigned u1=(unsigned)(q6_value(blk,gb,8u*j+2u*tt+1u)+32);
                            lowbytes[tt]=(uint8_t)((u0&15u)|((u1&15u)<<4));
                            be|=(uint8_t)((u0>>4)<<(2u*tt));
                            bo|=(uint8_t)((u1>>4)<<(2u*tt));
                        }
                        htile_wr32(sbase+cj*128u+4u*r,
                                   (uint32_t)lowbytes[0]|(uint32_t)lowbytes[1]<<8|
                                   (uint32_t)lowbytes[2]<<16|(uint32_t)lowbytes[3]<<24);
                        hb[2u*cj]=be;hb[2u*cj+1u]=bo;
                    }
                    memcpy(sbase+256u+4u*r,hb,4);
                }
            }
        }
    }
}

static inline uint32_t compact_q6_transpose_high_u32(uint32_t x) {
    uint32_t t=(x^(x>>6))&0x00cc00ccu;
    x=x^t^(t<<6);
    t=(x^(x>>12))&0x0000f0f0u;
    return x^t^(t<<12);
}

void apx_compact_convert_rows(const uint8_t *src,uint8_t *dst,unsigned type,unsigned cols) {
    static const unsigned tt_k[4]={0u,2u,1u,3u};
    if(!src||!dst||!cols||cols>6144u) return;
    if(type==APX_Q4_K){
        if(cols%256u) return;
        const unsigned nb=cols/256u;
        const size_t raw_rb=(size_t)nb*144u;
        for(unsigned b=0;b<nb;b++){
            uint8_t *sb=dst+(size_t)b*APX_COMPACT_Q4_SB_BYTES;
            for(unsigned r=0;r<32;r++){
                const uint8_t *blk=src+(size_t)r*raw_rb+(size_t)b*144u;
                memcpy(sb+4u*r,blk,4);
                memcpy(sb+128u+4u*r,blk+4,4);
                memcpy(sb+256u+4u*r,blk+8,4);
                memcpy(sb+384u+4u*r,blk+12,4);
                for(unsigned gb=0;gb<8;gb++){
                    uint8_t *gd=sb+512u+(size_t)gb*512u;
                    for(unsigned j=0;j<4;j++){
                        uint8_t bytes[4];
                        for(unsigned tt=0;tt<4;tt++){
                            const int q0=(int)q4_value(blk,gb,8u*j+2u*tt_k[tt]);
                            const int q1=(int)q4_value(blk,gb,8u*j+2u*tt_k[tt]+1u);
                            bytes[tt]=(uint8_t)(q0|(q1<<4));
                        }
                        htile_wr32(gd+(size_t)j*128u+4u*r,
                                   (uint32_t)bytes[0]|(uint32_t)bytes[1]<<8|
                                   (uint32_t)bytes[2]<<16|(uint32_t)bytes[3]<<24);
                    }
                }
            }
        }
    } else if(type==APX_Q6_K){
        if(cols%512u) return;
        const unsigned np=cols/512u;
        const size_t raw_rb=(size_t)(cols/256u)*210u;
        for(unsigned pr=0;pr<np;pr++){
            uint8_t *pd=dst+(size_t)pr*APX_COMPACT_Q6_PAIR_BYTES;
            for(unsigned r=0;r<32;r++){
                const uint8_t *blk0=src+(size_t)r*raw_rb+(size_t)(2u*pr)*210u;
                const uint8_t *blk1=blk0+210u;
                memcpy(pd+4u*r,blk0+208,2);
                memcpy(pd+4u*r+2u,blk1+208,2);
            }
            for(unsigned s=0;s<2;s++){
                const unsigned b=2u*pr+s;
                uint8_t *sd=pd+128u+(size_t)s*APX_COMPACT_Q6_SB_BYTES;
                for(unsigned r=0;r<32;r++){
                    const uint8_t *blk=src+(size_t)r*raw_rb+(size_t)b*210u;
                    for(unsigned k=0;k<4;k++)
                        memcpy(sd+(size_t)k*128u+4u*r,blk+192u+4u*k,4);
                    for(unsigned gb=0;gb<8;gb++){
                        for(unsigned h=0;h<2;h++){
                            uint8_t *sbase=sd+512u+(size_t)(2u*gb+h)*384u;
                            uint8_t hb[4]={0,0,0,0};
                            for(unsigned cj=0;cj<2;cj++){
                                const unsigned j=2u*h+cj;
                                uint8_t lowbytes[4];
                                uint8_t be=0,bo=0;
                                for(unsigned tt=0;tt<4;tt++){
                                    const unsigned u0=(unsigned)(q6_value(blk,gb,8u*j+2u*tt_k[tt])+32);
                                    const unsigned u1=(unsigned)(q6_value(blk,gb,8u*j+2u*tt_k[tt]+1u)+32);
                                    lowbytes[tt]=(uint8_t)((u0&15u)|((u1&15u)<<4));
                                    be|=(uint8_t)((u0>>4)<<(2u*tt));
                                    bo|=(uint8_t)((u1>>4)<<(2u*tt));
                                }
                                htile_wr32(sbase+(size_t)cj*128u+4u*r,
                                           (uint32_t)lowbytes[0]|(uint32_t)lowbytes[1]<<8|
                                           (uint32_t)lowbytes[2]<<16|(uint32_t)lowbytes[3]<<24);
                                hb[2u*cj]=be;hb[2u*cj+1u]=bo;
                            }
                            uint32_t hword;
                            memcpy(&hword,hb,4);
                            hword=compact_q6_transpose_high_u32(hword);
                            htile_wr32(sbase+256u+4u*r,hword);
                        }
                    }
                }
            }
        }
    }
}

void apx_linear_compact_host(float *out,const float *x,const uint8_t *w,unsigned cols,
                             unsigned type,unsigned first_row,unsigned end_row) {
    static const unsigned tt_k[4]={0u,2u,1u,3u};
    const size_t tb=apx_compact_tile_bytes(type,cols);
    if(!tb) return;
    for(unsigned r=first_row;r<end_row;r++){
        const unsigned ti=r/32u,ri=r&31u;
        const uint8_t *tile=w+(size_t)ti*tb;
        double acc=0.0;
        if(type==APX_Q4_K){
            const unsigned nb=cols/256u;
            for(unsigned b=0;b<nb;b++){
                const uint8_t *sb=tile+(size_t)b*APX_COMPACT_Q4_SB_BYTES;
                const float d=apx_f16_value((uint16_t)sb[4u*ri]|(uint16_t)sb[4u*ri+1u]<<8);
                const float dm=apx_f16_value((uint16_t)sb[4u*ri+2u]|(uint16_t)sb[4u*ri+3u]<<8);
                uint8_t scb[12];
                memcpy(scb,sb+128u+4u*ri,4);
                memcpy(scb+4,sb+256u+4u*ri,4);
                memcpy(scb+8,sb+384u+4u*ri,4);
                for(unsigned gb=0;gb<8;gb++){
                    const float sf=d*(float)q4_scale(scb,gb);
                    const float mn=dm*(float)q4_min(scb,gb);
                    const uint8_t *gd=sb+512u+(size_t)gb*512u;
                    const unsigned k0=b*256u+gb*32u;
                    for(unsigned j=0;j<4;j++){
                        const uint32_t word=htile_rd32(gd+(size_t)j*128u+4u*ri);
                        for(unsigned tt=0;tt<4;tt++){
                            const unsigned byte=(word>>(8u*tt))&255u;
                            const int q0=(int)(byte&15u),q1=(int)(byte>>4u);
                            acc+=(double)(sf*(float)q0-mn)*(double)x[k0+8u*j+2u*tt_k[tt]];
                            acc+=(double)(sf*(float)q1-mn)*(double)x[k0+8u*j+2u*tt_k[tt]+1u];
                        }
                    }
                }
            }
        } else if(type==APX_Q6_K){
            const unsigned np=cols/512u;
            for(unsigned pr=0;pr<np;pr++){
                const uint8_t *pd=tile+(size_t)pr*APX_COMPACT_Q6_PAIR_BYTES;
                const float d0=apx_f16_value((uint16_t)pd[4u*ri]|(uint16_t)pd[4u*ri+1u]<<8);
                const float d1=apx_f16_value((uint16_t)pd[4u*ri+2u]|(uint16_t)pd[4u*ri+3u]<<8);
                for(unsigned s=0;s<2;s++){
                    const float d=s?d1:d0;
                    const uint8_t *sd=pd+128u+(size_t)s*APX_COMPACT_Q6_SB_BYTES;
                    int8_t sc[16];
                    for(unsigned k=0;k<4;k++)
                        memcpy(sc+4u*k,sd+(size_t)k*128u+4u*ri,4);
                    for(unsigned gb=0;gb<8;gb++){
                        const unsigned k0=(2u*pr+s)*256u+gb*32u;
                        for(unsigned h=0;h<2;h++){
                            const float sf=d*(float)sc[2u*gb+h];
                            const uint8_t *sbase=sd+512u+(size_t)(2u*gb+h)*384u;
                            const uint32_t l0=htile_rd32(sbase+4u*ri);
                            const uint32_t l1=htile_rd32(sbase+128u+4u*ri);
                            const uint32_t hv=compact_q6_transpose_high_u32(htile_rd32(sbase+256u+4u*ri));
                            for(unsigned cj=0;cj<2;cj++){
                                const uint32_t lw=cj?l1:l0;
                                const unsigned be=(hv>>(16u*cj))&255u;
                                const unsigned bo=(hv>>(16u*cj+8u))&255u;
                                for(unsigned tt=0;tt<4;tt++){
                                    const unsigned byte=(lw>>(8u*tt))&255u;
                                    const int q0=(int)((byte&15u)|(((be>>(2u*tt))&3u)<<4))-32;
                                    const int q1=(int)((byte>>4u)|(((bo>>(2u*tt))&3u)<<4))-32;
                                    acc+=(double)(sf*(float)q0)*(double)x[k0+16u*h+8u*cj+2u*tt_k[tt]];
                                    acc+=(double)(sf*(float)q1)*(double)x[k0+16u*h+8u*cj+2u*tt_k[tt]+1u];
                                }
                            }
                        }
                    }
                }
            }
        }
        out[r-first_row]=(float)acc;
    }
}

struct apx_tile_act_host {
    float ax[192],bs[192],c32[192][2];
    uint32_t ae[768],ao[768];
};
static void htile_pack(const float *x,unsigned cols,struct apx_tile_act_host *act) {
    const unsigned G=cols/32u;
    for(unsigned g=0;g<G;g++){
        const float *src=x+(size_t)g*32u;
        float maxabs=0.0f;
        for(unsigned i=0;i<32;i++){
            const float a=fabsf(src[i]);
            if(a>maxabs) maxabs=a;
        }
        const float ax=maxabs/127.0f;
        const float inv=maxabs>0.0f?127.0f/maxabs:0.0f;
        int sumq=0,sum0=0,sum1=0;
        int8_t q[32];
        for(unsigned i=0;i<32;i++){
            const float v=src[i]*inv;
            int qi=(int)(v>=0.0f?v+0.5f:v-0.5f);
            if(qi>127) qi=127;
            if(qi<-127) qi=-127;
            q[i]=(int8_t)qi;
            sumq+=qi;
            if(i<16) sum0+=qi; else sum1+=qi;
        }
        act->ax[g]=ax;
        act->bs[g]=ax*(float)sumq;
        act->c32[g][0]=32.0f*(float)sum0;
        act->c32[g][1]=32.0f*(float)sum1;
        for(unsigned j=0;j<4;j++){
            const int8_t *qb=q+8u*j;
            act->ae[4u*g+j]=(uint32_t)(uint8_t)qb[0]|
                            (uint32_t)(uint8_t)qb[2]<<8|
                            (uint32_t)(uint8_t)qb[4]<<16|
                            (uint32_t)(uint8_t)qb[6]<<24;
            act->ao[4u*g+j]=(uint32_t)(uint8_t)qb[1]|
                            (uint32_t)(uint8_t)qb[3]<<8|
                            (uint32_t)(uint8_t)qb[5]<<16|
                            (uint32_t)(uint8_t)qb[7]<<24;
        }
    }
}
void apx_linear_tile_host(float *out,const float *x,const uint8_t *w,unsigned cols,
                          unsigned type,unsigned first,unsigned end) {
    if(!out||!x||!w||!cols||cols%256u||cols>6144u) return;
    const size_t tile_bytes=apx_tile_bytes(type,cols);
    if(!tile_bytes) return;
    const unsigned G=cols/32u;
    struct apx_tile_act_host act;
    htile_pack(x,cols,&act);
    for(unsigned row=first;row<end;row++){
        const uint8_t *tile=w+(size_t)(row/32u)*tile_bytes;
        const unsigned r=row%32u;
        float acc=0.0f;
        if(type==APX_Q4_K){
            for(unsigned g=0;g<G;g++){
                const uint8_t *grp=tile+(size_t)g*APX_TILE_Q4_GROUP_BYTES;
                const float sf=hread(grp+4u*r),mn=hread(grp+4u*r+2u);
                int dot=0;
                for(unsigned j=0;j<4;j++){
                    const uint32_t word=htile_rd32(grp+128u+j*128u+4u*r);
                    const uint32_t ae=act.ae[4u*g+j],ao=act.ao[4u*g+j];
                    for(unsigned tt=0;tt<4;tt++){
                        const int q0=(int)((word>>(8u*tt))&15u);
                        const int q1=(int)((word>>(8u*tt+4u))&15u);
                        const int x0=(int)(int8_t)((ae>>(8u*tt))&0xffu);
                        const int x1=(int)(int8_t)((ao>>(8u*tt))&0xffu);
                        dot+=q0*x0+q1*x1;
                    }
                }
                acc+=sf*(act.ax[g]*(float)dot)-mn*act.bs[g];
            }
        } else {
            for(unsigned g=0;g<G;g++){
                const uint8_t *grp=tile+(size_t)g*APX_TILE_Q6_GROUP_BYTES;
                for(unsigned h=0;h<2;h++){
                    const float sf=hread(grp+4u*r+2u*h);
                    const uint8_t *sbase=grp+128u+h*384u;
                    int dot=0;
                    for(unsigned cj=0;cj<2;cj++){
                        const unsigned c=4u*g+2u*h+cj;
                        const uint32_t ae=act.ae[c],ao=act.ao[c];
                        const uint32_t lowword=htile_rd32(sbase+cj*128u+4u*r);
                        const uint8_t *hp=sbase+256u+4u*r;
                        const uint8_t be=hp[2u*cj],bo=hp[2u*cj+1u];
                        for(unsigned tt=0;tt<4;tt++){
                            const unsigned l0=(lowword>>(8u*tt))&15u;
                            const unsigned l1=(lowword>>(8u*tt+4u))&15u;
                            const unsigned q0=l0|(unsigned)((be>>(2u*tt))&3u)<<4;
                            const unsigned q1=l1|(unsigned)((bo>>(2u*tt))&3u)<<4;
                            const int x0=(int)(int8_t)((ae>>(8u*tt))&0xffu);
                            const int x1=(int)(int8_t)((ao>>(8u*tt))&0xffu);
                            dot+=(int)q0*x0+(int)q1*x1;
                        }
                    }
                    const float fd=(float)dot-act.c32[g][h];
                    acc+=sf*(act.ax[g]*fd);
                }
            }
        }
        out[row]=acc;
    }
}
#endif

#if defined(APX_HVX)
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <qurt_memory.h>
typedef uint32_t u32v __attribute__((vector_size(128)));
typedef float f32v __attribute__((vector_size(128)));

static inline u32v vu(HVX_Vector v) { u32v r; __builtin_memcpy(&r,&v,128); return r; }
static inline f32v uf(u32v v) { f32v r; __builtin_memcpy(&r,&v,128); return r; }
static inline HVX_Vector loadu128(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v,p,128);
    return v;
}
static inline f32v loadf(const float *p) { f32v v; __builtin_memcpy(&v,__builtin_assume_aligned(p,128),128); return v; }
static inline void storeu128(void *p, HVX_Vector v) { __builtin_memcpy(p, &v, 128); }
static void apx_row_f32_hvx(float *out, const uint8_t *p, unsigned n, unsigned type) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0f);
    if (type == APX_Q4_K) {
        for (unsigned k = 0; k < n; k += 256u) {
            const float d = hread(p), m = hread(p + 2);
            const HVX_Vector raw = loadu128(p + 16);
            const HVX_VectorPair lo_h = Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(raw, m0f));
            const HVX_VectorPair hi_h = Q6_Wuh_vunpack_Vub(Q6_Vub_vlsr_VubR(raw, 4));
            const HVX_VectorPair lo_w0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(lo_h));
            const HVX_VectorPair lo_w1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(lo_h));
            const HVX_VectorPair hi_w0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(hi_h));
            const HVX_VectorPair hi_w1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(hi_h));
            const HVX_Vector qv[8] = {
                Q6_V_lo_W(lo_w0), Q6_V_lo_W(hi_w0), Q6_V_hi_W(lo_w0), Q6_V_hi_W(hi_w0),
                Q6_V_lo_W(lo_w1), Q6_V_lo_W(hi_w1), Q6_V_hi_W(lo_w1), Q6_V_hi_W(hi_w1),
            };
            float *dst = out + k;
            for (unsigned g = 0; g < 8u; ++g) {
                const float a = d * q4_scale(p + 4, g);
                const float z = m * q4_min(p + 4, g);
                int ab, zb;
                __builtin_memcpy(&ab, &a, 4);
                __builtin_memcpy(&zb, &z, 4);
                const HVX_Vector va = Q6_V_vsplat_R(ab);
                const HVX_Vector vz = Q6_V_vsplat_R(zb);
                storeu128(dst + g * 32u,
                          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(
                              Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qv[g]), va), vz)));
            }
            p += 144;
        }
    } else {
        const HVX_Vector m03 = Q6_Vb_vsplat_R(0x03);
        const HVX_Vector v32 = Q6_V_vsplat_R(32);
        for (unsigned k = 0; k < n; k += 256u) {
            const float d = hread(p + 208);
            const HVX_Vector ql = loadu128(p);
            const HVX_VectorPair ql_lo_h = Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(ql, m0f));
            const HVX_VectorPair ql_hi_h = Q6_Wuh_vunpack_Vub(Q6_Vub_vlsr_VubR(ql, 4));
            const HVX_Vector qh_raw = (k + 256u < n) ? loadu128(p + 128) : ({
                _Alignas(128) uint8_t tmp[128];
                memcpy(tmp, p + 128, 64);
                memset(tmp + 64, 0, 64);
                loadu128(tmp);
            });
            const HVX_VectorPair qh0_h = Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(qh_raw, m03));
            const HVX_VectorPair qh1_h = Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh_raw, 2), m03));
            const HVX_VectorPair qh2_h = Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh_raw, 4), m03));
            const HVX_VectorPair qh3_h = Q6_Wuh_vunpack_Vub(Q6_Vub_vlsr_VubR(qh_raw, 6));
            const HVX_VectorPair qlo_w0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(ql_lo_h));
            const HVX_VectorPair qlo_w1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(ql_lo_h));
            const HVX_VectorPair qhi_w0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(ql_hi_h));
            const HVX_VectorPair qhi_w1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(ql_hi_h));
            const HVX_VectorPair h0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(qh0_h));
            const HVX_VectorPair h1 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(qh1_h));
            const HVX_VectorPair h2 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(qh2_h));
            const HVX_VectorPair h3 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(qh3_h));
            const HVX_Vector lv[8] = {
                Q6_V_lo_W(qlo_w0), Q6_V_hi_W(qlo_w0), Q6_V_lo_W(qhi_w0), Q6_V_hi_W(qhi_w0),
                Q6_V_lo_W(qlo_w1), Q6_V_hi_W(qlo_w1), Q6_V_lo_W(qhi_w1), Q6_V_hi_W(qhi_w1),
            };
            const HVX_Vector hv[8] = {
                Q6_V_lo_W(h0), Q6_V_lo_W(h1), Q6_V_lo_W(h2), Q6_V_lo_W(h3),
                Q6_V_hi_W(h0), Q6_V_hi_W(h1), Q6_V_hi_W(h2), Q6_V_hi_W(h3),
            };
            float *dst = out + k;
            for (unsigned g = 0; g < 8u; ++g) {
                const HVX_Vector q = Q6_Vw_vsub_VwVw(
                    Q6_V_vor_VV(lv[g], Q6_Vw_vasl_VwR(hv[g], 4)), v32);
                const float a = d * (float)(int8_t)p[192 + 2u * g];
                const float b = d * (float)(int8_t)p[193 + 2u * g];
                int ab, bb;
                __builtin_memcpy(&ab, &a, 4);
                __builtin_memcpy(&bb, &b, 4);
                const HVX_Vector vsc = Q6_V_valign_VVR(Q6_V_vsplat_R(bb), Q6_V_vsplat_R(ab), 64);
                storeu128(dst + g * 32u,
                          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(q), vsc)));
            }
            p += 210;
        }
    }
}
static inline HVX_Vector hv_sf_to_qf(HVX_Vector sf,HVX_Vector z) {
    return Q6_Vqf32_vadd_VsfVsf(sf,z);
}
static inline HVX_Vector hv_qf_add(HVX_Vector a,HVX_Vector b) {
    return Q6_Vqf32_vadd_Vqf32Vqf32(a,b);
}
static inline HVX_Vector hv_sf_add(HVX_Vector a,HVX_Vector b) {
    return Q6_Vsf_vadd_VsfVsf(a,b);
}
static inline HVX_Vector hv_sf_sub(HVX_Vector a,HVX_Vector b) {
    return Q6_Vsf_vsub_VsfVsf(a,b);
}
static inline HVX_Vector hv_sf_mul(HVX_Vector a,HVX_Vector b) {
    return Q6_Vsf_vmpy_VsfVsf(a,b);
}
static inline HVX_Vector hv_from_u32v(u32v v) {
    HVX_Vector r; __builtin_memcpy(&r,&v,128); return r;
}
static inline HVX_Vector loadv_aligned(const float *p) {
    HVX_Vector v; __builtin_memcpy(&v,__builtin_assume_aligned(p,128),128); return v;
}
static inline void storev_aligned(float *p,HVX_Vector v) {
    __builtin_memcpy(__builtin_assume_aligned(p,128),&v,128);
}
static inline HVX_Vector hv_qf_horiz_sum(HVX_Vector d) {
    d=hv_qf_add(d,Q6_V_vror_VR(d,64));
    d=hv_qf_add(d,Q6_V_vror_VR(d,32));
    d=hv_qf_add(d,Q6_V_vror_VR(d,16));
    d=hv_qf_add(d,Q6_V_vror_VR(d,8));
    d=hv_qf_add(d,Q6_V_vror_VR(d,4));
    return d;
}
/* Leaf FP32 rsqrt via fast magic initial guess + 3 Newton steps (zero PLT/div). */
static inline float leaf_rsqrt_f32(float x) {
    if (!(x > 0.0f)) return 0.0f;
    uint32_t i;
    __builtin_memcpy(&i, &x, 4);
    i = 0x5f375a86u - (i >> 1);
    float y;
    __builtin_memcpy(&y, &i, 4);
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}
/* Leaf FP32 reciprocal via bit-hack + 3 Newton steps (zero sfrecipa/div). */
static inline float leaf_rcp_f32(float x) {
    if (!(x > 0.0f)) return 0.0f;
    uint32_t i;
    __builtin_memcpy(&i, &x, 4);
    i = 0x7ef311c3u - i;
    float y;
    __builtin_memcpy(&y, &i, 4);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}
/* Pure-leaf QF32 SwiGLU vector kernel: keeps polynomial & Newton steps in Vqf32
 * to avoid -mno-hvx-ieee-fp Vsf double-instruction tax and register spills.
 * Never narrows gate*up to FP16. */
static inline HVX_Vector swiglu_qf32_vec(HVX_Vector g_sf, HVX_Vector u_sf) {
    const HVX_Vector vc = Q6_V_vsplat_R((int)0xC2A00000u);     /* -80.0f */
    const HVX_Vector vp = Q6_V_vsplat_R((int)0x42A00000u);     /* +80.0f */
    const HVX_Vector va = Q6_V_vsplat_R((int)0x3fb8aa3bu);     /* log2(e) */
    const HVX_Vector magic = Q6_V_vsplat_R((int)0x4b400000u);  /* 1.5*2^23 */
    const HVX_Vector h0 = Q6_V_vsplat_R((int)0x3f317200u);     /* ln2_hi */
    const HVX_Vector h1 = Q6_V_vsplat_R((int)0x35bfbe8eu);     /* ln2_lo */
    const HVX_Vector p0 = Q6_V_vsplat_R((int)0x3ab60b61u);     /* 1/720 */
    const HVX_Vector p1 = Q6_V_vsplat_R((int)0x3c088889u);     /* 1/120 */
    const HVX_Vector p2 = Q6_V_vsplat_R((int)0x3d2aaaabu);     /* 1/24 */
    const HVX_Vector p3 = Q6_V_vsplat_R((int)0x3e2aaaabu);     /* 1/6 */
    const HVX_Vector p4 = Q6_V_vsplat_R((int)0x3f000000u);     /* 0.5 */
    const HVX_Vector p5 = Q6_V_vsplat_R((int)0x3f800000u);     /* 1.0 */
    const HVX_Vector two = Q6_V_vsplat_R((int)0x40000000u);    /* 2.0 */
    const HVX_Vector zero = Q6_V_vzero();

    const HVX_Vector x_sf = Q6_Vsf_vfmin_VsfVsf(
        Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vfneg_Vsf(g_sf), vc), vp);
    const HVX_Vector z_qf = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x_sf, va), magic);
    const HVX_Vector z_sf = Q6_Vsf_equals_Vqf32(z_qf);
    const HVX_Vector sb = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(z_sf, Q6_V_vsplat_R(127)), 23);
    const HVX_Vector nf_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(z_sf, magic));
    const HVX_Vector x_qf = Q6_Vqf32_vadd_VsfVsf(x_sf, zero);
    const HVX_Vector r_qf = Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vsub_Vqf32Vqf32(x_qf, Q6_Vqf32_vmpy_VsfVsf(nf_sf, h0)),
        Q6_Vqf32_vmpy_VsfVsf(nf_sf, h1));
    const HVX_Vector p0_qf = Q6_Vqf32_vadd_VsfVsf(p0, zero);
    HVX_Vector q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(r_qf, p0_qf), p1);
    q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(q, r_qf), p2);
    q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(q, r_qf), p3);
    q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(q, r_qf), p4);
    q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(q, r_qf), p5);
    q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(q, r_qf), p5);
    const HVX_Vector d_qf = Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_Vqf32Vqf32(q, Q6_Vqf32_vadd_VsfVsf(sb, zero)), p5);
    const HVX_Vector d_sf = Q6_Vsf_equals_Vqf32(d_qf);
    const HVX_Vector rec0 = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R((int)0x7EF311C3u), d_sf);
    const HVX_Vector two_qf = Q6_Vqf32_vadd_VsfVsf(two, zero);
    HVX_Vector rec_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(
        Q6_Vqf32_vsub_Vqf32Vqf32(two_qf, Q6_Vqf32_vmpy_VsfVsf(d_sf, rec0)),
        Q6_Vqf32_vadd_VsfVsf(rec0, zero));
    rec_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(
        Q6_Vqf32_vsub_Vqf32Vqf32(two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(d_qf, rec_qf)), rec_qf);
    rec_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(
        Q6_Vqf32_vsub_Vqf32Vqf32(two_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(d_qf, rec_qf)), rec_qf);
    return Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(g_sf, u_sf), rec_qf));
}
static inline HVX_Vector hv_exp_poly_sf(HVX_Vector r) {
    HVX_Vector p=Q6_V_vsplat_R((int)0x3ab60b61u);
    p=hv_sf_add(hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3c088889u));
    p=hv_sf_add(hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3d2aaaabu));
    p=hv_sf_add(hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3e2aaaabu));
    p=hv_sf_add(hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3f000000u));
    p=hv_sf_add(hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3f800000u));
    p=hv_sf_add(hv_sf_mul(p,r),Q6_V_vsplat_R((int)0x3f800000u));
    return p;
}

// Expand 128 raw bytes into four 32-lane u32 words (bytes 0..31, 32..63, ...).
static inline void widen_bytes(HVX_Vector raw,u32v *b0,u32v *b1,u32v *b2,u32v *b3) {
    const HVX_VectorPair h=Q6_Wuh_vunpack_Vub(raw);
    const HVX_VectorPair w0=Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h));
    const HVX_VectorPair w1=Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h));
    *b0=vu(Q6_V_lo_W(w0)); *b1=vu(Q6_V_hi_W(w0));
    *b2=vu(Q6_V_lo_W(w1)); *b3=vu(Q6_V_hi_W(w1));
}

// 16 lanes a followed by 16 lanes b.
static inline f32v splat_half(float a,float b) {
    uint32_t ia,ib; __builtin_memcpy(&ia,&a,4); __builtin_memcpy(&ib,&b,4);
    const HVX_Vector va=Q6_V_vsplat_R((int)ia), vb=Q6_V_vsplat_R((int)ib);
    return uf(vu(Q6_V_valign_VVR(vb,va,64)));
}

/* Batch-projection integer HVX path (Q4_K/Q6_K; other shapes fall back to
 * the baseline FP32 HVX batch kernel).  This changes arithmetic: activations
 * are quantized to symmetric int8 per 32-wide k group, products are
 * accumulated as int32 over the 32 token lanes with vrmpyacc, then
 * dequantized per group/row with the original Q4_K/Q6_K scales.  The C1
 * variant reads code-first Q4_K rows (codes, then 16-byte headers) used by
 * the default decode gate layout.  Scratch is held per batch call from a
 * 4-slot pool (QuRT mutex on device). */
#if defined(__hexagon__) && !defined(APX_INT_SIM)
#include <qurt_thread.h>
#include <qurt_mutex.h>
#define Q4I_USE_QURT 1
#endif

#define Q4I_MAX_G 192u
#define Q4I_SLOTS 4u

typedef struct {
    _Alignas(128) uint8_t xq[Q4I_MAX_G][8][32][4];
    _Alignas(128) float sx[Q4I_MAX_G][32];
    _Alignas(128) float sumx[Q4I_MAX_G][32];
} q4i_pack_t;

typedef struct {
    q4i_pack_t pk;
    _Alignas(128) uint32_t wlo[32];
    _Alignas(128) uint32_t whi[32];
    _Alignas(128) uint8_t q6w[8][128];
    _Alignas(128) float outlane[32];
} q4i_scratch_t;

static _Alignas(128) q4i_scratch_t q4i_scratch[Q4I_SLOTS];
/* Packed activations shared by all HVX workers for a single Q4_K batch call.
 * The requesting thread fills it before publishing the job and all workers
 * only read it, cutting the packed activation footprint in L2 by 4x. */
static _Alignas(128) q4i_pack_t q4i_shared_pack;

/* The worker pool is joined at the end of every RPC, so thread IDs cannot
 * own slots persistently.  Each worker holds one slot only for the duration
 * of a single batch call; with at most four live HVX contexts a slot is
 * always available. */
#ifdef Q4I_USE_QURT
static qurt_mutex_t q4i_lock = QURT_MUTEX_INIT;
static unsigned char q4i_busy[Q4I_SLOTS];
#endif
static q4i_scratch_t *q4i_acquire(void) {
#ifdef Q4I_USE_QURT
    unsigned idx = Q4I_SLOTS;
    qurt_mutex_lock(&q4i_lock);
    for (unsigned i = 0; i < Q4I_SLOTS; i++)
        if (!q4i_busy[i]) { q4i_busy[i] = 1; idx = i; break; }
    qurt_mutex_unlock(&q4i_lock);
    return idx < Q4I_SLOTS ? &q4i_scratch[idx] : 0;
#else
    return &q4i_scratch[0];
#endif
}
static void q4i_release(q4i_scratch_t *sc) {
#ifdef Q4I_USE_QURT
    const unsigned idx = (unsigned)(sc - q4i_scratch);
    qurt_mutex_lock(&q4i_lock);
    if (idx < Q4I_SLOTS) q4i_busy[idx] = 0;
    qurt_mutex_unlock(&q4i_lock);
#else
    (void)sc;
#endif
}

static inline HVX_Vector q4i_ld(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 128), 128);
    return v;
}
static void q4i_pack(q4i_pack_t *pk, const float *xb, unsigned nt,
                     unsigned n, unsigned x_stride) {
    const unsigned groups = n >> 5;
    const HVX_Vector vmask_abs = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v127 = Q6_V_vsplat_R(127);
    const HVX_Vector vn127 = Q6_V_vsplat_R(-127);
    for (unsigned t = 0; t < nt; t++) {
        const float *xt = xb + (size_t)t * x_stride;
        for (unsigned g = 0; g < groups; g++) {
            const HVX_Vector xv = q4i_ld(xt + 32u * g);
            /* max |x| over 32 lanes (bitwise abs then signed int max) */
            HVX_Vector m = Q6_V_vand_VV(xv, vmask_abs);
            m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
            m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
            m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
            m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
            m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 64));
            const uint32_t maxbits = (uint32_t)vu(m)[0];
            float scale = 0.0f, inv = 0.0f;
            if ((uint32_t)(maxbits - 0x00800000u) < 0x7f000000u) {
                float maxv2;
                __builtin_memcpy(&maxv2, &maxbits, 4);
                scale = maxv2 * (1.0f / 127.0f);
                inv = 127.0f / maxv2;
            }
            uint32_t invbits;
            __builtin_memcpy(&invbits, &inv, 4);
            /* Quantize with round-half-away-from-zero, truncate to int32.
             * For all-zero groups inv = 0 -> 0.5 truncates to 0. */
            const HVX_Vector sraw = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_VsfRsf(xv, (int)invbits));
            const HVX_Vector sgn = Q6_V_vand_VV(sraw, Q6_V_vsplat_R((int)0x80000000u));
            const HVX_Vector half = Q6_V_vor_VV(sgn, Q6_V_vsplat_R(0x3f000000));
            const HVX_Vector rounded = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_VsfVsf(sraw, half));
            HVX_Vector qi = Q6_Vw_equals_Vsf(rounded);
            qi = Q6_Vw_vmax_VwVw(qi, vn127);
            qi = Q6_Vw_vmin_VwVw(qi, v127);
            /* Pack 32 int32 -> first 32 bytes = 8 x 32-bit words. */
            const HVX_Vector h = Q6_Vh_vpack_VwVw_sat(qi, qi);
            const HVX_Vector b = Q6_Vb_vpack_VhVh_sat(h, h);
            const u32v qb = vu(b);
            for (unsigned q = 0; q < 8; q++) {
                const uint32_t w = (uint32_t)qb[q];
                __builtin_memcpy(&pk->xq[g][q][t][0], &w, 4);
            }
            /* True sum of original 32 activations for the min/bias term. */
            HVX_Vector sr = xv;
            sr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sr, Q6_V_vror_VR(sr, 4)));
            sr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sr, Q6_V_vror_VR(sr, 8)));
            sr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sr, Q6_V_vror_VR(sr, 16)));
            sr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sr, Q6_V_vror_VR(sr, 32)));
            sr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sr, Q6_V_vror_VR(sr, 64)));
            const uint32_t sumbits = (uint32_t)vu(sr)[0];
            float sumv;
            __builtin_memcpy(&sumv, &sumbits, 4);
            pk->sx[g][t] = scale;
            pk->sumx[g][t] = sumv;
        }
    }
}

static void q4i_batch_q4k(q4i_scratch_t *sc, float *out, const float *x,
                          const uint8_t *w, unsigned n,
                          unsigned first, unsigned end, unsigned tokens,
                          unsigned x_stride, unsigned out_stride) {
    const size_t stride = apx_row_bytes(APX_Q4_K, n);
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
    for (unsigned t0 = 0; t0 < tokens; t0 += 32) {
        const unsigned nt = tokens - t0 < 32 ? tokens - t0 : 32;
        const float *xb = x + (size_t)t0 * x_stride;
        float *ob = out + (size_t)t0 * out_stride;
        q4i_pack(&sc->pk, xb, nt, n, x_stride);
        for (unsigned row = first; row < end; row++) {
            const uint8_t *p = w + (size_t)row * stride;
            HVX_Vector acc = qzero;
            for (unsigned k = 0; k < n; k += 256) {
                const float d = hread(p), m = hread(p + 2);
                const HVX_Vector raw = loadu128(p + 16);
                const HVX_Vector lo = Q6_V_vand_VV(raw, mask0f);
                const HVX_Vector hi = Q6_Vub_vlsr_VubR(raw, 4);
                {
                    u32v *lp = (u32v *)__builtin_assume_aligned(sc->wlo, 128);
                    u32v *hp = (u32v *)__builtin_assume_aligned(sc->whi, 128);
                    *lp = vu(lo);
                    *hp = vu(hi);
                }
                /* Decode the 8 group scales and mins once per k-block. */
                const uint8_t *sb = p + 4;
                float ws[8], wm[8];
                for (unsigned j = 0; j < 4; j++) {
                    const unsigned s0 = sb[j], s1 = sb[j + 4], s2 = sb[j + 8];
                    ws[j] = d * (float)(s0 & 63u);
                    wm[j] = m * (float)(s1 & 63u);
                    ws[j + 4] = d * (float)((s2 & 15u) | ((s0 >> 6) << 4));
                    wm[j + 4] = m * (float)((s2 >> 4) | ((s1 >> 6) << 4));
                }
                const unsigned baseG = k >> 5;
                for (unsigned g = 0; g < 8; g++) {
                    const uint32_t *wg = ((g & 1u) ? sc->whi : sc->wlo) + (g >> 1) * 8u;
                    const unsigned G = baseG + g;
                    uint32_t wsb, wmb;
                    __builtin_memcpy(&wsb, &ws[g], 4);
                    __builtin_memcpy(&wmb, &wm[g], 4);
                    HVX_Vector a0 = Q6_V_vsplat_R(0), a1 = Q6_V_vsplat_R(0);
#define Q4I_KQ(Q, A) do { \
                        const HVX_Vector wv = Q6_V_vsplat_R((int)wg[(Q)]); \
                        const HVX_Vector xv = q4i_ld(&sc->pk.xq[G][(Q)][0][0]); \
                        (A) = Q6_Vw_vrmpyacc_VwVubVb((A), wv, xv); \
                    } while (0)
                    Q4I_KQ(0, a0); Q4I_KQ(1, a0); Q4I_KQ(2, a0); Q4I_KQ(3, a0);
                    Q4I_KQ(4, a1); Q4I_KQ(5, a1); Q4I_KQ(6, a1); Q4I_KQ(7, a1);
#undef Q4I_KQ
                    const HVX_Vector intdot = Q6_Vw_vadd_VwVw(a0, a1);
                    const HVX_Vector intsf = Q6_Vsf_equals_Vw(intdot);
                    const HVX_Vector psf = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vmpy_VsfRsf(intsf, (int)wsb));
                    const HVX_Vector prod =
                        Q6_Vqf32_vmpy_VsfVsf(psf, q4i_ld(&sc->pk.sx[G][0]));
                    const HVX_Vector bias = Q6_Vqf32_vmpy_VsfRsf(
                        q4i_ld(&sc->pk.sumx[G][0]), (int)wmb);
                    const HVX_Vector net = Q6_Vqf32_vsub_Vqf32Vqf32(prod, bias);
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, net);
                }
                p += 144;
            }
            const HVX_Vector accsf = Q6_Vsf_equals_Vqf32(acc);
            __builtin_memcpy(sc->outlane, &accsf, 128);
            for (unsigned t = 0; t < nt; t++)
                ob[(size_t)t * out_stride + row] = sc->outlane[t];
        }
    }
}

/* Code-first C1 Q4_K rows: per k-block codes are at p + block*128 and the
 * original 16-byte GGUF header is at p + nb*128 + block*16.  Arithmetic is
 * identical to q4i_batch_q4k, only the block addressing differs. */
static void q4i_batch_q4k_c1(q4i_scratch_t *sc, float *out, const float *x,
                             const uint8_t *w, unsigned n,
                             unsigned first, unsigned end, unsigned tokens,
                             unsigned x_stride, unsigned out_stride) {
    const unsigned nb = n / 256;
    const size_t stride = (size_t)nb * 144;
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
    for (unsigned t0 = 0; t0 < tokens; t0 += 32) {
        const unsigned nt = tokens - t0 < 32 ? tokens - t0 : 32;
        const float *xb = x + (size_t)t0 * x_stride;
        float *ob = out + (size_t)t0 * out_stride;
        q4i_pack(&sc->pk, xb, nt, n, x_stride);
        for (unsigned row = first; row < end; row++) {
            const uint8_t *rb = w + (size_t)row * stride;
            const uint8_t *codes = rb;
            const uint8_t *hdr = rb + (size_t)nb * 128;
            HVX_Vector acc = qzero;
            for (unsigned k = 0; k < n; k += 256) {
                const float d = hread(hdr), m = hread(hdr + 2);
                const HVX_Vector raw = loadu128(codes);
                const HVX_Vector lo = Q6_V_vand_VV(raw, mask0f);
                const HVX_Vector hi = Q6_Vub_vlsr_VubR(raw, 4);
                {
                    u32v *lp = (u32v *)__builtin_assume_aligned(sc->wlo, 128);
                    u32v *hp = (u32v *)__builtin_assume_aligned(sc->whi, 128);
                    *lp = vu(lo);
                    *hp = vu(hi);
                }
                const uint8_t *sb = hdr + 4;
                float ws[8], wm[8];
                for (unsigned j = 0; j < 4; j++) {
                    const unsigned s0 = sb[j], s1 = sb[j + 4], s2 = sb[j + 8];
                    ws[j] = d * (float)(s0 & 63u);
                    wm[j] = m * (float)(s1 & 63u);
                    ws[j + 4] = d * (float)((s2 & 15u) | ((s0 >> 6) << 4));
                    wm[j + 4] = m * (float)((s2 >> 4) | ((s1 >> 6) << 4));
                }
                const unsigned baseG = k >> 5;
                for (unsigned g = 0; g < 8; g++) {
                    const uint32_t *wg = ((g & 1u) ? sc->whi : sc->wlo) + (g >> 1) * 8u;
                    const unsigned G = baseG + g;
                    uint32_t wsb, wmb;
                    __builtin_memcpy(&wsb, &ws[g], 4);
                    __builtin_memcpy(&wmb, &wm[g], 4);
                    HVX_Vector a0 = Q6_V_vsplat_R(0), a1 = Q6_V_vsplat_R(0);
#define Q4I_KQC(Q, A) do { \
                        const HVX_Vector wv = Q6_V_vsplat_R((int)wg[(Q)]); \
                        const HVX_Vector xv = q4i_ld(&sc->pk.xq[G][(Q)][0][0]); \
                        (A) = Q6_Vw_vrmpyacc_VwVubVb((A), wv, xv); \
                    } while (0)
                    Q4I_KQC(0, a0); Q4I_KQC(1, a0); Q4I_KQC(2, a0); Q4I_KQC(3, a0);
                    Q4I_KQC(4, a1); Q4I_KQC(5, a1); Q4I_KQC(6, a1); Q4I_KQC(7, a1);
#undef Q4I_KQC
                    const HVX_Vector intdot = Q6_Vw_vadd_VwVw(a0, a1);
                    const HVX_Vector intsf = Q6_Vsf_equals_Vw(intdot);
                    const HVX_Vector psf = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vmpy_VsfRsf(intsf, (int)wsb));
                    const HVX_Vector prod =
                        Q6_Vqf32_vmpy_VsfVsf(psf, q4i_ld(&sc->pk.sx[G][0]));
                    const HVX_Vector bias = Q6_Vqf32_vmpy_VsfRsf(
                        q4i_ld(&sc->pk.sumx[G][0]), (int)wmb);
                    const HVX_Vector net = Q6_Vqf32_vsub_Vqf32Vqf32(prod, bias);
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, net);
                }
                codes += 128;
                hdr += 16;
            }
            const HVX_Vector accsf = Q6_Vsf_equals_Vqf32(acc);
            __builtin_memcpy(sc->outlane, &accsf, 128);
            for (unsigned t = 0; t < nt; t++)
                ob[(size_t)t * out_stride + row] = sc->outlane[t];
        }
    }
}

/* Packed Q4_K batch kernel fed by the shared activation pack.  Rows are
 * processed in a 4-row tile so each activation vector is loaded once per
 * group and reused across four weight rows, reducing xq loads and L2 traffic
 * by 4x (which matters most for K=6144 down projections).  Arithmetic is the
 * same per-group integer-dot / qfloat dequant sequence as q4i_batch_q4k, so
 * per-element results are bitwise identical. */
static inline void q4i_st128(void *p, HVX_Vector v) {
    __builtin_memcpy(p, &v, 128);
}

static void q4i_one_row_packed(const q4i_pack_t *pk, float *out,
                               const uint8_t *w, unsigned n,
                               unsigned row, unsigned nt, unsigned out_stride,
                               unsigned c1) {
    const unsigned nb = n / 256;
    const size_t stride = (size_t)nb * 144;
    const uint8_t *rb = w + (size_t)row * stride;
    const uint8_t *codes = c1 ? rb : rb + 16;
    const uint8_t *hdr = c1 ? rb + (size_t)nb * 128 : rb;
    const unsigned code_step = c1 ? 128u : 144u;
    const unsigned hdr_step = c1 ? 16u : 144u;
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
    _Alignas(128) uint32_t wlo[32], whi[32];
    HVX_Vector acc = qzero;
    for (unsigned k = 0; k < n; k += 256) {
        const float d = hread(hdr), m = hread(hdr + 2);
        const HVX_Vector raw = loadu128(codes);
        const HVX_Vector lo = Q6_V_vand_VV(raw, mask0f);
        const HVX_Vector hi = Q6_Vub_vlsr_VubR(raw, 4);
        q4i_st128(wlo, lo);
        q4i_st128(whi, hi);
        const uint8_t *sb = hdr + 4;
        float ws[8], wm[8];
        for (unsigned j = 0; j < 4; j++) {
            const unsigned s0 = sb[j], s1 = sb[j + 4], s2 = sb[j + 8];
            ws[j] = d * (float)(s0 & 63u);
            wm[j] = m * (float)(s1 & 63u);
            ws[j + 4] = d * (float)((s2 & 15u) | ((s0 >> 6) << 4));
            wm[j + 4] = m * (float)((s2 >> 4) | ((s1 >> 6) << 4));
        }
        const unsigned baseG = k >> 5;
        for (unsigned g = 0; g < 8; g++) {
            const uint32_t *wg = ((g & 1u) ? (uint32_t *)whi : (uint32_t *)wlo) + (g >> 1) * 8u;
            const unsigned G = baseG + g;
            uint32_t wsb, wmb;
            __builtin_memcpy(&wsb, &ws[g], 4);
            __builtin_memcpy(&wmb, &wm[g], 4);
            HVX_Vector a0 = Q6_V_vsplat_R(0), a1 = Q6_V_vsplat_R(0);
            for (unsigned q = 0; q < 8; q++) {
                const HVX_Vector wv = Q6_V_vsplat_R((int)wg[q]);
                const HVX_Vector xv = q4i_ld(&pk->xq[G][q][0][0]);
                if (q < 4) a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, wv, xv);
                else a1 = Q6_Vw_vrmpyacc_VwVubVb(a1, wv, xv);
            }
            const HVX_Vector intdot = Q6_Vw_vadd_VwVw(a0, a1);
            const HVX_Vector intsf = Q6_Vsf_equals_Vw(intdot);
            const HVX_Vector psf = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_VsfRsf(intsf, (int)wsb));
            const HVX_Vector prod =
                Q6_Vqf32_vmpy_VsfVsf(psf, q4i_ld(&pk->sx[G][0]));
            const HVX_Vector bias = Q6_Vqf32_vmpy_VsfRsf(
                q4i_ld(&pk->sumx[G][0]), (int)wmb);
            const HVX_Vector net = Q6_Vqf32_vsub_Vqf32Vqf32(prod, bias);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, net);
        }
        codes += code_step;
        hdr += hdr_step;
    }
    const HVX_Vector accsf = Q6_Vsf_equals_Vqf32(acc);
    _Alignas(128) float lanes[32];
    __builtin_memcpy(lanes, &accsf, 128);
    for (unsigned t = 0; t < nt; t++)
        out[(size_t)t * out_stride + row] = lanes[t];
}

static void q4i_batch_q4k_packed(const q4i_pack_t *pk, float *out,
                                 const uint8_t *w, unsigned n,
                                 unsigned first, unsigned end, unsigned tokens,
                                 unsigned out_stride, unsigned c1) {
    const unsigned nb = n / 256;
    const size_t stride = (size_t)nb * 144;
    const unsigned code_step = c1 ? 128u : 144u;
    const unsigned hdr_step = c1 ? 16u : 144u;
    const size_t codes_off = c1 ? 0u : 16u;
    const size_t hdr_off = c1 ? (size_t)nb * 128u : 0u;
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const unsigned nt = tokens; /* shared pack holds one <=32-token chunk */
    unsigned row = first;
    for (; row + 4u <= end; row += 4u) {
        const uint8_t *cp0 = w + (size_t)(row + 0) * stride + codes_off;
        const uint8_t *cp1 = w + (size_t)(row + 1) * stride + codes_off;
        const uint8_t *cp2 = w + (size_t)(row + 2) * stride + codes_off;
        const uint8_t *cp3 = w + (size_t)(row + 3) * stride + codes_off;
        const uint8_t *hp0 = w + (size_t)(row + 0) * stride + hdr_off;
        const uint8_t *hp1 = w + (size_t)(row + 1) * stride + hdr_off;
        const uint8_t *hp2 = w + (size_t)(row + 2) * stride + hdr_off;
        const uint8_t *hp3 = w + (size_t)(row + 3) * stride + hdr_off;
        /* Raw zero is the QFloat32 zero; spelling it as an sf splat avoids a
         * clang -O3 QFloat PHI miscompile with four loop-carried accumulators. */
        HVX_Vector acc0 = Q6_V_vsplat_R(0), acc1 = Q6_V_vsplat_R(0);
        HVX_Vector acc2 = Q6_V_vsplat_R(0), acc3 = Q6_V_vsplat_R(0);
        _Alignas(128) uint32_t wlo[4][32];
        _Alignas(128) uint32_t whi[4][32];
        for (unsigned k = 0; k < n; k += 256) {
            float ws[4][8], wm[4][8];
#define Q4I_TILE_DEC(R, CP, HP) do { \
                const float d = hread(HP), m = hread(HP + 2); \
                const HVX_Vector raw = loadu128(CP); \
                const HVX_Vector lo = Q6_V_vand_VV(raw, mask0f); \
                const HVX_Vector hi = Q6_Vub_vlsr_VubR(raw, 4); \
                q4i_st128(&wlo[R][0], lo); \
                q4i_st128(&whi[R][0], hi); \
                const uint8_t *sb = (HP) + 4; \
                for (unsigned j = 0; j < 4; j++) { \
                    const unsigned s0 = sb[j], s1 = sb[j + 4], s2 = sb[j + 8]; \
                    ws[R][j] = d * (float)(s0 & 63u); \
                    wm[R][j] = m * (float)(s1 & 63u); \
                    ws[R][j + 4] = d * (float)((s2 & 15u) | ((s0 >> 6) << 4)); \
                    wm[R][j + 4] = m * (float)((s2 >> 4) | ((s1 >> 6) << 4)); \
                } \
            } while (0)
            Q4I_TILE_DEC(0, cp0, hp0);
            Q4I_TILE_DEC(1, cp1, hp1);
            Q4I_TILE_DEC(2, cp2, hp2);
            Q4I_TILE_DEC(3, cp3, hp3);
#undef Q4I_TILE_DEC
            const unsigned baseG = k >> 5;
            for (unsigned g = 0; g < 8; g++) {
                const unsigned G = baseG + g;
                const HVX_Vector x0 = q4i_ld(&pk->xq[G][0][0]);
                const HVX_Vector x1 = q4i_ld(&pk->xq[G][1][0]);
                const HVX_Vector x2 = q4i_ld(&pk->xq[G][2][0]);
                const HVX_Vector x3 = q4i_ld(&pk->xq[G][3][0]);
                const HVX_Vector x4 = q4i_ld(&pk->xq[G][4][0]);
                const HVX_Vector x5 = q4i_ld(&pk->xq[G][5][0]);
                const HVX_Vector x6 = q4i_ld(&pk->xq[G][6][0]);
                const HVX_Vector x7 = q4i_ld(&pk->xq[G][7][0]);
                const HVX_Vector sxl = q4i_ld(&pk->sx[G][0]);
                const HVX_Vector sumxl = q4i_ld(&pk->sumx[G][0]);
#define Q4I_TILE_UPD(R, ACC) do { \
                    const uint32_t *wg = ((g & 1u) ? whi[R] : wlo[R]) + (g >> 1) * 8u; \
                    HVX_Vector a0 = Q6_V_vsplat_R(0), a1 = Q6_V_vsplat_R(0); \
                    a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, Q6_V_vsplat_R((int)wg[0]), x0); \
                    a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, Q6_V_vsplat_R((int)wg[1]), x1); \
                    a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, Q6_V_vsplat_R((int)wg[2]), x2); \
                    a0 = Q6_Vw_vrmpyacc_VwVubVb(a0, Q6_V_vsplat_R((int)wg[3]), x3); \
                    a1 = Q6_Vw_vrmpyacc_VwVubVb(a1, Q6_V_vsplat_R((int)wg[4]), x4); \
                    a1 = Q6_Vw_vrmpyacc_VwVubVb(a1, Q6_V_vsplat_R((int)wg[5]), x5); \
                    a1 = Q6_Vw_vrmpyacc_VwVubVb(a1, Q6_V_vsplat_R((int)wg[6]), x6); \
                    a1 = Q6_Vw_vrmpyacc_VwVubVb(a1, Q6_V_vsplat_R((int)wg[7]), x7); \
                    uint32_t wsb, wmb; \
                    __builtin_memcpy(&wsb, &ws[R][g], 4); \
                    __builtin_memcpy(&wmb, &wm[R][g], 4); \
                    const HVX_Vector intdot = Q6_Vw_vadd_VwVw(a0, a1); \
                    const HVX_Vector intsf = Q6_Vsf_equals_Vw(intdot); \
                    const HVX_Vector psf = Q6_Vsf_equals_Vqf32( \
                        Q6_Vqf32_vmpy_VsfRsf(intsf, (int)wsb)); \
                    const HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(psf, sxl); \
                    const HVX_Vector bias = Q6_Vqf32_vmpy_VsfRsf(sumxl, (int)wmb); \
                    const HVX_Vector net = Q6_Vqf32_vsub_Vqf32Vqf32(prod, bias); \
                    (ACC) = Q6_Vqf32_vadd_Vqf32Vqf32((ACC), net); \
                } while (0)
                Q4I_TILE_UPD(0, acc0);
                Q4I_TILE_UPD(1, acc1);
                Q4I_TILE_UPD(2, acc2);
                Q4I_TILE_UPD(3, acc3);
#undef Q4I_TILE_UPD
            }
            cp0 += code_step; cp1 += code_step; cp2 += code_step; cp3 += code_step;
            hp0 += hdr_step; hp1 += hdr_step; hp2 += hdr_step; hp3 += hdr_step;
        }
        _Alignas(128) float outl[4][32];
        const HVX_Vector s0 = Q6_Vsf_equals_Vqf32(acc0);
        const HVX_Vector s1 = Q6_Vsf_equals_Vqf32(acc1);
        const HVX_Vector s2 = Q6_Vsf_equals_Vqf32(acc2);
        const HVX_Vector s3 = Q6_Vsf_equals_Vqf32(acc3);
        __builtin_memcpy(&outl[0][0], &s0, 128);
        __builtin_memcpy(&outl[1][0], &s1, 128);
        __builtin_memcpy(&outl[2][0], &s2, 128);
        __builtin_memcpy(&outl[3][0], &s3, 128);
        for (unsigned t = 0; t < nt; t++) {
            float *ot = out + (size_t)t * out_stride + row;
            ot[0] = outl[0][t];
            ot[1] = outl[1][t];
            ot[2] = outl[2][t];
            ot[3] = outl[3][t];
        }
    }
    for (; row < end; row++)
        q4i_one_row_packed(pk, out, w, n, row, nt, out_stride, c1);
}

__attribute__((visibility("hidden")))
void apx_q4k_pack_batch(const float *x, unsigned cols, unsigned tokens,
                        unsigned x_stride) {
    q4i_pack(&q4i_shared_pack, x, tokens, cols, x_stride);
}

__attribute__((visibility("hidden")))
void apx_linear_batch_q4k_packed(float *out, const uint8_t *w, unsigned cols,
                                 unsigned first, unsigned end, unsigned tokens,
                                 unsigned out_stride, unsigned layout) {
    q4i_batch_q4k_packed(&q4i_shared_pack, out, w, cols, first, end, tokens,
                         out_stride, layout != 0);
}

static void q4i_batch_q6k(q4i_scratch_t *sc, float *out, const float *x,
                          const uint8_t *w, unsigned n,
                          unsigned first, unsigned end, unsigned tokens,
                          unsigned x_stride, unsigned out_stride) {
    const size_t stride = apx_row_bytes(APX_Q6_K, n);
    const HVX_Vector vmask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector vmask03 = Q6_V_vsplat_R(0x03030303);
    const HVX_Vector vmask20 = Q6_V_vsplat_R(0x20202020);
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
    for (unsigned t0 = 0; t0 < tokens; t0 += 32) {
        const unsigned nt = tokens - t0 < 32 ? tokens - t0 : 32;
        const float *xb = x + (size_t)t0 * x_stride;
        float *ob = out + (size_t)t0 * out_stride;
        q4i_pack(&sc->pk, xb, nt, n, x_stride);
        for (unsigned row = first; row < end; row++) {
            const uint8_t *p = w + (size_t)row * stride;
            HVX_Vector acc = qzero;
            for (unsigned k = 0; k < n; k += 256) {
                const float d = hread(p + 208);
                const HVX_Vector qlv = loadu128(p);
                const HVX_Vector qh12 = loadu128(p + 64);
                for (unsigned g = 0; g < 8; g++) {
                    const unsigned qlblk = 2u * (g >> 2) + (g & 1u);
                    const HVX_Vector ql = Q6_V_vror_VR(qlv, 32u * qlblk);
                    const HVX_Vector nib = (g & 2u) ? Q6_Vub_vlsr_VubR(ql, 4)
                                                    : Q6_V_vand_VV(ql, vmask0f);
                    const HVX_Vector qh = Q6_V_vror_VR(qh12, 64u + 32u * (g >> 2));
                    const unsigned hsh = 2u * (g & 3u);
                    HVX_Vector h2 = hsh ? Q6_Vub_vlsr_VubR(qh, hsh) : qh;
                    h2 = Q6_V_vand_VV(h2, vmask03);
                    h2 = Q6_Vw_vasl_VwR(h2, 4);
                    const HVX_Vector q6s = Q6_Vb_vsub_VbVb(
                        Q6_V_vor_VV(nib, h2), vmask20);
                    u32v *dst = (u32v *)__builtin_assume_aligned(sc->q6w[g], 128);
                    *dst = vu(q6s);
                }
                const unsigned baseG = k >> 5;
                for (unsigned g = 0; g < 8; g++) {
                    const uint32_t *wg = (const uint32_t *)sc->q6w[g];
                    const unsigned G = baseG + g;
                    const float wsa = d * (float)(int8_t)p[192 + 2 * g];
                    const float wsb = d * (float)(int8_t)p[193 + 2 * g];
                    uint32_t sab, sbb;
                    __builtin_memcpy(&sab, &wsa, 4);
                    __builtin_memcpy(&sbb, &wsb, 4);
                    HVX_Vector a0 = Q6_V_vsplat_R(0), a1 = Q6_V_vsplat_R(0);
#define Q4I_Q6Q(Q, A) do { \
                        const HVX_Vector wv = Q6_V_vsplat_R((int)wg[(Q)]); \
                        const HVX_Vector xv = q4i_ld(&sc->pk.xq[G][(Q)][0][0]); \
                        (A) = Q6_Vw_vrmpyacc_VwVbVb((A), wv, xv); \
                    } while (0)
                    Q4I_Q6Q(0, a0); Q4I_Q6Q(1, a0); Q4I_Q6Q(2, a0); Q4I_Q6Q(3, a0);
                    Q4I_Q6Q(4, a1); Q4I_Q6Q(5, a1); Q4I_Q6Q(6, a1); Q4I_Q6Q(7, a1);
#undef Q4I_Q6Q
                    const HVX_Vector h0 = Q6_Vqf32_vmpy_VsfRsf(
                        Q6_Vsf_equals_Vw(a0), (int)sab);
                    const HVX_Vector h1 = Q6_Vqf32_vmpy_VsfRsf(
                        Q6_Vsf_equals_Vw(a1), (int)sbb);
                    const HVX_Vector hsum = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(h0, h1));
                    const HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(
                        hsum, q4i_ld(&sc->pk.sx[G][0]));
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, prod);
                }
                p += 210;
            }
            const HVX_Vector accsf = Q6_Vsf_equals_Vqf32(acc);
            __builtin_memcpy(sc->outlane, &accsf, 128);
            for (unsigned t = 0; t < nt; t++)
                ob[(size_t)t * out_stride + row] = sc->outlane[t];
        }
    }
}

/* Baseline FP32 batch kernel kept for unsupported shapes. */
static void q4i_batch_fp32(float *out, const float *x, const uint8_t *w, unsigned n,
                           unsigned first, unsigned end, unsigned type,
                           unsigned tokens, unsigned x_stride, unsigned out_stride) {
    if (!tokens) return;
    const size_t stride = apx_row_bytes(type, n);
    for (unsigned t0 = 0; t0 < tokens; t0 += 32) {
        const unsigned nt = tokens - t0 < 32 ? tokens - t0 : 32;
        const float *xb = x + (size_t)t0 * x_stride;
        float *ob = out + (size_t)t0 * out_stride;
        for (unsigned row = first; row < end; row++) {
            const uint8_t *p = w + (size_t)row * stride;
            const u32v magic = vu(Q6_V_vsplat_R(0x4b000000));
            const u32v v15 = vu(Q6_V_vsplat_R(15));
            const u32v v30 = vu(Q6_V_vsplat_R(0x30));
            const f32v c8388608 = uf(magic);
            const f32v c8388640 = uf(vu(Q6_V_vsplat_R(0x4b000020)));
            f32v acc[32];
            for (unsigned t = 0; t < nt; t++) acc[t] = (f32v){0};
            for (unsigned k = 0; k < n; k += 256) {
                f32v dec[8];
                if (type == APX_Q4_K) {
                    const float d = hread(p), m = hread(p + 2);
                    u32v b0, b1, b2, b3;
                    widen_bytes(loadu128(p + 16), &b0, &b1, &b2, &b3);
#define Q4_DEC(G, CODES) dec[(G)] = (uf(((CODES)|magic)) - c8388608) * (d*(float)q4_scale(p+4,(G))) + (-m*(float)q4_min(p+4,(G)))
                    Q4_DEC(0, b0 & v15);
                    Q4_DEC(1, b0 >> 4);
                    Q4_DEC(2, b1 & v15);
                    Q4_DEC(3, b1 >> 4);
                    Q4_DEC(4, b2 & v15);
                    Q4_DEC(5, b2 >> 4);
                    Q4_DEC(6, b3 & v15);
                    Q4_DEC(7, b3 >> 4);
#undef Q4_DEC
                    p += 144;
                } else {
                    const float d = hread(p + 208);
                    u32v b0, b1, b2, b3;
                    widen_bytes(loadu128(p), &b0, &b1, &b2, &b3);
                    const HVX_VectorPair qhh = Q6_Wuh_vunpack_Vub(loadu128(p + 64));
                    const HVX_VectorPair qhw = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(qhh));
                    const u32v qh0 = vu(Q6_V_lo_W(qhw)), qh1 = vu(Q6_V_hi_W(qhw));
#define Q6_DEC(G, LOW, HIGH) dec[(G)] = (uf((((LOW)|(((HIGH))&v30))|magic)) - c8388640) * splat_half(d*(float)(int8_t)p[192+2*(G)],d*(float)(int8_t)p[193+2*(G)])
                    Q6_DEC(0, b0 & v15, qh0 << 4);
                    Q6_DEC(1, b1 & v15, qh0 << 2);
                    Q6_DEC(2, b0 >> 4, qh0);
                    Q6_DEC(3, b1 >> 4, qh0 >> 2);
                    Q6_DEC(4, b2 & v15, qh1 << 4);
                    Q6_DEC(5, b3 & v15, qh1 << 2);
                    Q6_DEC(6, b2 >> 4, qh1);
                    Q6_DEC(7, b3 >> 4, qh1 >> 2);
#undef Q6_DEC
                    p += 210;
                }
                for (unsigned t = 0; t < nt; t++) {
                    const float *xt = xb + (size_t)t * x_stride + k;
                    f32v z = acc[t];
                    for (unsigned g = 0; g < 8; g++) z = z + dec[g] * loadf(xt + 32 * g);
                    acc[t] = z;
                }
            }
            for (unsigned t = 0; t < nt; t++) {
                float sum = 0;
                for (unsigned i = 0; i < 32; i++) sum += acc[t][i];
                ob[(size_t)t * out_stride + row] = sum;
            }
        }
    }
}
#endif /* APX_HVX */

#if defined(APX_HVX)
/* Four-row Q6_K tile.  Split the raw block decode into the two 128-bit
 * hyperplanes: groups 0..3 use ql chunks A/B and qh half A, groups 4..7 use
 * ql chunks C/D and qh half B.  This keeps the live weight-vector set small
 * while sharing every activation load across four rows.  Per-row group order
 * and FP32 arithmetic are identical to the single-row apx_linear path. */
static __attribute__((noinline)) void q6_linear_rows4(
    float *out,const float *x,const uint8_t *w,unsigned cols,size_t stride) {
    const u32v magic=vu(Q6_V_vsplat_R(0x4b000000));
    const u32v v15=vu(Q6_V_vsplat_R(15));
    const u32v v30=vu(Q6_V_vsplat_R(0x30));
    const f32v c8388640=uf(vu(Q6_V_vsplat_R(0x4b000020)));
    const uint8_t *p[4];
    f32v z[4]={ (f32v){0}, (f32v){0}, (f32v){0}, (f32v){0} };
    for (unsigned r=0;r<4;r++) p[r]=w+(size_t)r*stride;
    for (unsigned k=0;k<cols;k+=256) {
        u32v b0[4],b1[4],qh[4];
        _Pragma("clang loop unroll(full)")
        for (unsigned r=0;r<4;r++) {
            const HVX_VectorPair hql=Q6_Wuh_vunpack_Vub(loadu128(p[r]));
            const HVX_VectorPair wb=Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(hql));
            const HVX_VectorPair hqh=Q6_Wuh_vunpack_Vub(loadu128(p[r]+64));
            const HVX_VectorPair wq=Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(hqh));
            b0[r]=vu(Q6_V_lo_W(wb));
            b1[r]=vu(Q6_V_hi_W(wb));
            qh[r]=vu(Q6_V_lo_W(wq));
        }
        float dv[4];
        _Pragma("clang loop unroll(full)")
        for (unsigned r=0;r<4;r++) dv[r]=q6_hread(p[r]+208);
#define Q6_R4_ACC(G,LOW,HIGH,OFF) do { \
            const f32v _xv=loadf(x+k+(OFF)); \
            _Pragma("clang loop unroll(full)") \
            for (unsigned r=0;r<4;r++) { \
                const int8_t *_sc=(const int8_t *)(const void *)(p[r]+192); \
                const float _a=dv[r]*(float)_sc[2*(G)]; \
                const float _b=dv[r]*(float)_sc[2*(G)+1]; \
                const f32v _sv=splat_half(_a,_b); \
                const u32v _codes=((LOW))|(((HIGH))&v30); \
                const f32v _f=uf(_codes|magic); \
                z[r]=z[r]+((_f-c8388640)*_sv)*_xv; \
            } \
        } while(0)
        Q6_R4_ACC(0,b0[r]&v15,qh[r]<<4,0);
        Q6_R4_ACC(1,b1[r]&v15,qh[r]<<2,32);
        Q6_R4_ACC(2,b0[r]>>4,qh[r],64);
        Q6_R4_ACC(3,b1[r]>>4,qh[r]>>2,96);
        u32v b2[4],b3[4],qh1[4];
        _Pragma("clang loop unroll(full)")
        for (unsigned r=0;r<4;r++) {
            const HVX_VectorPair hq=Q6_Wuh_vunpack_Vub(loadu128(p[r]+64));
            const HVX_VectorPair wb=Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(hq));
            const HVX_VectorPair wq=Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(hq));
            b2[r]=vu(Q6_V_lo_W(wb));
            b3[r]=vu(Q6_V_hi_W(wb));
            qh1[r]=vu(Q6_V_hi_W(wq));
        }
        Q6_R4_ACC(4,b2[r]&v15,qh1[r]<<4,128);
        Q6_R4_ACC(5,b3[r]&v15,qh1[r]<<2,160);
        Q6_R4_ACC(6,b2[r]>>4,qh1[r],192);
        Q6_R4_ACC(7,b3[r]>>4,qh1[r]>>2,224);
#undef Q6_R4_ACC
        _Pragma("clang loop unroll(full)")
        for (unsigned r=0;r<4;r++) p[r]+=210;
    }
    _Pragma("clang loop unroll(full)")
    for (unsigned r=0;r<4;r++) {
        float sum=0;
        for (unsigned i=0;i<32;i++) sum+=z[r][i];
        out[r]=sum;
    }
}
#endif

void apx_linear(float *out,const float *x,const uint8_t *w,unsigned n,
                unsigned first,unsigned end,unsigned type) {
    const size_t stride=apx_row_bytes(type,n);
    unsigned row=first;
#if defined(APX_HVX)
    if (type==APX_Q6_K&&stride&&end-first>256u) {
        for (;row+4<=end;row+=4)
            q6_linear_rows4(out+row,x,w+(size_t)row*stride,n,stride);
    }
#endif
    for (;row<end;row++) {
        const uint8_t *p=w+(size_t)row*stride;
#if defined(APX_HVX)
        const u32v magic=vu(Q6_V_vsplat_R(0x4b000000));
        const u32v v15=vu(Q6_V_vsplat_R(15));
        const u32v v30=vu(Q6_V_vsplat_R(0x30));
        const f32v c8388608=uf(magic);
        const f32v c8388640=uf(vu(Q6_V_vsplat_R(0x4b000020)));
        f32v z={0};
        for (unsigned k=0;k<n;k+=256) {
            if (type==APX_Q4_K) {
                const float d=hread(p), m=hread(p+2);
                u32v b0,b1,b2,b3;
                widen_bytes(loadu128(p+16),&b0,&b1,&b2,&b3);
#define Q4_ACC(G,CODES) do { \
                    const unsigned _s=q4_scale(p+4,(G)), _n=q4_min(p+4,(G)); \
                    const f32v _f=uf(((CODES)|magic)); \
                    z = z + ((_f - c8388608) * (d*(float)_s) + (-m*(float)_n)) * loadf(x+k+32*(G)); \
                } while (0)
                Q4_ACC(0,b0 & v15);
                Q4_ACC(1,b0 >> 4);
                Q4_ACC(2,b1 & v15);
                Q4_ACC(3,b1 >> 4);
                Q4_ACC(4,b2 & v15);
                Q4_ACC(5,b2 >> 4);
                Q4_ACC(6,b3 & v15);
                Q4_ACC(7,b3 >> 4);
#undef Q4_ACC
                p+=144;
            } else {
                const float d=hread(p+208);
                u32v b0,b1,b2,b3;
                widen_bytes(loadu128(p),&b0,&b1,&b2,&b3);
                const HVX_VectorPair qhh=Q6_Wuh_vunpack_Vub(loadu128(p+64));
                const HVX_VectorPair qhw=Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(qhh));
                const u32v qh0=vu(Q6_V_lo_W(qhw)), qh1=vu(Q6_V_hi_W(qhw));
#define Q6_ACC(G,LOW,HIGH) do { \
                    const float _a=d*(float)(int8_t)p[192+2*(G)]; \
                    const float _b=d*(float)(int8_t)p[193+2*(G)]; \
                    const f32v _sv=splat_half(_a,_b); \
                    const u32v _codes=(LOW)|(((HIGH))&v30); \
                    const f32v _f=uf(_codes|magic); \
                    z = z + ((_f - c8388640) * _sv) * loadf(x+k+32*(G)); \
                } while (0)
                Q6_ACC(0,b0 & v15,qh0 << 4);
                Q6_ACC(1,b1 & v15,qh0 << 2);
                Q6_ACC(2,b0 >> 4,qh0);
                Q6_ACC(3,b1 >> 4,qh0 >> 2);
                Q6_ACC(4,b2 & v15,qh1 << 4);
                Q6_ACC(5,b3 & v15,qh1 << 2);
                Q6_ACC(6,b2 >> 4,qh1);
                Q6_ACC(7,b3 >> 4,qh1 >> 2);
#undef Q6_ACC
                p+=210;
            }
        }
        float sum=0;
        for (unsigned i=0;i<32;i++) sum+=z[i];
#else
        float sum=0;
        float weights[256];
        for (unsigned k=0;k<n;k+=256) {
            apx_row_f32(weights,p,256,type);
            for (unsigned i=0;i<256;i++) sum+=weights[i]*x[k+i];
            p+=apx_row_bytes(type,256);
        }
#endif
        out[row]=sum;
    }
}

#if defined(APX_HVX)
// C1 layout: all 128-byte code blocks of a Q4_K row, then its 16-byte headers.
// Each row keeps the exact per-group dequant/multiply/add/reduce order of
// apx_linear; only activation loads are shared across a 4-row tile.
static inline __attribute__((always_inline)) f32v q4_block_c1(
    f32v z,const uint8_t *codes,const uint8_t *hdr,f32v xv0,f32v xv1,
    f32v xv2,f32v xv3,f32v xv4,f32v xv5,f32v xv6,f32v xv7) {
    const u32v magic=vu(Q6_V_vsplat_R(0x4b000000));
    const u32v v15=vu(Q6_V_vsplat_R(15));
    const f32v c8388608=uf(magic);
    const float d=hread(hdr), m=hread(hdr+2);
    u32v b0,b1,b2,b3;
    widen_bytes(loadu128(codes),&b0,&b1,&b2,&b3);
#define C1_Q4_ACC(G,CODES,XV) do { \
        const unsigned _s=q4_scale(hdr+4,(G)), _n=q4_min(hdr+4,(G)); \
        const f32v _f=uf(((CODES)|magic)); \
        z = z + (((_f - c8388608) * (d * (float)_s) + (-m * (float)_n)) * (XV)); \
    } while (0)
    C1_Q4_ACC(0,b0 & v15,xv0);
    C1_Q4_ACC(1,b0 >> 4,xv1);
    C1_Q4_ACC(2,b1 & v15,xv2);
    C1_Q4_ACC(3,b1 >> 4,xv3);
    C1_Q4_ACC(4,b2 & v15,xv4);
    C1_Q4_ACC(5,b2 >> 4,xv5);
    C1_Q4_ACC(6,b3 & v15,xv6);
    C1_Q4_ACC(7,b3 >> 4,xv7);
#undef C1_Q4_ACC
    return z;
}
#define C1_LOAD_X8(k) \
    const f32v xv0=loadf(x+(k)+0), xv1=loadf(x+(k)+32); \
    const f32v xv2=loadf(x+(k)+64), xv3=loadf(x+(k)+96); \
    const f32v xv4=loadf(x+(k)+128), xv5=loadf(x+(k)+160); \
    const f32v xv6=loadf(x+(k)+192), xv7=loadf(x+(k)+224)
static __attribute__((noinline)) void c1_rows4(float *out,const float *x,
                   const uint8_t *w,unsigned n,unsigned first,unsigned end) {
    const unsigned nb=n/256;
    const size_t stride=(size_t)nb*144;
    unsigned row=first;
    for (;row+4<=end;row+=4) {
        f32v z[4];
        const uint8_t *cp[4], *hp[4];
        _Pragma("clang loop unroll(full)")
        for (unsigned r=0;r<4;r++) {
            const uint8_t *rb=w+(size_t)(row+r)*stride;
            z[r]=(f32v){0};
            cp[r]=rb;
            hp[r]=rb+(size_t)nb*128;
        }
        for (unsigned k=0;k<n;k+=256) {
            C1_LOAD_X8(k);
            _Pragma("clang loop unroll(full)")
            for (unsigned r=0;r<4;r++) {
                z[r]=q4_block_c1(z[r],cp[r],hp[r],xv0,xv1,xv2,xv3,xv4,xv5,xv6,xv7);
                cp[r]+=128;
                hp[r]+=16;
            }
        }
        _Pragma("clang loop unroll(full)")
        for (unsigned r=0;r<4;r++) {
            float sum=0;
            for (unsigned i=0;i<32;i++) sum+=z[r][i];
            out[row+r]=sum;
        }
    }
    for (;row<end;row++) {
        const uint8_t *rb=w+(size_t)row*stride;
        const uint8_t *cp=rb, *hp=rb+(size_t)nb*128;
        f32v z=(f32v){0};
        for (unsigned k=0;k<n;k+=256) {
            C1_LOAD_X8(k);
            z=q4_block_c1(z,cp,hp,xv0,xv1,xv2,xv3,xv4,xv5,xv6,xv7);
            cp+=128;
            hp+=16;
        }
        float sum=0;
        for (unsigned i=0;i<32;i++) sum+=z[i];
        out[row]=sum;
    }
}
#undef C1_LOAD_X8
#endif

void apx_linear_c1(float *out,const float *x,const uint8_t *w,unsigned n,
                   unsigned first,unsigned end,unsigned type) {
#if defined(APX_HVX)
    if (type==APX_Q4_K) { c1_rows4(out,x,w,n,first,end); return; }
    apx_linear(out,x,w,n,first,end,type);
#else
    const unsigned nb=n/256;
    (void)type;
    for (unsigned row=first;row<end;row++) {
        const uint8_t *codes=w+(size_t)row*nb*144;
        const uint8_t *hdr=codes+(size_t)nb*128;
        float sum=0;
        for (unsigned bi=0;bi<nb;bi++,codes+=128,hdr+=16) {
            const float d=hread(hdr), m=hread(hdr+2);
            for (unsigned g=0;g<8;g++) {
                const float a=d*q4_scale(hdr+4,g), z=m*q4_min(hdr+4,g);
                for (unsigned i=0;i<32;i++) {
                    const unsigned q=(codes[32*(g/2)+i]>>(4*(g%2)))&15u;
                    sum += (a*(float)q - z)*x[bi*256+32*g+i];
                }
            }
        }
        out[row]=sum;
    }
#endif
}

void apx_linear_c1_batch(float *out,const float *x,const uint8_t *w,unsigned n,
                         unsigned first,unsigned end,unsigned type,
                         unsigned tokens,unsigned x_stride,unsigned out_stride) {
#if defined(APX_HVX)
    if (!tokens) return;
    if (type==APX_Q4_K && tokens>1 && end>first &&
        n>0 && n<=Q4I_MAX_G*32u && (n&255u)==0) {
        q4i_scratch_t *sc=q4i_acquire();
        if (sc) {
            q4i_batch_q4k_c1(sc,out,x,w,n,first,end,tokens,x_stride,out_stride);
            q4i_release(sc);
            return;
        }
    }
    if (type!=APX_Q4_K) {
        for (unsigned t=0;t<tokens;t++)
            apx_linear_c1(out+(size_t)t*out_stride,x+(size_t)t*x_stride,w,n,first,end,type);
        return;
    }
    const unsigned nb=n/256;
    const size_t stride=(size_t)nb*144;
    for (unsigned t0=0;t0<tokens;t0+=32) {
        const unsigned nt=tokens-t0<32?tokens-t0:32;
        const float *xb=x+(size_t)t0*x_stride;
        float *ob=out+(size_t)t0*out_stride;
        for (unsigned row=first;row<end;row++) {
            const uint8_t *rb=w+(size_t)row*stride;
            const uint8_t *codes=rb, *hdr=rb+(size_t)nb*128;
            const u32v magic=vu(Q6_V_vsplat_R(0x4b000000));
            const u32v v15=vu(Q6_V_vsplat_R(15));
            const f32v c8388608=uf(magic);
            f32v acc[32];
            for (unsigned t=0;t<nt;t++) acc[t]=(f32v){0};
            for (unsigned k=0;k<n;k+=256) {
                const float d=hread(hdr), m=hread(hdr+2);
                u32v b0,b1,b2,b3;
                widen_bytes(loadu128(codes),&b0,&b1,&b2,&b3);
                f32v dec[8];
#define C1_Q4_DEC(G,CODES) dec[(G)] = (uf(((CODES)|magic)) - c8388608) * (d*(float)q4_scale(hdr+4,(G))) + (-m*(float)q4_min(hdr+4,(G)))
                C1_Q4_DEC(0,b0 & v15);
                C1_Q4_DEC(1,b0 >> 4);
                C1_Q4_DEC(2,b1 & v15);
                C1_Q4_DEC(3,b1 >> 4);
                C1_Q4_DEC(4,b2 & v15);
                C1_Q4_DEC(5,b2 >> 4);
                C1_Q4_DEC(6,b3 & v15);
                C1_Q4_DEC(7,b3 >> 4);
#undef C1_Q4_DEC
                codes+=128;
                hdr+=16;
                for (unsigned t=0;t<nt;t++) {
                    const float *xt=xb+(size_t)t*x_stride+k;
                    f32v z=acc[t];
                    for (unsigned g=0;g<8;g++) z = z + dec[g] * loadf(xt+32*g);
                    acc[t]=z;
                }
            }
            for (unsigned t=0;t<nt;t++) {
                float sum=0;
                for (unsigned i=0;i<32;i++) sum+=acc[t][i];
                ob[(size_t)t*out_stride+row]=sum;
            }
        }
    }
#else
    for (unsigned t=0;t<tokens;t++)
        apx_linear_c1(out+(size_t)t*out_stride,x+(size_t)t*x_stride,w,n,first,end,type);
#endif
}

#if defined(APX_HVX)
static inline HVX_Vector q8_load128a(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 128), 128);
    return v;
}
static inline HVX_Vector q8_splat_f(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return Q6_V_vsplat_R((int)u);
}
static inline HVX_Vector q8_splat_u32(uint32_t u) {
    return Q6_V_vsplat_R((int)u);
}
// Four floats repeated over 8 lanes each.
static inline __attribute__((always_inline)) f32v q8_build4(
    float a0, float a1, float a2, float a3) {
    const HVX_Vector s0 = q8_splat_f(a0), s1 = q8_splat_f(a1);
    const HVX_Vector s2 = q8_splat_f(a2), s3 = q8_splat_f(a3);
    HVX_Vector r = Q6_V_vmux_QVV(Q6_Q_vsetq_R(96), s2, s3);
    r = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), s1, r);
    r = Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), s0, r);
    return uf(vu(r));
}
static inline __attribute__((always_inline)) f32v q8_q4_block_hdr(
    f32v z, const uint8_t *codes, const struct apx_q4_hdr *h,
    HVX_Vector xq_ev, HVX_Vector xq_od, f32v ax_ev, f32v ax_od,
    const float *bs, float *bias, HVX_Vector m0f) {
    const float d = h->d, m = h->m, md = -m;
    uint32_t sw0, sw1, nw0, nw1;
    memcpy(&sw0, h->s, 4);
    memcpy(&sw1, h->s + 4, 4);
    memcpy(&nw0, h->n, 4);
    memcpy(&nw1, h->n + 4, 4);
    const HVX_Vector raw = q8_load128a(codes);
    const HVX_Vector we = Q6_V_vand_VV(raw, m0f);
    const HVX_Vector wo = Q6_Vub_vlsr_VubR(raw, 4);
    const HVX_Vector de = Q6_Vw_vrmpy_VubVb(we, xq_ev);
    const HVX_Vector dod = Q6_Vw_vrmpy_VubVb(wo, xq_od);
    const f32v fe = uf(vu(Q6_Vsf_equals_Vw(de)));
    const f32v fo = uf(vu(Q6_Vsf_equals_Vw(dod)));
#define Q8_U8(w, j) ((unsigned)(((w) >> (8u * (j))) & 0xffu))
    const f32v ce =
        q8_build4(d * (float)Q8_U8(sw0, 0), d * (float)Q8_U8(sw0, 2),
                  d * (float)Q8_U8(sw1, 0), d * (float)Q8_U8(sw1, 2)) * ax_ev;
    const f32v co =
        q8_build4(d * (float)Q8_U8(sw0, 1), d * (float)Q8_U8(sw0, 3),
                  d * (float)Q8_U8(sw1, 1), d * (float)Q8_U8(sw1, 3)) * ax_od;
    const float nb0 = (float)Q8_U8(nw0, 0) * bs[0] +
                      (float)Q8_U8(nw0, 2) * bs[2] +
                      (float)Q8_U8(nw1, 0) * bs[4] +
                      (float)Q8_U8(nw1, 2) * bs[6] +
                      (float)Q8_U8(nw0, 1) * bs[1] +
                      (float)Q8_U8(nw0, 3) * bs[3] +
                      (float)Q8_U8(nw1, 1) * bs[5] +
                      (float)Q8_U8(nw1, 3) * bs[7];
    *bias += md * nb0;
#undef Q8_U8
    return z + fe * ce + fo * co;
}
static __attribute__((noinline)) void q8_rows4_hdr(
    float *out, const struct apx_q8_block *pack, const uint8_t *w,
    unsigned cols, unsigned first, unsigned end) {
    const unsigned nb = cols / 256;
    const size_t stride = apx_row_bytes_hdr(APX_Q4_K, cols);
    const HVX_Vector m0f = q8_splat_u32(0x0f0f0f0fu);
    unsigned row = first;
    for (; row + 4 <= end; row += 4) {
        f32v z[4];
        float sb[4] = {0, 0, 0, 0};
        const uint8_t *cp[4], *hp[4];
        _Pragma("clang loop unroll(full)")
        for (unsigned r = 0; r < 4; r++) {
            const uint8_t *rb = w + (size_t)(row + r) * stride;
            z[r] = (f32v){0};
            cp[r] = rb;
            hp[r] = rb + (size_t)nb * 128;
        }
        for (unsigned k = 0; k < cols; k += 256) {
            const struct apx_q8_block *blk = &pack[k >> 8];
            const HVX_Vector xq_ev = loadu128(blk->q[0]);
            const HVX_Vector xq_od = loadu128(blk->q[1]);
            const f32v ax_ev = loadf(blk->ax[0]);
            const f32v ax_od = loadf(blk->ax[1]);
            _Pragma("clang loop unroll(full)")
            for (unsigned r = 0; r < 4; r++) {
                z[r] = q8_q4_block_hdr(
                    z[r], cp[r], (const struct apx_q4_hdr *)(const void *)hp[r],
                    xq_ev, xq_od, ax_ev, ax_od, blk->bs, &sb[r], m0f);
                cp[r] += 128;
                hp[r] += 24;
            }
        }
        _Pragma("clang loop unroll(full)")
        for (unsigned r = 0; r < 4; r++) {
            float sum = sb[r];
            for (unsigned i = 0; i < 32; i++) sum += z[r][i];
            out[row + r] = sum;
        }
    }
    for (; row < end; row++) {
        const uint8_t *rb = w + (size_t)row * stride;
        const uint8_t *cp = rb;
        const uint8_t *hp = rb + (size_t)nb * 128;
        f32v z = (f32v){0};
        float sb = 0;
        for (unsigned k = 0; k < cols; k += 256) {
            const struct apx_q8_block *blk = &pack[k >> 8];
            const HVX_Vector xq_ev = loadu128(blk->q[0]);
            const HVX_Vector xq_od = loadu128(blk->q[1]);
            const f32v ax_ev = loadf(blk->ax[0]);
            const f32v ax_od = loadf(blk->ax[1]);
            z = q8_q4_block_hdr(
                z, cp, (const struct apx_q4_hdr *)(const void *)hp,
                xq_ev, xq_od, ax_ev, ax_od, blk->bs, &sb, m0f);
            cp += 128;
            hp += 24;
        }
        float sum = sb;
        for (unsigned i = 0; i < 32; i++) sum += z[i];
        out[row] = sum;
    }
}
void apx_linear_q8_hdr(float *out, const struct apx_q8_block *pack,
                       const uint8_t *w, unsigned cols, unsigned first,
                       unsigned end) {
    q8_rows4_hdr(out, pack, w, cols, first, end);
}
static inline __attribute__((always_inline)) f32v q8_q4_block_c1(
    f32v z, const uint8_t *codes, const uint8_t *h,
    HVX_Vector xq_ev, HVX_Vector xq_od, f32v ax_ev, f32v ax_od,
    const float *bs, float *bias, HVX_Vector m0f) {
    const float d = hread(h), m = hread(h + 2);
    const uint8_t *s = h + 4;
    const unsigned s0 = s[0] & 63u, s1 = s[1] & 63u;
    const unsigned s2 = s[2] & 63u, s3 = s[3] & 63u;
    const unsigned s4 = (s[8] & 15u) | ((unsigned)(s[0] >> 6) << 4);
    const unsigned s5 = (s[9] & 15u) | ((unsigned)(s[1] >> 6) << 4);
    const unsigned s6 = (s[10] & 15u) | ((unsigned)(s[2] >> 6) << 4);
    const unsigned s7 = (s[11] & 15u) | ((unsigned)(s[3] >> 6) << 4);
    const unsigned n0 = s[4] & 63u, n1 = s[5] & 63u;
    const unsigned n2 = s[6] & 63u, n3 = s[7] & 63u;
    const unsigned n4 = (s[8] >> 4) | ((unsigned)(s[4] >> 6) << 4);
    const unsigned n5 = (s[9] >> 4) | ((unsigned)(s[5] >> 6) << 4);
    const unsigned n6 = (s[10] >> 4) | ((unsigned)(s[6] >> 6) << 4);
    const unsigned n7 = (s[11] >> 4) | ((unsigned)(s[7] >> 6) << 4);
    const HVX_Vector raw = loadu128(codes);
    const HVX_Vector we = Q6_V_vand_VV(raw, m0f);
    const HVX_Vector wo = Q6_Vub_vlsr_VubR(raw, 4);
    const HVX_Vector de = Q6_Vw_vrmpy_VubVb(we, xq_ev);
    const HVX_Vector dod = Q6_Vw_vrmpy_VubVb(wo, xq_od);
    const f32v fe = uf(vu(Q6_Vsf_equals_Vw(de)));
    const f32v fo = uf(vu(Q6_Vsf_equals_Vw(dod)));
    const f32v ce =
        q8_build4(d * (float)s0, d * (float)s2, d * (float)s4, d * (float)s6) * ax_ev;
    const f32v co =
        q8_build4(d * (float)s1, d * (float)s3, d * (float)s5, d * (float)s7) * ax_od;
    const float nb0 = (float)n0 * bs[0] + (float)n2 * bs[2] +
                      (float)n4 * bs[4] + (float)n6 * bs[6] +
                      (float)n1 * bs[1] + (float)n3 * bs[3] +
                      (float)n5 * bs[5] + (float)n7 * bs[7];
    *bias += (-m) * nb0;
    return z + fe * ce + fo * co;
}
static __attribute__((noinline)) void q8_rows4_c1(
    float *out, const struct apx_q8_block *pack, const uint8_t *w,
    unsigned cols, unsigned first, unsigned end) {
    const unsigned nb = cols / 256;
    const size_t stride = (size_t)nb * 144;
    const HVX_Vector m0f = q8_splat_u32(0x0f0f0f0fu);
    unsigned row = first;
    for (; row + 4 <= end; row += 4) {
        f32v z[4];
        float sb[4] = {0, 0, 0, 0};
        const uint8_t *cp[4], *hp[4];
        _Pragma("clang loop unroll(full)")
        for (unsigned r = 0; r < 4; r++) {
            const uint8_t *rb = w + (size_t)(row + r) * stride;
            z[r] = (f32v){0};
            cp[r] = rb;
            hp[r] = rb + (size_t)nb * 128;
        }
        for (unsigned k = 0; k < cols; k += 256) {
            const struct apx_q8_block *blk = &pack[k >> 8];
            const HVX_Vector xq_ev = loadu128(blk->q[0]);
            const HVX_Vector xq_od = loadu128(blk->q[1]);
            const f32v ax_ev = loadf(blk->ax[0]);
            const f32v ax_od = loadf(blk->ax[1]);
            _Pragma("clang loop unroll(full)")
            for (unsigned r = 0; r < 4; r++) {
                z[r] = q8_q4_block_c1(
                    z[r], cp[r], hp[r],
                    xq_ev, xq_od, ax_ev, ax_od, blk->bs, &sb[r], m0f);
                cp[r] += 128;
                hp[r] += 16;
            }
        }
        _Pragma("clang loop unroll(full)")
        for (unsigned r = 0; r < 4; r++) {
            float sum = sb[r];
            for (unsigned i = 0; i < 32; i++) sum += z[r][i];
            out[row + r] = sum;
        }
    }
    for (; row < end; row++) {
        const uint8_t *rb = w + (size_t)row * stride;
        const uint8_t *cp = rb;
        const uint8_t *hp = rb + (size_t)nb * 128;
        f32v z = (f32v){0};
        float sb = 0;
        for (unsigned k = 0; k < cols; k += 256) {
            const struct apx_q8_block *blk = &pack[k >> 8];
            const HVX_Vector xq_ev = loadu128(blk->q[0]);
            const HVX_Vector xq_od = loadu128(blk->q[1]);
            const f32v ax_ev = loadf(blk->ax[0]);
            const f32v ax_od = loadf(blk->ax[1]);
            z = q8_q4_block_c1(z, cp, hp,
                               xq_ev, xq_od, ax_ev, ax_od, blk->bs, &sb, m0f);
            cp += 128;
            hp += 16;
        }
        float sum = sb;
        for (unsigned i = 0; i < 32; i++) sum += z[i];
        out[row] = sum;
    }
}
void apx_linear_q8_c1(float *out, const struct apx_q8_block *pack,
                      const uint8_t *w, unsigned cols, unsigned first,
                      unsigned end) {
    q8_rows4_c1(out, pack, w, cols, first, end);
}
static __attribute__((noinline)) void q8_rows_hdr_batch(
    float *out, const struct apx_q8_block *packt, const uint8_t *w,
    unsigned cols, unsigned first, unsigned end, unsigned tokens,
    unsigned out_stride) {
    const unsigned nb = cols / 256;
    const size_t stride = apx_row_bytes_hdr(APX_Q4_K, cols);
    const HVX_Vector m0f = q8_splat_u32(0x0f0f0f0fu);
    for (unsigned row = first; row < end; row++) {
        const uint8_t *rb = w + (size_t)row * stride;
        for (unsigned t0 = 0; t0 < tokens; t0 += 8) {
            const unsigned nt = tokens - t0 < 8 ? tokens - t0 : 8;
            f32v z[8];
            float sb[8];
            for (unsigned t = 0; t < nt; t++) {
                z[t] = (f32v){0};
                sb[t] = 0;
            }
            const uint8_t *cp = rb;
            const uint8_t *hp = rb + (size_t)nb * 128;
            for (unsigned k = 0; k < cols; k += 256) {
                const struct apx_q4_hdr *h =
                    (const struct apx_q4_hdr *)(const void *)hp;
                const float d = h->d, m = h->m, md = -m;
                uint32_t sw0, sw1, nw0, nw1;
                memcpy(&sw0, h->s, 4);
                memcpy(&sw1, h->s + 4, 4);
                memcpy(&nw0, h->n, 4);
                memcpy(&nw1, h->n + 4, 4);
                const HVX_Vector raw = q8_load128a(cp);
                const HVX_Vector we = Q6_V_vand_VV(raw, m0f);
                const HVX_Vector wo = Q6_Vub_vlsr_VubR(raw, 4);
#define Q8_U8B(w, j) ((unsigned)(((w) >> (8u * (j))) & 0xffu))
                const f32v bce = q8_build4(
                    d * (float)Q8_U8B(sw0, 0), d * (float)Q8_U8B(sw0, 2),
                    d * (float)Q8_U8B(sw1, 0), d * (float)Q8_U8B(sw1, 2));
                const f32v bco = q8_build4(
                    d * (float)Q8_U8B(sw0, 1), d * (float)Q8_U8B(sw0, 3),
                    d * (float)Q8_U8B(sw1, 1), d * (float)Q8_U8B(sw1, 3));
                const float n0 = (float)Q8_U8B(nw0, 0), n1 = (float)Q8_U8B(nw0, 1);
                const float n2 = (float)Q8_U8B(nw0, 2), n3 = (float)Q8_U8B(nw0, 3);
                const float n4 = (float)Q8_U8B(nw1, 0), n5 = (float)Q8_U8B(nw1, 1);
                const float n6 = (float)Q8_U8B(nw1, 2), n7 = (float)Q8_U8B(nw1, 3);
#undef Q8_U8B
                for (unsigned t = 0; t < nt; t++) {
                    const struct apx_q8_block *blk =
                        &packt[(size_t)(t0 + t) * nb + (k >> 8)];
                    const HVX_Vector xq_ev = loadu128(blk->q[0]);
                    const HVX_Vector xq_od = loadu128(blk->q[1]);
                    const HVX_Vector de = Q6_Vw_vrmpy_VubVb(we, xq_ev);
                    const HVX_Vector dod = Q6_Vw_vrmpy_VubVb(wo, xq_od);
                    const f32v fe = uf(vu(Q6_Vsf_equals_Vw(de)));
                    const f32v fo = uf(vu(Q6_Vsf_equals_Vw(dod)));
                    const f32v ce = bce * loadf(blk->ax[0]);
                    const f32v co = bco * loadf(blk->ax[1]);
                    const float *bs = blk->bs;
                    const float nb0 = n0 * bs[0] + n2 * bs[2] +
                                      n4 * bs[4] + n6 * bs[6] +
                                      n1 * bs[1] + n3 * bs[3] +
                                      n5 * bs[5] + n7 * bs[7];
                    sb[t] += md * nb0;
                    z[t] = z[t] + fe * ce + fo * co;
                }
                cp += 128;
                hp += 24;
            }
            for (unsigned t = 0; t < nt; t++) {
                float sum = sb[t];
                for (unsigned i = 0; i < 32; i++) sum += z[t][i];
                out[(size_t)(t0 + t) * out_stride + row] = sum;
            }
        }
    }
}
void apx_linear_q8_hdr_batch(float *out, const struct apx_q8_block *pack,
                             const uint8_t *w, unsigned cols, unsigned first,
                             unsigned end, unsigned tokens, unsigned x_stride,
                             unsigned out_stride) {
    (void)x_stride;
    q8_rows_hdr_batch(out, pack, w, cols, first, end, tokens, out_stride);
}
#else
void apx_linear_q8_hdr(float *out, const struct apx_q8_block *pack,
                       const uint8_t *w, unsigned cols, unsigned first,
                       unsigned end) {
    const unsigned nb = cols / 256;
    const size_t stride = apx_row_bytes_hdr(APX_Q4_K, cols);
    for (unsigned row = first; row < end; row++) {
        const uint8_t *rb = w + (size_t)row * stride;
        float acc = 0;
        for (unsigned b = 0; b < nb; b++) {
            const struct apx_q8_block *blk = &pack[b];
            const uint8_t *codes = rb + (size_t)b * 128;
            const struct apx_q4_hdr *h = (const struct apx_q4_hdr *)
                (const void *)(rb + (size_t)nb * 128 + (size_t)b * 24);
            for (unsigned g = 0; g < 8; g++) {
                const unsigned base = (g >> 1) * 32u, shift = (g & 1) * 4u;
                const int8_t *xq = &blk->q[g & 1u][(g >> 1) * 32u];
                int dot = 0;
                for (unsigned i = 0; i < 32; i++)
                    dot += (int)((codes[base + i] >> shift) & 15u) * (int)xq[i];
                const float ax = blk->ax[g & 1u][(g >> 1) * 8u];
                acc += (h->d * (float)h->s[g]) * ax * (float)dot +
                       (-h->m * (float)h->n[g]) * blk->bs[g];
            }
        }
        out[row] = acc;
    }
}
void apx_linear_q8_hdr_batch(float *out, const struct apx_q8_block *pack,
                             const uint8_t *w, unsigned cols, unsigned first,
                             unsigned end, unsigned tokens, unsigned x_stride,
                             unsigned out_stride) {
    (void)x_stride;
    const unsigned nb = cols / 256;
    for (unsigned t = 0; t < tokens; t++)
        apx_linear_q8_hdr(out + (size_t)t * out_stride,
                          pack + (size_t)t * nb, w, cols, first, end);
}
void apx_linear_q8_c1(float *out, const struct apx_q8_block *pack,
                      const uint8_t *w, unsigned cols, unsigned first,
                      unsigned end) {
    const unsigned nb = cols / 256;
    const size_t stride = (size_t)nb * 144;
    for (unsigned row = first; row < end; row++) {
        const uint8_t *rb = w + (size_t)row * stride;
        const uint8_t *codes = rb;
        const uint8_t *hdr = rb + (size_t)nb * 128;
        float acc = 0;
        for (unsigned b = 0; b < nb; b++) {
            const struct apx_q8_block *blk = &pack[b];
            const uint8_t *h = hdr + (size_t)b * 16;
            const float d = hread(h), m = hread(h + 2);
            const uint8_t *s = h + 4;
            for (unsigned g = 0; g < 8; g++) {
                const unsigned sg = g < 4
                    ? s[g] & 63u
                    : (s[g + 4] & 15u) | ((unsigned)(s[g - 4] >> 6) << 4);
                const unsigned ng = g < 4
                    ? s[g + 4] & 63u
                    : (s[g + 4] >> 4) | ((unsigned)(s[g] >> 6) << 4);
                const unsigned base = (g >> 1) * 32u, shift = (g & 1) * 4u;
                const int8_t *xq = &blk->q[g & 1u][(g >> 1) * 32u];
                const uint8_t *c = codes + (size_t)b * 128;
                int dot = 0;
                for (unsigned i = 0; i < 32; i++)
                    dot += (int)((c[base + i] >> shift) & 15u) * (int)xq[i];
                const float ax = blk->ax[g & 1u][(g >> 1) * 8u];
                acc += (d * (float)sg) * ax * (float)dot +
                       (-m * (float)ng) * blk->bs[g];
            }
        }
        out[row] = acc;
    }
}
#endif

float apx_add_ssq(float *dst,const float *src,const float *w_rms,unsigned n,float eps) {
#if defined(APX_HVX)
    if (n>=64u && (n&63u)==0 && (((uintptr_t)dst|(uintptr_t)src)&127u)==0) {
        if (w_rms) {
            const uint64_t ctrl=Q6_P_combine_RR((int)(n*4u),Q6_R_combine_RlRl((int)(n*4u),1));
            Q6_l2fetch_AP((void *)(uintptr_t)w_rms,ctrl);
        }
        const HVX_Vector zero=Q6_V_vzero();
        HVX_Vector acc0=Q6_Vqf32_vadd_VsfVsf(zero,zero);
        HVX_Vector acc1=Q6_Vqf32_vsub_VsfVsf(zero,zero);
        __asm__("" : "+v"(acc0), "+v"(acc1));
        const unsigned pairs=n>>6u;
        for (unsigned k=0;k<pairs;k++) {
            const unsigned i=k<<6u;
            const HVX_Vector y0_qf=Q6_Vqf32_vadd_VsfVsf(loadv_aligned(dst+i),loadv_aligned(src+i));
            const HVX_Vector y1_qf=Q6_Vqf32_vadd_VsfVsf(loadv_aligned(dst+i+32u),loadv_aligned(src+i+32u));
            storev_aligned(dst+i,Q6_Vsf_equals_Vqf32(y0_qf));
            storev_aligned(dst+i+32u,Q6_Vsf_equals_Vqf32(y1_qf));
            acc0=Q6_Vqf32_vadd_Vqf32Vqf32(acc0,Q6_Vqf32_vmpy_Vqf32Vqf32(y0_qf,y0_qf));
            acc1=Q6_Vqf32_vadd_Vqf32Vqf32(acc1,Q6_Vqf32_vmpy_Vqf32Vqf32(y1_qf,y1_qf));
        }
        const HVX_Vector ssum=hv_qf_horiz_sum(Q6_Vqf32_vadd_Vqf32Vqf32(acc0,acc1));
        const int32_t sbits=Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(ssum),0);
        float sum; __builtin_memcpy(&sum,&sbits,4);
        return leaf_rsqrt_f32(sum*(1.0f/(float)n)+eps);
    }
#endif
    (void)w_rms;
    float sum=0.0f;
    for (unsigned i=0;i<n;i++) {
        const float y=dst[i]+src[i];
        dst[i]=y;
        sum+=y*y;
    }
    return 1.0f/sqrtf(sum/(float)n+eps);
}
float apx_rms_ssq(const float *x,const float *w_rms,unsigned n,float eps) {
#if defined(APX_HVX)
    if (n>=64u && (n&63u)==0 && ((uintptr_t)x&127u)==0) {
        if (w_rms) {
            const uint64_t ctrl=Q6_P_combine_RR((int)(n*4u),Q6_R_combine_RlRl((int)(n*4u),1));
            Q6_l2fetch_AP((void *)(uintptr_t)w_rms,ctrl);
        }
        const HVX_Vector zero=Q6_V_vzero();
        HVX_Vector acc0=Q6_Vqf32_vadd_VsfVsf(zero,zero);
        HVX_Vector acc1=Q6_Vqf32_vsub_VsfVsf(zero,zero);
        __asm__("" : "+v"(acc0), "+v"(acc1));
        const unsigned pairs=n>>6u;
        for (unsigned k=0;k<pairs;k++) {
            const unsigned i=k<<6u;
            const HVX_Vector v0=loadv_aligned(x+i);
            const HVX_Vector v1=loadv_aligned(x+i+32u);
            acc0=Q6_Vqf32_vadd_Vqf32Vqf32(acc0,Q6_Vqf32_vmpy_VsfVsf(v0,v0));
            acc1=Q6_Vqf32_vadd_Vqf32Vqf32(acc1,Q6_Vqf32_vmpy_VsfVsf(v1,v1));
        }
        const HVX_Vector ssum=hv_qf_horiz_sum(Q6_Vqf32_vadd_Vqf32Vqf32(acc0,acc1));
        const int32_t sbits=Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(ssum),0);
        float sum; __builtin_memcpy(&sum,&sbits,4);
        return leaf_rsqrt_f32(sum*(1.0f/(float)n)+eps);
    }
#endif
    (void)w_rms;
    float sum=0.0f;
    for (unsigned i=0;i<n;i++) sum+=x[i]*x[i];
    return 1.0f/sqrtf(sum/(float)n+eps);
}
void apx_rms(float *out,const float *x,const float *w,unsigned n,float eps) {
#if defined(APX_HVX)
    if (n>=64u && (n&63u)==0 && (((uintptr_t)out|(uintptr_t)x)&127u)==0) {
        const float r=apx_rms_ssq(x,w,n,eps);
        int32_t rbits; __builtin_memcpy(&rbits,&r,4);
        const HVX_Vector r_sf=Q6_V_vsplat_R((int)rbits);
        const unsigned pairs=n>>6u;
        const HVX_Vector zero=Q6_V_vzero();
        if (((uintptr_t)w&127u)==0) {
            for (unsigned k=0;k<pairs;k++) {
                const unsigned i=k<<6u;
                const HVX_Vector w0=Q6_Vqf32_vmpy_VsfVsf(loadv_aligned(w+i),r_sf);
                const HVX_Vector w1=Q6_Vqf32_vmpy_VsfVsf(loadv_aligned(w+i+32u),r_sf);
                const HVX_Vector z0=Q6_Vqf32_vmpy_Vqf32Vqf32(w0,Q6_Vqf32_vadd_VsfVsf(loadv_aligned(x+i),zero));
                const HVX_Vector z1=Q6_Vqf32_vmpy_Vqf32Vqf32(w1,Q6_Vqf32_vadd_VsfVsf(loadv_aligned(x+i+32u),zero));
                storev_aligned(out+i,Q6_Vsf_equals_Vqf32(z0));
                storev_aligned(out+i+32u,Q6_Vsf_equals_Vqf32(z1));
            }
        } else {
            for (unsigned k=0;k<pairs;k++) {
                const unsigned i=k<<6u;
                const HVX_Vector w0=Q6_Vqf32_vmpy_VsfVsf(loadu128(w+i),r_sf);
                const HVX_Vector w1=Q6_Vqf32_vmpy_VsfVsf(loadu128(w+i+32u),r_sf);
                const HVX_Vector z0=Q6_Vqf32_vmpy_Vqf32Vqf32(w0,Q6_Vqf32_vadd_VsfVsf(loadv_aligned(x+i),zero));
                const HVX_Vector z1=Q6_Vqf32_vmpy_Vqf32Vqf32(w1,Q6_Vqf32_vadd_VsfVsf(loadv_aligned(x+i+32u),zero));
                storev_aligned(out+i,Q6_Vsf_equals_Vqf32(z0));
                storev_aligned(out+i+32u,Q6_Vsf_equals_Vqf32(z1));
            }
        }
        return;
    }
#endif
    float sum=0;
    for (unsigned i=0;i<n;i++) sum+=x[i]*x[i];
    const float r=1.0f/sqrtf(sum/n+eps);
    for (unsigned i=0;i<n;i++) out[i]=(x[i]*r)*w[i];
}
void apx_rope(float *x,const float *cos,const float *sin,unsigned heads,unsigned d) {
    for (unsigned h=0;h<heads;h++,x+=d) for (unsigned i=0;i<d/2;i++) {
        float a=x[2*i], b=x[2*i+1];
        x[2*i]=a*cos[i]-b*sin[i]; x[2*i+1]=a*sin[i]+b*cos[i];
    }
}
void apx_add(float *dst,const float *src,unsigned n) {
#if defined(APX_HVX)
    if (n>=32u && ((((uintptr_t)dst|(uintptr_t)src)&127u)==0)) {
        const unsigned pairs=n>>6u;
        for (unsigned k=0;k<pairs;k++) {
            const unsigned i=k<<6u;
            const HVX_Vector d0=loadv_aligned(dst+i), s0=loadv_aligned(src+i);
            const HVX_Vector d1=loadv_aligned(dst+i+32u), s1=loadv_aligned(src+i+32u);
            storev_aligned(dst+i,Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(d0,s0)));
            storev_aligned(dst+i+32u,Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(d1,s1)));
        }
        unsigned i=pairs<<6u;
        if (i+32u<=n) {
            storev_aligned(dst+i,Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_VsfVsf(loadv_aligned(dst+i),loadv_aligned(src+i))));
            i+=32u;
        }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (;i<n;i++) dst[i]+=src[i];
        return;
    }
#endif
    for (unsigned i=0;i<n;i++) dst[i]+=src[i];
}
#if defined(APX_HVX)
/* Fully interleaved 4-chunk swiglu: all four chunks walk the same arithmetic
 * graph stage by stage (clamp -> exp input -> splits -> polynomial -> Newton
 * -> final multiply).  The integer exponent assembly is done directly on z,
 * which removes the z->r->nf->z dependency, and interleaving lets the
 * compiler keep constants in registers instead of spilling them to the
 * stack every chunk.  Same intrinsics and order per chunk as swiglu_fast_vec,
 * so results are bit-exact. */
static inline __attribute__((always_inline)) void swiglu_vectors_keep(
    float *out, HVX_Vector *res, const HVX_Vector *gate, const HVX_Vector *u,
    unsigned width) {
    const HVX_Vector vc = Q6_V_vsplat_R((int)0xC2A00000u);
    const HVX_Vector vp = Q6_V_vsplat_R((int)0x42A00000u);
    const HVX_Vector va = Q6_V_vsplat_R((int)0x3fb8aa3bu);
    const HVX_Vector magic = Q6_V_vsplat_R((int)0x4b400000u);
    const HVX_Vector h0 = Q6_V_vsplat_R((int)0x3f317200u);
    const HVX_Vector h1 = Q6_V_vsplat_R((int)0x35bfbe8eu);
    const HVX_Vector p0 = Q6_V_vsplat_R((int)0x3ab60b61u);
    const HVX_Vector p1 = Q6_V_vsplat_R((int)0x3c088889u);
    const HVX_Vector p2 = Q6_V_vsplat_R((int)0x3d2aaaabu);
    const HVX_Vector p3 = Q6_V_vsplat_R((int)0x3e2aaaabu);
    const HVX_Vector p4 = Q6_V_vsplat_R((int)0x3f000000u);
    const HVX_Vector p5 = Q6_V_vsplat_R((int)0x3f800000u);
    const HVX_Vector v1 = Q6_V_vsplat_R((int)0x3f800000u);
    const HVX_Vector sbias = Q6_V_vsplat_R(127);
    const HVX_Vector rnd = Q6_V_vsplat_R((int)0x7EF311C3u);
    const HVX_Vector two = Q6_V_vsplat_R((int)0x40000000u);
    HVX_Vector g[4], x[4], z[4];
    for (unsigned k=0;k<width;k++) {
        g[k]=gate ? gate[k] : loadv_aligned(out+32u*k);
    }
    for (unsigned k=0;k<width;k++)
        x[k]=Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vfneg_Vsf(g[k]),vc),vp);
    for (unsigned k=0;k<width;k++)
        z[k]=hv_sf_add(hv_sf_mul(x[k],va),magic);
    u32v sb[4];
    for (unsigned k=0;k<width;k++)
        sb[k]=(vu(z[k])+vu(sbias))<<23;
    HVX_Vector r[4];
    for (unsigned k=0;k<width;k++) {
        const HVX_Vector nf=hv_sf_sub(z[k],magic);
        r[k]=hv_sf_sub(x[k],hv_sf_mul(nf,h0));
        r[k]=hv_sf_sub(r[k],hv_sf_mul(nf,h1));
    }
    HVX_Vector p[4];
    for (unsigned k=0;k<width;k++) {
        HVX_Vector q=p0;
        q=hv_sf_add(hv_sf_mul(q,r[k]),p1);
        q=hv_sf_add(hv_sf_mul(q,r[k]),p2);
        q=hv_sf_add(hv_sf_mul(q,r[k]),p3);
        q=hv_sf_add(hv_sf_mul(q,r[k]),p4);
        q=hv_sf_add(hv_sf_mul(q,r[k]),p5);
        p[k]=hv_sf_add(hv_sf_mul(q,r[k]),p5);
    }
    for (unsigned k=0;k<width;k++) {
        const HVX_Vector d=hv_sf_add(hv_sf_mul(p[k],hv_from_u32v(sb[k])),v1);
        HVX_Vector rec=hv_from_u32v(vu(rnd)-vu(d));
        rec=hv_sf_mul(rec,hv_sf_sub(two,hv_sf_mul(d,rec)));
        rec=hv_sf_mul(rec,hv_sf_sub(two,hv_sf_mul(d,rec)));
        rec=hv_sf_mul(rec,hv_sf_sub(two,hv_sf_mul(d,rec)));
        const HVX_Vector v=hv_sf_mul(hv_sf_mul(g[k],rec),u[k]);
        if (res) res[k]=v;
        storev_aligned(out+32u*k,v);
    }
}
static inline __attribute__((always_inline)) void swiglu_vectors(
    float *out, const HVX_Vector *gate, const HVX_Vector *u, unsigned width) {
    swiglu_vectors_keep(out,NULL,gate,u,width);
}

static void swiglu_vec_chunks(float *gate,const float *up,unsigned chunks) {
    for (unsigned i=0;i<chunks;i++)
        storev_aligned(gate+32u*i,
                       swiglu_qf32_vec(loadv_aligned(gate+32u*i),
                                       loadv_aligned(up+32u*i)));
}

/* Consume Up tiles directly. Gate is either tiled too (paired) or
 * already in the strided FP32 destination (single-Up fallback).  In handoff
 * mode the same register values are also rounded to fp16 pairs and written
 * back over the consumed Up tile chunks, which already have the packed Down
 * activation layout; pairs past `tokens` are zero-filled. */
static inline __attribute__((always_inline)) void hmx_pack_store(
    uint8_t *p, HVX_Vector v) {
    __builtin_memcpy(__builtin_assume_aligned(p, 128), &v, 128);
}
static inline __attribute__((always_inline)) void hmx_swiglu_range(
    float *out, unsigned stride, const uint8_t *gate, const uint8_t *up,
    unsigned tokens, unsigned begin, unsigned end, int paired, int pack) {
    enum { NCOL = 6144u / 32u, TILE_BYTES = 2048u };
    for (unsigned t = begin * 2u; t < end * 2u; t += 2u) {
        const unsigned half = t / 32u, pair = (t % 32u) / 2u;
        const size_t offset = (size_t)half * NCOL * TILE_BYTES + pair * 128u;
        const uint8_t *ut = up + offset;
        if (pack && t >= tokens) {
            const HVX_Vector z = Q6_V_vsplat_R(0);
            for (unsigned c = 0; c < NCOL; ++c)
                hmx_pack_store((uint8_t *)(ut + (size_t)c * TILE_BYTES), z);
            continue;
        }
        const uint8_t *gt = paired ? gate + offset : NULL;
        float *o0 = out + (size_t)t * stride;
        float *o1 = t + 1u < tokens ? o0 + stride : NULL;
        for (unsigned c = 0; c < NCOL; c += 4u) {
            HVX_Vector g0[4], g1[4], u0[4], u1[4];
            for (unsigned k = 0; k < 4u; ++k) {
                const unsigned col = (c + k) * TILE_BYTES;
                if (paired) {
                    const HVX_VectorPair g = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(gt + col));
                    g0[k] = Q6_V_lo_W(g);
                    g1[k] = Q6_V_hi_W(g);
                }
                const HVX_VectorPair u = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(ut + col));
                u0[k] = Q6_V_lo_W(u);
                u1[k] = Q6_V_hi_W(u);
            }
            if (!pack) {
                swiglu_vectors(o0 + c * 32u, paired ? g0 : NULL, u0, 4);
                if (o1) swiglu_vectors(o1 + c * 32u, paired ? g1 : NULL, u1, 4);
            } else {
                HVX_Vector r0[4], r1[4];
                swiglu_vectors_keep(o0 + c * 32u, r0, paired ? g0 : NULL, u0, 4);
                if (o1) {
                    swiglu_vectors_keep(o1 + c * 32u, r1, paired ? g1 : NULL, u1, 4);
                } else {
                    for (unsigned k = 0; k < 4u; ++k) r1[k] = Q6_V_vsplat_R(0);
                }
                for (unsigned k = 0; k < 4u; ++k) {
                    const HVX_Vector hf = Q6_Vhf_vcvt_VsfVsf(r0[k], r1[k]);
                    hmx_pack_store((uint8_t *)(ut + (size_t)(c + k) * TILE_BYTES), hf);
                }
            }
        }
    }
}
void apx_hmx_up_swiglu_range(float *gate, unsigned stride, const uint8_t *up,
                             unsigned tokens, unsigned begin, unsigned end) {
    hmx_swiglu_range(gate, stride, NULL, up, tokens, begin, end, 0, 0);
}
void apx_hmx_gate_up_swiglu_range(float *out, unsigned stride, const uint8_t *gate,
                                  const uint8_t *up, unsigned tokens, unsigned begin, unsigned end,
                                  int pack) {
    hmx_swiglu_range(out, stride, gate, up, tokens, begin, end, 1, pack);
}
#endif
void apx_swiglu(float *gate,const float *up,unsigned n) {
#if defined(APX_HVX)
    if ((((uintptr_t)gate|(uintptr_t)up)&127u)==0) {
        const unsigned chunks=n/32u;
        swiglu_vec_chunks(gate,up,chunks);
        unsigned i=chunks*32u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (;i<n;i++) gate[i]=apx_swiglu_fast_scalar(gate[i],up[i]);
        return;
    }
#endif
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (unsigned i=0;i<n;i++) gate[i]=apx_swiglu_fast_scalar(gate[i],up[i]);
}
__attribute__((visibility("hidden")))
void apx_swiglu_lane_batch(float *gate,const float *up,unsigned n,unsigned tokens,
                           unsigned stride,unsigned lane,unsigned lanes) {
#if defined(APX_HVX)
    if (n>=32u && (n&31u)==0 && (stride&31u)==0 &&
        ((((uintptr_t)gate|(uintptr_t)up)&127u)==0)) {
        const unsigned nc=n/32u;
        const size_t total=(size_t)tokens*nc;
        size_t idx=(total*lane)/lanes;
        const size_t end=(total*(lane+1u))/lanes;
        while (idx<end) {
            const unsigned t=(unsigned)(idx/nc);
            const unsigned c=(unsigned)(idx%nc);
            size_t take=end-idx;
            if (take>nc-c) take=nc-c;
            swiglu_vec_chunks(gate+(size_t)t*stride+(size_t)c*32u,
                              up+(size_t)t*stride+(size_t)c*32u,(unsigned)take);
            idx+=take;
        }
        return;
    }
#endif
    for (unsigned t=lane;t<tokens;t+=lanes)
        apx_swiglu(gate+(size_t)t*stride,up+(size_t)t*stride,n);
}
#if defined(APX_HVX)
static void apx_gqa_hvx(float *out,const float *q,const uint16_t *k,const uint16_t *v,
                        float *scores,unsigned hq,unsigned hk,unsigned d,unsigned visible);
#endif
void apx_gqa(float *out,const float *q,const uint16_t *k,const uint16_t *v,
             float *scores,unsigned hq,unsigned hk,unsigned d,unsigned visible) {
#if defined(APX_HVX)
    if (d==128u && visible && hk && hq%hk==0 &&
        (visible<=128u || (((uintptr_t)scores)&127u)==0)) {
        apx_gqa_hvx(out,q,k,v,scores,hq,hk,d,visible);
        return;
    }
#endif
    const unsigned group=hq/hk, stride=hk*d;
    const float scale=1.0f/sqrtf((float)d);
    for (unsigned h=0;h<hq;h++,q+=d,out+=d) {
        const unsigned offset=(h/group)*d;
        float max=-INFINITY;
        for (unsigned p=0;p<visible;p++) {
            const uint16_t *row=k+p*stride+offset; float sum=0;
            for (unsigned i=0;i<d;i++) sum+=q[i]*apx_f16_value(row[i]);
            max=fmaxf(max,scores[p]=sum*scale);
        }
        memset(out,0,d*sizeof(float));
        float sum=0;
        for (unsigned p=0;p<visible;p++) {
            const float weight=expf(scores[p]-max); sum+=weight;
            const uint16_t *row=v+p*stride+offset;
            for (unsigned i=0;i<d;i++) out[i]+=weight*apx_f16_value(row[i]);
        }
        for (unsigned i=0;i<d;i++) out[i]/=sum;
    }
}

void apx_linear_batch(float *out,const float *x,const uint8_t *w,unsigned n,
                      unsigned first,unsigned end,unsigned type,
                      unsigned tokens,unsigned x_stride,unsigned out_stride) {
#if defined(APX_HVX)
    if (tokens > 1 && end > first &&
        n > 0 && n <= Q4I_MAX_G * 32u && (n & 255u) == 0) {
        if (type == APX_Q4_K || type == APX_Q6_K) {
            q4i_scratch_t *sc = q4i_acquire();
            if (sc) {
                if (type == APX_Q4_K)
                    q4i_batch_q4k(sc, out, x, w, n, first, end, tokens, x_stride, out_stride);
                else
                    q4i_batch_q6k(sc, out, x, w, n, first, end, tokens, x_stride, out_stride);
                q4i_release(sc);
                return;
            }
        }
    }
    q4i_batch_fp32(out, x, w, n, first, end, type, tokens, x_stride, out_stride);
#else
    for (unsigned t=0;t<tokens;t++)
        apx_linear(out+(size_t)t*out_stride,x+(size_t)t*x_stride,w,n,first,end,type);
#endif
}

#if defined(APX_HVX)
// HVX GQA fast path for head dimension 128. Q/out float lanes are
// deinterleaved into the even/odd layout produced by expanding two 64-half
// K/V rows, and two Q heads sharing a KV head share each converted K/V row.
// Pass 1 stores raw dot products; softmax is vectorized in qf32 (magic-number
// range reduction with a degree-6 exp polynomial) and writes qf32 weights in
// place; pass 2 accumulates weighted V in qf32 and normalizes at store time.
static inline void gqa_deint_pair(HVX_Vector a,HVX_Vector b,HVX_Vector *e,HVX_Vector *o) {
    const HVX_VectorPair p=Q6_W_vdeal_VVR(b,a,-4);
    *e=Q6_V_lo_W(p); *o=Q6_V_hi_W(p);
}
static inline void gqa_reint_pair(HVX_Vector e,HVX_Vector o,HVX_Vector *a,HVX_Vector *b) {
    const HVX_VectorPair p=Q6_W_vshuff_VVR(o,e,-4);
    *a=Q6_V_lo_W(p); *b=Q6_V_hi_W(p);
}
static inline HVX_Vector gqa_qf_add(HVX_Vector a,HVX_Vector b) {
    return Q6_Vqf32_vadd_Vqf32Vqf32(a,b);
}
static inline HVX_Vector gqa_qf_mul(HVX_Vector a,HVX_Vector b) {
    return Q6_Vqf32_vmpy_Vqf32Vqf32(a,b);
}
static inline HVX_Vector gqa_qf_sub(HVX_Vector a,HVX_Vector b) {
    return Q6_Vqf32_vsub_Vqf32Vqf32(a,b);
}
static inline HVX_Vector gqa_sf_to_qf(HVX_Vector sf,HVX_Vector z) {
    return Q6_Vqf32_vadd_VsfVsf(sf,z);
}
static inline void gqa_hf_to_qf_pair(HVX_Vector raw,HVX_Vector ones,
                                     HVX_Vector *e,HVX_Vector *o) {
    const HVX_VectorPair p=Q6_Wqf32_vmpy_VhfVhf(raw,ones);
    *e=Q6_V_lo_W(p); *o=Q6_V_hi_W(p);
}
static inline float gqa_sf_lane0(HVX_Vector v) {
    const int32_t bits=Q6_R_vextract_VR(v,0);
    float f; __builtin_memcpy(&f,&bits,4); return f;
}
static inline HVX_Vector gqa_load_wq(const float *sc,unsigned p) {
    int32_t bits; __builtin_memcpy(&bits,&sc[p],4);
    return Q6_V_vsplat_R((int)bits);
}
static inline void gqa_load_q(const float *p,HVX_Vector zero,HVX_Vector *q0,HVX_Vector *q1,
                              HVX_Vector *q2,HVX_Vector *q3) {
    HVX_Vector e,o;
    gqa_deint_pair(loadu128(p),loadu128(p+32),&e,&o);
    *q0=gqa_sf_to_qf(e,zero); *q1=gqa_sf_to_qf(o,zero);
    gqa_deint_pair(loadu128(p+64),loadu128(p+96),&e,&o);
    *q2=gqa_sf_to_qf(e,zero); *q3=gqa_sf_to_qf(o,zero);
}
static inline void gqa_store4(float *op,HVX_Vector a0,HVX_Vector a1,HVX_Vector a2,HVX_Vector a3,
                              HVX_Vector invq) {
    HVX_Vector s0=Q6_Vsf_equals_Vqf32(gqa_qf_mul(a0,invq));
    HVX_Vector s1=Q6_Vsf_equals_Vqf32(gqa_qf_mul(a1,invq));
    HVX_Vector s2=Q6_Vsf_equals_Vqf32(gqa_qf_mul(a2,invq));
    HVX_Vector s3=Q6_Vsf_equals_Vqf32(gqa_qf_mul(a3,invq));
    HVX_Vector r0,r1,r2,r3;
    gqa_reint_pair(s0,s1,&r0,&r1);
    gqa_reint_pair(s2,s3,&r2,&r3);
    __builtin_memcpy(op,&r0,128);
    __builtin_memcpy(op+32,&r1,128);
    __builtin_memcpy(op+64,&r2,128);
    __builtin_memcpy(op+96,&r3,128);
}
static inline float gqa_vec_hmax(const float *sc,unsigned stride) {
    HVX_Vector mx=loadv_aligned(sc);
    for (unsigned off=32;off<stride;off+=32) {
        const HVX_Vector v=loadv_aligned(sc+off);
        mx=Q6_Vsf_vfmax_VsfVsf(mx,v);
    }
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,64));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,32));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,16));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,8));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,4));
    return gqa_sf_lane0(mx);
}
// Vector softmax over visible padded to stride (multiple of 32). Raw scores
// are converted in place to qf32 exp weights; returns 1/sum(weights).
static __attribute__((noinline)) float gqa_softmax_q(float *sc,unsigned visible,unsigned stride) {
    const float neg_big=-1.0e30f;
    for (unsigned p=visible;p<stride;p++) sc[p]=neg_big;
    const HVX_Vector zero=Q6_V_vzero();
    const float mx=gqa_vec_hmax(sc,stride);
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
        const HVX_Vector s=loadv_aligned(sc+off);
        const HVX_Vector d=Q6_Vsf_vfmax_VsfVsf(
            hv_sf_mul(hv_sf_sub(s,max_sf),scale_sf),neg80_sf);
        const HVX_Vector y=hv_sf_mul(d,log2e_sf);
        const HVX_Vector z=hv_sf_add(y,magic_sf);
        const HVX_Vector nf=hv_sf_sub(z,magic_sf);
        HVX_Vector r=hv_sf_sub(d,hv_sf_mul(nf,hi_sf));
        r=hv_sf_sub(r,hv_sf_mul(nf,lo_sf));
        const HVX_Vector p=hv_exp_poly_sf(r);
        const u32v sb=(vu(z)+vu(bias127))<<23;
        const HVX_Vector w_sf=hv_sf_mul(p,hv_from_u32v(sb));
        const HVX_Vector w_q=hv_sf_to_qf(w_sf,zero);
        sum_q=hv_qf_add(sum_q,w_q);
        __builtin_memcpy(__builtin_assume_aligned(sc+off,128),&w_q,128);
    }
    const HVX_Vector sum_sf=Q6_Vsf_equals_Vqf32(hv_qf_horiz_sum(sum_q));
    return 1.0f/gqa_sf_lane0(sum_sf);
}
// Split pass helpers keep each loop's live HVX set below 32 registers so the
// qf32 accumulators stay in registers without conversions or spills.
static __attribute__((noinline)) void apx_gqa_p1_2(const float *q,const uint16_t *kp,
    unsigned stride,unsigned visible,float *sc0,float *sc1) {
    const HVX_Vector zero=Q6_V_vzero();
    const HVX_Vector ones=Q6_V_vsplat_R(0x3c003c00);
    HVX_Vector q00,q01,q02,q03,q10,q11,q12,q13;
    gqa_load_q(q,zero,&q00,&q01,&q02,&q03);
    gqa_load_q(q+128,zero,&q10,&q11,&q12,&q13);
    for (unsigned p=0;p<visible;p++) {
        const uint16_t *row=kp+(size_t)p*stride;
        HVX_Vector k0,k1,k2,k3;
        gqa_hf_to_qf_pair(loadu128(row),ones,&k0,&k1);
        gqa_hf_to_qf_pair(loadu128(row+64),ones,&k2,&k3);
        HVX_Vector a=gqa_qf_mul(q00,k0);
        HVX_Vector b=gqa_qf_mul(q10,k0);
        a=gqa_qf_add(a,gqa_qf_mul(q01,k1));
        b=gqa_qf_add(b,gqa_qf_mul(q11,k1));
        a=gqa_qf_add(a,gqa_qf_mul(q02,k2));
        b=gqa_qf_add(b,gqa_qf_mul(q12,k2));
        a=gqa_qf_add(a,gqa_qf_mul(q03,k3));
        b=gqa_qf_add(b,gqa_qf_mul(q13,k3));
        const HVX_Vector s0=Q6_Vsf_equals_Vqf32(hv_qf_horiz_sum(a));
        const HVX_Vector s1=Q6_Vsf_equals_Vqf32(hv_qf_horiz_sum(b));
        const int32_t b0=Q6_R_vextract_VR(s0,0);
        const int32_t b1=Q6_R_vextract_VR(s1,0);
        __builtin_memcpy(&sc0[p],&b0,4);
        __builtin_memcpy(&sc1[p],&b1,4);
    }
}
static __attribute__((noinline)) void apx_gqa_p2_2(float *out,const uint16_t *vp,
    unsigned stride,unsigned visible,const float *sc0,const float *sc1,
    float inv0,float inv1) {
    const HVX_Vector zero=Q6_V_vzero();
    const HVX_Vector ones=Q6_V_vsplat_R(0x3c003c00);
    HVX_Vector a00,a01,a02,a03,a10,a11,a12,a13;
    {
        HVX_Vector v0,v1,v2,v3;
        gqa_hf_to_qf_pair(loadu128(vp),ones,&v0,&v1);
        gqa_hf_to_qf_pair(loadu128(vp+64),ones,&v2,&v3);
        const HVX_Vector w0q=gqa_load_wq(sc0,0);
        a00=gqa_qf_mul(w0q,v0); a01=gqa_qf_mul(w0q,v1);
        a02=gqa_qf_mul(w0q,v2); a03=gqa_qf_mul(w0q,v3);
        const HVX_Vector w1q=gqa_load_wq(sc1,0);
        a10=gqa_qf_mul(w1q,v0); a11=gqa_qf_mul(w1q,v1);
        a12=gqa_qf_mul(w1q,v2); a13=gqa_qf_mul(w1q,v3);
    }
    for (unsigned p=1;p<visible;p++) {
        const uint16_t *row=vp+(size_t)p*stride;
        HVX_Vector v0,v1,v2,v3;
        gqa_hf_to_qf_pair(loadu128(row),ones,&v0,&v1);
        gqa_hf_to_qf_pair(loadu128(row+64),ones,&v2,&v3);
        const HVX_Vector w0q=gqa_load_wq(sc0,p);
        a00=gqa_qf_add(a00,gqa_qf_mul(w0q,v0)); a01=gqa_qf_add(a01,gqa_qf_mul(w0q,v1));
        a02=gqa_qf_add(a02,gqa_qf_mul(w0q,v2)); a03=gqa_qf_add(a03,gqa_qf_mul(w0q,v3));
        const HVX_Vector w1q=gqa_load_wq(sc1,p);
        a10=gqa_qf_add(a10,gqa_qf_mul(w1q,v0)); a11=gqa_qf_add(a11,gqa_qf_mul(w1q,v1));
        a12=gqa_qf_add(a12,gqa_qf_mul(w1q,v2)); a13=gqa_qf_add(a13,gqa_qf_mul(w1q,v3));
    }
    int32_t i0,i1;
    __builtin_memcpy(&i0,&inv0,4); __builtin_memcpy(&i1,&inv1,4);
    const HVX_Vector inv0q=gqa_sf_to_qf(Q6_V_vsplat_R((int)i0),zero);
    const HVX_Vector inv1q=gqa_sf_to_qf(Q6_V_vsplat_R((int)i1),zero);
    gqa_store4(out,a00,a01,a02,a03,inv0q);
    gqa_store4(out+128,a10,a11,a12,a13,inv1q);
}
static __attribute__((noinline)) void apx_gqa_p1_1(const float *q,const uint16_t *kp,
    unsigned stride,unsigned visible,float *sc) {
    const HVX_Vector zero=Q6_V_vzero();
    const HVX_Vector ones=Q6_V_vsplat_R(0x3c003c00);
    HVX_Vector q0,q1,q2,q3;
    gqa_load_q(q,zero,&q0,&q1,&q2,&q3);
    for (unsigned p=0;p<visible;p++) {
        const uint16_t *row=kp+(size_t)p*stride;
        HVX_Vector k0,k1,k2,k3;
        gqa_hf_to_qf_pair(loadu128(row),ones,&k0,&k1);
        gqa_hf_to_qf_pair(loadu128(row+64),ones,&k2,&k3);
        HVX_Vector d=gqa_qf_mul(q0,k0);
        d=gqa_qf_add(d,gqa_qf_mul(q1,k1));
        d=gqa_qf_add(d,gqa_qf_mul(q2,k2));
        d=gqa_qf_add(d,gqa_qf_mul(q3,k3));
        const HVX_Vector sf=Q6_Vsf_equals_Vqf32(hv_qf_horiz_sum(d));
        const int32_t bits=Q6_R_vextract_VR(sf,0);
        __builtin_memcpy(&sc[p],&bits,4);
    }
}
static __attribute__((noinline)) void apx_gqa_p2_1(float *out,const uint16_t *vp,
    unsigned stride,unsigned visible,const float *sc,float inv) {
    const HVX_Vector zero=Q6_V_vzero();
    const HVX_Vector ones=Q6_V_vsplat_R(0x3c003c00);
    HVX_Vector a0,a1,a2,a3;
    {
        HVX_Vector v0,v1,v2,v3;
        gqa_hf_to_qf_pair(loadu128(vp),ones,&v0,&v1);
        gqa_hf_to_qf_pair(loadu128(vp+64),ones,&v2,&v3);
        const HVX_Vector wq=gqa_load_wq(sc,0);
        a0=gqa_qf_mul(wq,v0); a1=gqa_qf_mul(wq,v1);
        a2=gqa_qf_mul(wq,v2); a3=gqa_qf_mul(wq,v3);
    }
    for (unsigned p=1;p<visible;p++) {
        const uint16_t *row=vp+(size_t)p*stride;
        HVX_Vector v0,v1,v2,v3;
        gqa_hf_to_qf_pair(loadu128(row),ones,&v0,&v1);
        gqa_hf_to_qf_pair(loadu128(row+64),ones,&v2,&v3);
        const HVX_Vector wq=gqa_load_wq(sc,p);
        a0=gqa_qf_add(a0,gqa_qf_mul(wq,v0)); a1=gqa_qf_add(a1,gqa_qf_mul(wq,v1));
        a2=gqa_qf_add(a2,gqa_qf_mul(wq,v2)); a3=gqa_qf_add(a3,gqa_qf_mul(wq,v3));
    }
    int32_t ib; __builtin_memcpy(&ib,&inv,4);
    const HVX_Vector invq=gqa_sf_to_qf(Q6_V_vsplat_R((int)ib),zero);
    gqa_store4(out,a0,a1,a2,a3,invq);
}
static void apx_gqa_tile2(float *out,const float *q,const uint16_t *kp,const uint16_t *vp,
                          unsigned stride,unsigned visible,float *scratch) {
    const unsigned sp=(visible+31u)&~31u;
    float *sc0=scratch,*sc1=scratch+sp;
    apx_gqa_p1_2(q,kp,stride,visible,sc0,sc1);
    const float inv0=gqa_softmax_q(sc0,visible,sp);
    const float inv1=gqa_softmax_q(sc1,visible,sp);
    apx_gqa_p2_2(out,vp,stride,visible,sc0,sc1,inv0,inv1);
}
static void apx_gqa_tile1(float *out,const float *q,const uint16_t *kp,const uint16_t *vp,
                          unsigned stride,unsigned visible,float *scratch) {
    const unsigned sp=(visible+31u)&~31u;
    apx_gqa_p1_1(q,kp,stride,visible,scratch);
    const float inv=gqa_softmax_q(scratch,visible,sp);
    apx_gqa_p2_1(out,vp,stride,visible,scratch,inv);
}
static __attribute__((noinline)) void gqa_softmax_q_raw(float *sc,unsigned visible,unsigned stride,
                                                        float *out_max,float *out_sum) {
    const float neg_big=-1.0e30f;
    for (unsigned p=visible;p<stride;p++) sc[p]=neg_big;
    const HVX_Vector zero=Q6_V_vzero();
    const float mx=gqa_vec_hmax(sc,stride);
    *out_max=mx;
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
        const HVX_Vector s=loadv_aligned(sc+off);
        const HVX_Vector d=Q6_Vsf_vfmax_VsfVsf(
            hv_sf_mul(hv_sf_sub(s,max_sf),scale_sf),neg80_sf);
        const HVX_Vector y=hv_sf_mul(d,log2e_sf);
        const HVX_Vector z=hv_sf_add(y,magic_sf);
        const HVX_Vector nf=hv_sf_sub(z,magic_sf);
        HVX_Vector r=hv_sf_sub(d,hv_sf_mul(nf,hi_sf));
        r=hv_sf_sub(r,hv_sf_mul(nf,lo_sf));
        const HVX_Vector p=hv_exp_poly_sf(r);
        const u32v sb=(vu(z)+vu(bias127))<<23;
        const HVX_Vector w_sf=hv_sf_mul(p,hv_from_u32v(sb));
        const HVX_Vector w_q=hv_sf_to_qf(w_sf,zero);
        sum_q=hv_qf_add(sum_q,w_q);
        __builtin_memcpy(__builtin_assume_aligned(sc+off,128),&w_q,128);
    }
    const HVX_Vector sum_sf=Q6_Vsf_equals_Vqf32(hv_qf_horiz_sum(sum_q));
    *out_sum=gqa_sf_lane0(sum_sf);
}
static inline float gqa_chunk_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >= 0.0f) return 1.0f;
    const float y = x * 1.4426950408889634f;
    const float magic = 12582912.0f;
    const float z = y + magic;
    const float nf = z - magic;
    float r = x - nf * 0.693145751953125f;
    r = r - nf * 1.428606765330187e-6f;
    float p = 0x1.6c16c2p-10f;
    p = p * r + 0x1.111112p-7f;
    p = p * r + 0x1.555556p-5f;
    p = p * r + 0x1.555556p-3f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    uint32_t zb; __builtin_memcpy(&zb, &z, 4);
    uint32_t sb = (zb + 127u) << 23;
    float s; __builtin_memcpy(&s, &sb, 4);
    return p * s;
}
static void apx_gqa_tile2_chunked(float *out,const float *q,const uint16_t *kp,const uint16_t *vp,
                                  unsigned stride,unsigned visible,float *scratch) {
    const float scale = 1.0f / sqrtf(128.0f);
    float *sc0 = scratch, *sc1 = scratch + 512u;
    _Alignas(128) float acc[2][128], cur[2][128];
    float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;
    for (unsigned off = 0; off < visible; off += 512u) {
        const unsigned clen = (visible - off > 512u) ? 512u : (visible - off);
        const unsigned csp = (clen + 31u) & ~31u;
        const uint16_t *kcp = kp + (size_t)off * stride;
        const uint16_t *vcp = vp + (size_t)off * stride;
        apx_gqa_p1_2(q, kcp, stride, clen, sc0, sc1);
        float cm0, cm1, cs0, cs1;
        gqa_softmax_q_raw(sc0, clen, csp, &cm0, &cs0);
        gqa_softmax_q_raw(sc1, clen, csp, &cm1, &cs1);
        if (off == 0u) {
            apx_gqa_p2_2(&acc[0][0], vcp, stride, clen, sc0, sc1, 1.0f, 1.0f);
            m0 = cm0; l0 = cs0; m1 = cm1; l1 = cs1;
        } else {
            apx_gqa_p2_2(&cur[0][0], vcp, stride, clen, sc0, sc1, 1.0f, 1.0f);
            const float nm0 = m0 > cm0 ? m0 : cm0;
            const float a0 = gqa_chunk_expf((m0 - nm0) * scale);
            const float b0 = gqa_chunk_expf((cm0 - nm0) * scale);
            m0 = nm0; l0 = a0 * l0 + b0 * cs0;
            const float nm1 = m1 > cm1 ? m1 : cm1;
            const float a1 = gqa_chunk_expf((m1 - nm1) * scale);
            const float b1 = gqa_chunk_expf((cm1 - nm1) * scale);
            m1 = nm1; l1 = a1 * l1 + b1 * cs1;
            for (unsigned c = 0; c < 128u; ++c) {
                acc[0][c] = a0 * acc[0][c] + b0 * cur[0][c];
                acc[1][c] = a1 * acc[1][c] + b1 * cur[1][c];
            }
        }
    }
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    for (unsigned c = 0; c < 128u; ++c) {
        out[c] = acc[0][c] * inv0;
        out[128u + c] = acc[1][c] * inv1;
    }
}
static void apx_gqa_tile1_chunked(float *out,const float *q,const uint16_t *kp,const uint16_t *vp,
                                  unsigned stride,unsigned visible,float *scratch) {
    const float scale = 1.0f / sqrtf(128.0f);
    _Alignas(128) float acc[128], cur[128];
    float m0 = -1.0e30f, l0 = 0.0f;
    for (unsigned off = 0; off < visible; off += 512u) {
        const unsigned clen = (visible - off > 512u) ? 512u : (visible - off);
        const unsigned csp = (clen + 31u) & ~31u;
        const uint16_t *kcp = kp + (size_t)off * stride;
        const uint16_t *vcp = vp + (size_t)off * stride;
        apx_gqa_p1_1(q, kcp, stride, clen, scratch);
        float cm0, cs0;
        gqa_softmax_q_raw(scratch, clen, csp, &cm0, &cs0);
        if (off == 0u) {
            apx_gqa_p2_1(acc, vcp, stride, clen, scratch, 1.0f);
            m0 = cm0; l0 = cs0;
        } else {
            apx_gqa_p2_1(cur, vcp, stride, clen, scratch, 1.0f);
            const float nm0 = m0 > cm0 ? m0 : cm0;
            const float a0 = gqa_chunk_expf((m0 - nm0) * scale);
            const float b0 = gqa_chunk_expf((cm0 - nm0) * scale);
            m0 = nm0; l0 = a0 * l0 + b0 * cs0;
            for (unsigned c = 0; c < 128u; ++c) acc[c] = a0 * acc[c] + b0 * cur[c];
        }
    }
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    for (unsigned c = 0; c < 128u; ++c) out[c] = acc[c] * inv0;
}
static void apx_gqa_hvx_all(float *out,const float *q,const uint16_t *k,const uint16_t *v,
                            float *scratch,unsigned hq,unsigned hk,unsigned d,unsigned visible) {
    const unsigned group=hq/hk, stride=hk*d;
    const int chunked = visible > 1024u;
    for (unsigned kv=0;kv<hk;kv++) {
        const uint16_t *kp=k+kv*d, *vp=v+kv*d;
        unsigned t=0;
        for (;t+2<=group;t+=2) {
            const unsigned h=kv*group+t;
            if (chunked)
                apx_gqa_tile2_chunked(out+(size_t)h*d,q+(size_t)h*d,kp,vp,stride,visible,scratch);
            else
                apx_gqa_tile2(out+(size_t)h*d,q+(size_t)h*d,kp,vp,stride,visible,scratch);
        }
        for (;t<group;t++) {
            const unsigned h=kv*group+t;
            if (chunked)
                apx_gqa_tile1_chunked(out+(size_t)h*d,q+(size_t)h*d,kp,vp,stride,visible,scratch);
            else
                apx_gqa_tile1(out+(size_t)h*d,q+(size_t)h*d,kp,vp,stride,visible,scratch);
        }
    }
}
static void apx_gqa_hvx(float *out,const float *q,const uint16_t *k,const uint16_t *v,
                        float *scores,unsigned hq,unsigned hk,unsigned d,unsigned visible) {
    if (visible<=128u) {
        _Alignas(128) float local[256];
        apx_gqa_hvx_all(out,q,k,v,local,hq,hk,d,visible);
    } else {
        apx_gqa_hvx_all(out,q,k,v,scores,hq,hk,d,visible);
    }
}
__attribute__((visibility("hidden")))
void apx_gqa_lane_decode(float *out,const float *q,const uint16_t *k,const uint16_t *v,
                         float *scratch,unsigned hq,unsigned hk,unsigned d,unsigned visible,
                         unsigned lane,unsigned lanes) {
    if (!(d==128u && visible && hk && hq%hk==0)) {
        if (lane==0) apx_gqa(out,q,k,v,scratch,hq,hk,d,visible);
        return;
    }
    const unsigned group=hq/hk, stride=hk*d;
    const int chunked = visible > 1024u;
    unsigned tile=0;
    for (unsigned kv=0;kv<hk;kv++) {
        const uint16_t *kp=k+kv*d, *vp=v+kv*d;
        const unsigned base=kv*group;
        unsigned t=0;
        for (;t+2<=group;t+=2) {
            if ((tile++ % lanes)==lane) {
                const unsigned h=base+t;
                if (chunked)
                    apx_gqa_tile2_chunked(out+(size_t)h*d,q+(size_t)h*d,kp,vp,stride,visible,scratch);
                else
                    apx_gqa_tile2(out+(size_t)h*d,q+(size_t)h*d,kp,vp,stride,visible,scratch);
            }
        }
        for (;t<group;t++) {
            if ((tile++ % lanes)==lane) {
                const unsigned h=base+t;
                if (chunked)
                    apx_gqa_tile1_chunked(out+(size_t)h*d,q+(size_t)h*d,kp,vp,stride,visible,scratch);
                else
                    apx_gqa_tile1(out+(size_t)h*d,q+(size_t)h*d,kp,vp,stride,visible,scratch);
            }
        }
    }
}
__attribute__((visibility("hidden")))
void apx_gqa_lane_batch(float *out,const float *q,const uint16_t *k,const uint16_t *v,
                        float *scratch,unsigned hq,unsigned hk,unsigned d,unsigned pos0,
                        unsigned tokens,unsigned x_stride,unsigned out_stride,
                        unsigned lane,unsigned lanes) {
    if (!(d==128u && hk && hq%hk==0)) {
        if (lane==0)
            for (unsigned t=0;t<tokens;t++)
                apx_gqa(out+(size_t)t*out_stride,q+(size_t)t*x_stride,k,v,scratch,
                        hq,hk,d,pos0+t+1);
        return;
    }
    for (unsigned pair=0;pair*2u<tokens;pair++) {
        if ((pair % lanes)!=lane) continue;
        const unsigned t0=pair, t1=tokens-1-pair;
        if (t1!=t0) {
            const unsigned vis1=pos0+t1+1;
            apx_gqa_hvx_all(out+(size_t)t1*out_stride,q+(size_t)t1*x_stride,k,v,
                            scratch,hq,hk,d,vis1);
        }
        const unsigned vis0=pos0+t0+1;
        apx_gqa_hvx_all(out+(size_t)t0*out_stride,q+(size_t)t0*x_stride,k,v,
                        scratch,hq,hk,d,vis0);
    }
}
/* Position-vectorized batch GQA (d=128, even query-head group):
 *  - prepass transposes K into 32-position word blocks, pairs V rows into
 *    even/odd dimension vectors, and converts Q to fp16 pairs in VTCM;
 *  - pass 1 accumulates 32-position scores per head pair with sf32 vdmpyacc;
 *  - softmax runs on sf32 vectors and stores normalized-half weights paired
 *    by (position k, position k+32) for pass 2;
 *  - pass 2 accumulates weighted V over position pairs with four sf32
 *    even/odd dimension accumulators per head, then reintroduces and stores. */
static inline HVX_Vector gqa_bv_load(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v,__builtin_assume_aligned(p,128),128);
    return v;
}
static inline void gqa_bv_store(void *p,HVX_Vector v) {
    __builtin_memcpy(__builtin_assume_aligned(p,128),&v,128);
}
static inline HVX_Vector gqa_bv_splatf(float f) {
    int32_t bits; __builtin_memcpy(&bits,&f,4);
    return Q6_V_vsplat_R((int)bits);
}
static _Alignas(128) const int32_t gqa_bv_lane_id[32] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
static void gqa_bv_tr32(HVX_Vector v[32]) {
    HVX_Vector t[32];
#define GQA_BV_TR32_STAGE(D) do { \
        for (unsigned g=0;g<32u;g+=2u*(D)) { \
            for (unsigned i=0;i<(D);i++) { \
                const HVX_VectorPair pr=Q6_W_vdeal_VVR(v[g+i+(D)],v[g+i],4u*(D)); \
                t[g+i]=Q6_V_lo_W(pr); \
                t[g+i+(D)]=Q6_V_hi_W(pr); \
            } \
        } \
        for (unsigned i=0;i<32u;i++) v[i]=t[i]; \
    } while(0)
    GQA_BV_TR32_STAGE(16u);
    GQA_BV_TR32_STAGE(8u);
    GQA_BV_TR32_STAGE(4u);
    GQA_BV_TR32_STAGE(2u);
    GQA_BV_TR32_STAGE(1u);
#undef GQA_BV_TR32_STAGE
}
__attribute__((visibility("hidden")))
int apx_gqa_batch_geom(unsigned hq,unsigned hk,unsigned d,unsigned pos0,
                       unsigned tokens,struct apx_gqa_batch_geom *g) {
    if (!g||d!=128u||!hk||!hq||hq%hk) return 1;
    const unsigned group=hq/hk;
    if (!group||(group&1u)) return 1;
    if (tokens<2u||tokens>64u) return 1;
    const unsigned maxvis=pos0+tokens;
    if (!maxvis||maxvis>512u) return 1;
    const unsigned nblk=(maxvis+31u)/32u;
    const unsigned nsuper=(maxvis+63u)/64u;
    const size_t vk_bytes=(size_t)hk*nblk*64u*128u;
    const size_t vp_bytes=(size_t)hk*nsuper*32u*4u*128u;
    const size_t qh_bytes=(size_t)tokens*hq*256u;
    const size_t bytes=vk_bytes+vp_bytes+qh_bytes;
    if (bytes>2u*1024u*1024u) return 1;
    const unsigned wstride=nsuper*64u;
    if ((size_t)4u*wstride>4096u) return 1;
    g->maxvis=maxvis;
    g->nblk=nblk; g->nsuper=nsuper; g->wstride=wstride;
    g->k_units=hk*nblk;
    g->v_units=hk*nsuper;
    g->q_units=tokens;
    g->prep_units=g->k_units+g->v_units+g->q_units;
    g->per_token=hk*(group/2u);
    g->tasks=tokens*g->per_token;
    g->off_vk=0;
    g->off_vp=(vk_bytes+127u)&~(size_t)127u;
    g->off_qh=(g->off_vp+vp_bytes+127u)&~(size_t)127u;
    g->bytes=g->off_qh+qh_bytes;
    return 0;
}
static void gqa_bv_prep_k(uint8_t *vt,const uint16_t *k,unsigned hk,unsigned maxvis,
                          unsigned nblk,size_t off_vk,unsigned unit) {
    const unsigned kv_stride=hk*128u;
    const unsigned kh=unit/nblk, b=unit%nblk;
    const uint8_t *kb=(const uint8_t *)(k+(size_t)kh*128u);
    const unsigned p0=b*32u;
    HVX_Vector v[32];
    for (unsigned half=0;half<2u;half++) {
        for (unsigned r=0;r<32u;r++) {
            const unsigned p=p0+r;
            v[r]=(p<maxvis)?gqa_bv_load(kb+(size_t)p*kv_stride*2u+(size_t)half*128u)
                            :Q6_V_vzero();
        }
        gqa_bv_tr32(v);
        uint8_t *dst=vt+off_vk+((size_t)kh*nblk+b)*8192u+(size_t)half*32u*128u;
        for (unsigned j=0;j<32u;j++) gqa_bv_store(dst+(size_t)j*128u,v[j]);
    }
}
static void gqa_bv_prep_v(uint8_t *vt,const uint16_t *v,unsigned hk,unsigned maxvis,
                          unsigned nsuper,size_t off_vp,unsigned unit) {
    const unsigned kv_stride=hk*128u;
    const unsigned kh=unit/nsuper, s=unit%nsuper;
    const uint8_t *vb=(const uint8_t *)(v+(size_t)kh*128u);
    uint8_t *dst=vt+off_vp+((size_t)kh*nsuper+s)*16384u;
    const unsigned p0=s*64u, p1=p0+64u;
    const unsigned pend=p1<maxvis?p1:maxvis;
    for (unsigned p=p0;p<pend;p++) {
        const uint8_t *r=vb+(size_t)p*kv_stride*2u;
        gqa_bv_store(dst+(size_t)(p-p0)*256u,gqa_bv_load(r));
        gqa_bv_store(dst+(size_t)(p-p0)*256u+128u,gqa_bv_load(r+128u));
    }
}
static void gqa_bv_prep_q(uint8_t *vt,const float *q,unsigned hq,unsigned x_stride,
                          size_t off_qh,unsigned tok) {
    const float *qt=q+(size_t)tok*x_stride;
    uint8_t *dst=vt+off_qh+(size_t)tok*hq*256u;
    for (unsigned h=0;h<hq;h++) {
        const float *qp=qt+(size_t)h*128u;
        HVX_Vector e,o;
        gqa_deint_pair(gqa_bv_load(qp),gqa_bv_load(qp+32u),&e,&o);
        gqa_bv_store(dst+(size_t)h*256u,Q6_Vhf_vcvt_VsfVsf(e,o));
        gqa_deint_pair(gqa_bv_load(qp+64u),gqa_bv_load(qp+96u),&e,&o);
        gqa_bv_store(dst+(size_t)h*256u+128u,Q6_Vhf_vcvt_VsfVsf(e,o));
    }
}
__attribute__((visibility("hidden")))
void apx_gqa_batch_prep_lane(uint8_t *vt,const float *q,const uint16_t *k,
                             const uint16_t *v,unsigned hq,unsigned hk,unsigned d,
                             unsigned pos0,unsigned tokens,unsigned x_stride,
                             unsigned lane,unsigned lanes) {
    struct apx_gqa_batch_geom g;
    if (apx_gqa_batch_geom(hq,hk,d,pos0,tokens,&g)||!lanes) return;
    for (unsigned id=lane;id<g.prep_units;id+=lanes) {
        if (id<g.k_units)
            gqa_bv_prep_k(vt,k,hk,g.maxvis,g.nblk,g.off_vk,id);
        else if (id<g.k_units+g.v_units)
            gqa_bv_prep_v(vt,v,hk,g.maxvis,g.nsuper,g.off_vp,id-g.k_units);
        else {
            const unsigned tok=id-g.k_units-g.v_units;
            if (tok<tokens) gqa_bv_prep_q(vt,q,hq,x_stride,g.off_qh,tok);
        }
    }
}
#define GQA_BV_P1_CASE(R) do { \
        HVX_Vector a0[(R)],a1[(R)]; \
        for (unsigned r=0;r<(R);r++) { a0[r]=Q6_V_vzero(); a1[r]=Q6_V_vzero(); } \
        const uint8_t *vr=vk_kh+(size_t)b*8192u; \
        _Pragma("clang loop unroll(disable)") \
        for (unsigned j=0;j<64u;j++) { \
            const HVX_Vector s0=Q6_V_vsplat_R((int)qw0[j]); \
            const HVX_Vector s1=Q6_V_vsplat_R((int)qw1[j]); \
            for (unsigned r=0;r<(R);r++) { \
                const HVX_Vector k=gqa_bv_load(vr+(size_t)r*8192u+(size_t)j*128u); \
                const HVX_VectorPair p0=Q6_Wqf32_vmpy_VhfVhf(k,s0); \
                const HVX_VectorPair p1=Q6_Wqf32_vmpy_VhfVhf(k,s1); \
                const HVX_Vector q0=Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0),Q6_V_hi_W(p0)); \
                const HVX_Vector q1=Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1),Q6_V_hi_W(p1)); \
                a0[r]=Q6_Vqf32_vadd_Vqf32Vqf32(a0[r],q0); \
                a1[r]=Q6_Vqf32_vadd_Vqf32Vqf32(a1[r],q1); \
            } \
        } \
        for (unsigned r=0;r<(R);r++) { \
            storev_aligned(sc0+(size_t)(b+r)*32u,Q6_Vsf_equals_Vqf32(a0[r])); \
            storev_aligned(sc1+(size_t)(b+r)*32u,Q6_Vsf_equals_Vqf32(a1[r])); \
        } \
    } while(0)
static __attribute__((noinline)) void gqa_bv_p1_pair(const uint8_t *vk_kh,
                           const uint8_t *qh0,const uint8_t *qh1,
                           unsigned nb,float *sc0,float *sc1) {
    const uint32_t *qw0=(const uint32_t *)qh0;
    const uint32_t *qw1=(const uint32_t *)qh1;
    unsigned b=0;
    for (;b+4u<=nb;b+=4u) GQA_BV_P1_CASE(4u);
    const unsigned rem=nb-b;
    if (rem==3u) GQA_BV_P1_CASE(3u);
    else if (rem==2u) GQA_BV_P1_CASE(2u);
    else if (rem==1u) GQA_BV_P1_CASE(1u);
}
static __attribute__((noinline)) float gqa_bv_softmax(float *sc,unsigned visible,
                                                      unsigned nb,uint32_t *wh) {
    const HVX_Vector negbig=gqa_bv_splatf(-1.0e30f);
    const HVX_Vector lanev=gqa_bv_load(gqa_bv_lane_id);
    HVX_Vector mx=negbig;
    for (unsigned b=0;b<nb;b++) {
        HVX_Vector s=loadv_aligned(sc+(size_t)b*32u);
        if (b+1u==nb) {
            const unsigned lim=visible-b*32u;
            if (lim<32u) {
                const HVX_Vector limv=Q6_V_vsplat_R((int)lim);
                const HVX_VectorPred keep=Q6_Q_vcmp_gt_VwVw(limv,lanev);
                s=Q6_V_vmux_QVV(keep,s,negbig);
            }
        }
        storev_aligned(sc+(size_t)b*32u,s);
        mx=Q6_Vsf_vfmax_VsfVsf(mx,s);
    }
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,64));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,32));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,16));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,8));
    mx=Q6_Vsf_vfmax_VsfVsf(mx,Q6_V_vror_VR(mx,4));
    const int32_t mxbits=Q6_R_vextract_VR(mx,0);
    const HVX_Vector max_sf=Q6_V_vsplat_R((int)mxbits);
    const HVX_Vector scale_sf=gqa_bv_splatf(1.0f/sqrtf(128.0f));
    const HVX_Vector log2e_sf=Q6_V_vsplat_R((int)0x3fb8aa3bu);
    const HVX_Vector magic_sf=Q6_V_vsplat_R((int)0x4b400000u);
    const HVX_Vector hi_sf=Q6_V_vsplat_R((int)0x3f317200u);
    const HVX_Vector lo_sf=Q6_V_vsplat_R((int)0x35bfbe8eu);
    const HVX_Vector neg80_sf=Q6_V_vsplat_R((int)0xC2A00000u);
    const HVX_Vector bias127=Q6_V_vsplat_R(127);
    HVX_Vector sum=Q6_V_vzero();
    for (unsigned b=0;b<nb;b++) {
        const HVX_Vector s=loadv_aligned(sc+(size_t)b*32u);
        const HVX_Vector d=Q6_Vsf_vfmax_VsfVsf(
            hv_sf_mul(hv_sf_sub(s,max_sf),scale_sf),neg80_sf);
        const HVX_Vector y=hv_sf_mul(d,log2e_sf);
        const HVX_Vector z=hv_sf_add(y,magic_sf);
        const HVX_Vector nf=hv_sf_sub(z,magic_sf);
        HVX_Vector r=hv_sf_sub(d,hv_sf_mul(nf,hi_sf));
        r=hv_sf_sub(r,hv_sf_mul(nf,lo_sf));
        const HVX_Vector p=hv_exp_poly_sf(r);
        const u32v sb=(vu(z)+vu(bias127))<<23;
        const HVX_Vector w=hv_sf_mul(p,hv_from_u32v(sb));
        storev_aligned(sc+(size_t)b*32u,w);
        sum=hv_sf_add(sum,w);
    }
    sum=hv_sf_add(sum,Q6_V_vror_VR(sum,64));
    sum=hv_sf_add(sum,Q6_V_vror_VR(sum,32));
    sum=hv_sf_add(sum,Q6_V_vror_VR(sum,16));
    sum=hv_sf_add(sum,Q6_V_vror_VR(sum,8));
    sum=hv_sf_add(sum,Q6_V_vror_VR(sum,4));
    for (unsigned b=0;b<nb;b++) {
        const HVX_Vector wb=loadv_aligned(sc+(size_t)b*32u);
        gqa_bv_store(wh+(size_t)b*32u,Q6_Vhf_vcvt_VsfVsf(wb,wb));
    }
    return 1.0f/gqa_sf_lane0(sum);
}
/* Register-resident softmax for up to four position blocks, both query heads
 * of a pair at once. Same float arithmetic per head as gqa_bv_softmax, but
 * the score blocks are not written back/reloaded through VTCM and the weight
 * conversion happens in the exp loop. */
static __attribute__((noinline)) void gqa_bv_softmax_pair(
        const float *sc0,const float *sc1,unsigned visible,unsigned nb,
        uint32_t *wh0,uint32_t *wh1,float *inv0,float *inv1) {
    const HVX_Vector negbig=gqa_bv_splatf(-1.0e30f);
    const HVX_Vector lanev=gqa_bv_load(gqa_bv_lane_id);
    HVX_Vector s0[4],s1[4];
    for (unsigned b=0;b<nb;b++) {
        s0[b]=loadv_aligned(sc0+(size_t)b*32u);
        s1[b]=loadv_aligned(sc1+(size_t)b*32u);
    }
    {
        const unsigned lim=visible-(nb-1u)*32u;
        if (lim<32u) {
            const HVX_Vector limv=Q6_V_vsplat_R((int)lim);
            const HVX_VectorPred keep=Q6_Q_vcmp_gt_VwVw(limv,lanev);
            s0[nb-1u]=Q6_V_vmux_QVV(keep,s0[nb-1u],negbig);
            s1[nb-1u]=Q6_V_vmux_QVV(keep,s1[nb-1u],negbig);
        }
    }
    HVX_Vector mx0=negbig,mx1=negbig;
    for (unsigned b=0;b<nb;b++) {
        mx0=Q6_Vsf_vfmax_VsfVsf(mx0,s0[b]);
        mx1=Q6_Vsf_vfmax_VsfVsf(mx1,s1[b]);
    }
    mx0=Q6_Vsf_vfmax_VsfVsf(mx0,Q6_V_vror_VR(mx0,64));
    mx0=Q6_Vsf_vfmax_VsfVsf(mx0,Q6_V_vror_VR(mx0,32));
    mx0=Q6_Vsf_vfmax_VsfVsf(mx0,Q6_V_vror_VR(mx0,16));
    mx0=Q6_Vsf_vfmax_VsfVsf(mx0,Q6_V_vror_VR(mx0,8));
    mx0=Q6_Vsf_vfmax_VsfVsf(mx0,Q6_V_vror_VR(mx0,4));
    mx1=Q6_Vsf_vfmax_VsfVsf(mx1,Q6_V_vror_VR(mx1,64));
    mx1=Q6_Vsf_vfmax_VsfVsf(mx1,Q6_V_vror_VR(mx1,32));
    mx1=Q6_Vsf_vfmax_VsfVsf(mx1,Q6_V_vror_VR(mx1,16));
    mx1=Q6_Vsf_vfmax_VsfVsf(mx1,Q6_V_vror_VR(mx1,8));
    mx1=Q6_Vsf_vfmax_VsfVsf(mx1,Q6_V_vror_VR(mx1,4));
    const HVX_Vector max0_sf=Q6_V_vsplat_R(Q6_R_vextract_VR(mx0,0));
    const HVX_Vector max1_sf=Q6_V_vsplat_R(Q6_R_vextract_VR(mx1,0));
    const HVX_Vector scale_sf=gqa_bv_splatf(1.0f/sqrtf(128.0f));
    const HVX_Vector log2e_sf=Q6_V_vsplat_R((int)0x3fb8aa3bu);
    const HVX_Vector magic_sf=Q6_V_vsplat_R((int)0x4b400000u);
    const HVX_Vector hi_sf=Q6_V_vsplat_R((int)0x3f317200u);
    const HVX_Vector lo_sf=Q6_V_vsplat_R((int)0x35bfbe8eu);
    const HVX_Vector neg80_sf=Q6_V_vsplat_R((int)0xC2A00000u);
    const HVX_Vector bias127=Q6_V_vsplat_R(127);
    HVX_Vector sum0=Q6_V_vzero(),sum1=Q6_V_vzero();
#define GQA_BV_EXP_BLOCK(S,MAX,SUM,WH,B) do { \
        const HVX_Vector d=Q6_Vsf_vfmax_VsfVsf( \
            hv_sf_mul(hv_sf_sub((S),MAX),scale_sf),neg80_sf); \
        const HVX_Vector y=hv_sf_mul(d,log2e_sf); \
        const HVX_Vector z=hv_sf_add(y,magic_sf); \
        const HVX_Vector nf=hv_sf_sub(z,magic_sf); \
        HVX_Vector r=hv_sf_sub(d,hv_sf_mul(nf,hi_sf)); \
        r=hv_sf_sub(r,hv_sf_mul(nf,lo_sf)); \
        const HVX_Vector p=hv_exp_poly_sf(r); \
        const u32v sb=(vu(z)+vu(bias127))<<23; \
        const HVX_Vector w=hv_sf_mul(p,hv_from_u32v(sb)); \
        gqa_bv_store((WH)+(size_t)(B)*32u,Q6_Vhf_vcvt_VsfVsf(w,w)); \
        (SUM)=hv_sf_add((SUM),w); \
    } while(0)
    for (unsigned b=0;b<nb;b++) GQA_BV_EXP_BLOCK(s0[b],max0_sf,sum0,wh0,b);
    for (unsigned b=0;b<nb;b++) GQA_BV_EXP_BLOCK(s1[b],max1_sf,sum1,wh1,b);
#undef GQA_BV_EXP_BLOCK
    sum0=hv_sf_add(sum0,Q6_V_vror_VR(sum0,64));
    sum0=hv_sf_add(sum0,Q6_V_vror_VR(sum0,32));
    sum0=hv_sf_add(sum0,Q6_V_vror_VR(sum0,16));
    sum0=hv_sf_add(sum0,Q6_V_vror_VR(sum0,8));
    sum0=hv_sf_add(sum0,Q6_V_vror_VR(sum0,4));
    sum1=hv_sf_add(sum1,Q6_V_vror_VR(sum1,64));
    sum1=hv_sf_add(sum1,Q6_V_vror_VR(sum1,32));
    sum1=hv_sf_add(sum1,Q6_V_vror_VR(sum1,16));
    sum1=hv_sf_add(sum1,Q6_V_vror_VR(sum1,8));
    sum1=hv_sf_add(sum1,Q6_V_vror_VR(sum1,4));
    *inv0=1.0f/gqa_sf_lane0(sum0);
    *inv1=1.0f/gqa_sf_lane0(sum1);
}
static __attribute__((noinline)) void gqa_bv_p2_pair(float *out_t,const uint8_t *vp_kh,
                           const uint32_t *wh0,const uint32_t *wh1,unsigned visible,
                           unsigned h0,float inv0,float inv1) {
    HVX_Vector l00=Q6_V_vzero(),h00=Q6_V_vzero();
    HVX_Vector l01=Q6_V_vzero(),h01=Q6_V_vzero();
    HVX_Vector l10=Q6_V_vzero(),h10=Q6_V_vzero();
    HVX_Vector l11=Q6_V_vzero(),h11=Q6_V_vzero();
    const uint8_t *pk=vp_kh;
    const uint32_t *w0=wh0, *w1=wh1;
    for (unsigned p=0;p<visible;p++,pk+=256u,w0++,w1++) {
        const HVX_Vector su0=Q6_V_vsplat_R((int)*w0);
        const HVX_Vector su1=Q6_V_vsplat_R((int)*w1);
        const HVX_Vector v0=gqa_bv_load(pk);
        const HVX_Vector v1=gqa_bv_load(pk+128u);
        const HVX_VectorPair q00=Q6_Wqf32_vmpy_VhfVhf(v0,su0);
        const HVX_VectorPair q10=Q6_Wqf32_vmpy_VhfVhf(v0,su1);
        l00=Q6_Vqf32_vadd_Vqf32Vqf32(l00,Q6_V_lo_W(q00));
        h00=Q6_Vqf32_vadd_Vqf32Vqf32(h00,Q6_V_hi_W(q00));
        l10=Q6_Vqf32_vadd_Vqf32Vqf32(l10,Q6_V_lo_W(q10));
        h10=Q6_Vqf32_vadd_Vqf32Vqf32(h10,Q6_V_hi_W(q10));
        const HVX_VectorPair q01=Q6_Wqf32_vmpy_VhfVhf(v1,su0);
        const HVX_VectorPair q11=Q6_Wqf32_vmpy_VhfVhf(v1,su1);
        l01=Q6_Vqf32_vadd_Vqf32Vqf32(l01,Q6_V_lo_W(q01));
        h01=Q6_Vqf32_vadd_Vqf32Vqf32(h01,Q6_V_hi_W(q01));
        l11=Q6_Vqf32_vadd_Vqf32Vqf32(l11,Q6_V_lo_W(q11));
        h11=Q6_Vqf32_vadd_Vqf32Vqf32(h11,Q6_V_hi_W(q11));
    }
    const HVX_Vector zero=Q6_V_vzero();
    const HVX_Vector iv0=Q6_Vqf32_vadd_VsfVsf(gqa_bv_splatf(inv0),zero);
    const HVX_Vector iv1=Q6_Vqf32_vadd_VsfVsf(gqa_bv_splatf(inv1),zero);
    float *o0=out_t+(size_t)h0*128u;
    float *o1=o0+128u;
    HVX_Vector r0,r1;
    HVX_Vector s;
    s=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(l00,iv0));
    HVX_Vector s1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(h00,iv0));
    gqa_reint_pair(s,s1,&r0,&r1);
    storev_aligned(o0,r0); storev_aligned(o0+32u,r1);
    s=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(l01,iv0));
    s1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(h01,iv0));
    gqa_reint_pair(s,s1,&r0,&r1);
    storev_aligned(o0+64u,r0); storev_aligned(o0+96u,r1);
    s=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(l10,iv1));
    s1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(h10,iv1));
    gqa_reint_pair(s,s1,&r0,&r1);
    storev_aligned(o1,r0); storev_aligned(o1+32u,r1);
    s=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(l11,iv1));
    s1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(h11,iv1));
    gqa_reint_pair(s,s1,&r0,&r1);
    storev_aligned(o1+64u,r0); storev_aligned(o1+96u,r1);
}
__attribute__((visibility("hidden")))
void apx_gqa_batch_comp_lane(const uint8_t *vt,float *out,float *scratch,
                             const float *q,const uint16_t *k,const uint16_t *v,
                             unsigned hq,unsigned hk,unsigned d,unsigned pos0,
                             unsigned tokens,unsigned x_stride,unsigned out_stride,
                             unsigned lane,unsigned lanes) {
    struct apx_gqa_batch_geom g;
    if (apx_gqa_batch_geom(hq,hk,d,pos0,tokens,&g)||!lanes) return;
    const unsigned group=hq/hk;
    const unsigned pairs=group/2u;
    const unsigned per_token=hk*pairs;
    const uint8_t *vk_base=vt+g.off_vk;
    const uint8_t *vp_base=vt+g.off_vp;
    const uint8_t *qh_base=vt+g.off_qh;
    const unsigned wstride=g.wstride;
    float *sc0=scratch;
    float *sc1=scratch+wstride;
    uint32_t *wh0=(uint32_t *)(scratch+2u*wstride);
    uint32_t *wh1=wh0+wstride;
    const unsigned hstride=hk*128u;
    for (unsigned task=lane;task<g.tasks;task+=lanes) {
        const unsigned t=task/per_token;
        const unsigned rem=task%per_token;
        const unsigned kh=rem/pairs;
        const unsigned pr=rem%pairs;
        const unsigned h0=kh*group+pr*2u;
        const unsigned visible=pos0+t+1u;
        const unsigned nb=(visible+31u)/32u;
        if (nb<=1u) {
            /* Single 32-position block: run the per-token qf32 tile so short
             * and early positions match the non-batched path bitwise. */
            float *out_t=out+(size_t)t*out_stride;
            const float *q_t=q+(size_t)t*x_stride;
            const uint16_t *kp=k+(size_t)kh*128u;
            const uint16_t *vp=v+(size_t)kh*128u;
            /* tile2 covers the whole two-head pair (heads h0 and h0+1). */
            apx_gqa_tile2(out_t+(size_t)h0*128u,q_t+(size_t)h0*128u,kp,vp,
                          hstride,visible,scratch);
            continue;
        }
        const uint8_t *vk_kh=vk_base+(size_t)kh*g.nblk*8192u;
        const uint8_t *vp_kh=vp_base+(size_t)kh*g.nsuper*16384u;
        const uint8_t *qh0=qh_base+(size_t)(t*hq+h0)*256u;
        gqa_bv_p1_pair(vk_kh,qh0,qh0+256u,nb,sc0,sc1);
        float inv0,inv1;
        if (nb<=4u) {
            gqa_bv_softmax_pair(sc0,sc1,visible,nb,wh0,wh1,&inv0,&inv1);
        } else {
            inv0=gqa_bv_softmax(sc0,visible,nb,wh0);
            inv1=gqa_bv_softmax(sc1,visible,nb,wh1);
        }
        gqa_bv_p2_pair(out+(size_t)t*out_stride,vp_kh,wh0,wh1,visible,h0,inv0,inv1);
    }
}
/* Rows with visible<=32 keep the per-token qf32 tile so they match the
 * non-batched path bitwise; called from the HMX GQA path. */
__attribute__((visibility("hidden")))
void apx_gqa_old_pair_lane(float *out,const float *q,const uint16_t *k,
                           const uint16_t *v,float *scratch,unsigned hq,
                           unsigned hk,unsigned pos0,unsigned tokens,
                           unsigned x_stride,unsigned out_stride,
                           unsigned lane,unsigned lanes) {
    if (!(hk && hq%hk==0)) return;
    const unsigned group=hq/hk, pairs=group/2u, per=hk*pairs;
    if (!pairs) return;
    for (unsigned task=lane;task<tokens*per;task+=lanes) {
        const unsigned t=task/per, rem=task%per, kh=rem/pairs, pr=rem%pairs;
        const unsigned visible=pos0+t+1u;
        if (visible>32u) continue;
        const unsigned h0=kh*group+pr*2u;
        apx_gqa_tile2(out+(size_t)t*out_stride+(size_t)h0*128u,
                      q+(size_t)t*x_stride+(size_t)h0*128u,
                      k+(size_t)kh*128u,v+(size_t)kh*128u,
                      hk*128u,visible,scratch);
    }
}
#endif

void apx_rope_kv(float *q,float *k,const float *v,const float *cos,const float *sin,
                 unsigned qh,unsigned kh,unsigned d,uint16_t *kc,uint16_t *vc) {
#if defined(APX_HVX)
    if (d==128u &&
        ((((uintptr_t)q|(uintptr_t)k|(uintptr_t)v|(uintptr_t)cos|(uintptr_t)sin|
           (uintptr_t)kc|(uintptr_t)vc)&127u)==0)) {
        const HVX_Vector zero=Q6_V_vzero();
        for (unsigned chunk=0;chunk<2;chunk++) {
            const HVX_Vector cv=loadv_aligned(cos+chunk*32);
            const HVX_Vector sv=loadv_aligned(sin+chunk*32);
            for (unsigned h=0;h<qh;h++) {
                const unsigned off=h*128u+chunk*64u;
                float *p=q+off;
                HVX_Vector e,o;
                gqa_deint_pair(loadv_aligned(p),loadv_aligned(p+32),&e,&o);
                const HVX_Vector ne=Q6_Vsf_equals_Vqf32(gqa_qf_sub(
                    Q6_Vqf32_vmpy_VsfVsf(e,cv),Q6_Vqf32_vmpy_VsfVsf(o,sv)));
                const HVX_Vector no=Q6_Vsf_equals_Vqf32(gqa_qf_add(
                    Q6_Vqf32_vmpy_VsfVsf(e,sv),Q6_Vqf32_vmpy_VsfVsf(o,cv)));
                HVX_Vector r0,r1;
                gqa_reint_pair(ne,no,&r0,&r1);
                storev_aligned(p,r0); storev_aligned(p+32,r1);
            }
            for (unsigned h=0;h<kh;h++) {
                const unsigned off=h*128u+chunk*64u;
                float *p=k+off;
                HVX_Vector e,o;
                gqa_deint_pair(loadv_aligned(p),loadv_aligned(p+32),&e,&o);
                const HVX_Vector ne=Q6_Vsf_equals_Vqf32(gqa_qf_sub(
                    Q6_Vqf32_vmpy_VsfVsf(e,cv),Q6_Vqf32_vmpy_VsfVsf(o,sv)));
                const HVX_Vector no=Q6_Vsf_equals_Vqf32(gqa_qf_add(
                    Q6_Vqf32_vmpy_VsfVsf(e,sv),Q6_Vqf32_vmpy_VsfVsf(o,cv)));
                HVX_Vector r0,r1;
                gqa_reint_pair(ne,no,&r0,&r1);
                storev_aligned(p,r0); storev_aligned(p+32,r1);
                const HVX_Vector hf=Q6_Vhf_vcvt_VsfVsf(ne,no);
                __builtin_memcpy(kc+off,&hf,128);
            }
        }
        for (unsigned h=0;h<kh;h++) {
            for (unsigned chunk=0;chunk<2;chunk++) {
                const unsigned off=h*128u+chunk*64u;
                const float *p=v+off;
                HVX_Vector e,o;
                gqa_deint_pair(loadv_aligned(p),loadv_aligned(p+32),&e,&o);
                const HVX_Vector hf=Q6_Vhf_vcvt_VsfVsf(e,o);
                __builtin_memcpy(vc+off,&hf,128);
            }
        }
        (void)zero;
        return;
    }
#endif
    apx_rope(q,cos,sin,qh,d);
    apx_rope(k,cos,sin,kh,d);
    const unsigned n=kh*d;
    for (unsigned i=0;i<n;i++) { kc[i]=apx_f16_bits(k[i]); vc[i]=apx_f16_bits(v[i]); }
}
#if defined(APX_HVX)
static inline void rope_rot_pair(HVX_Vector e,HVX_Vector o,HVX_Vector cv,HVX_Vector sv,
                                 HVX_Vector *ne,HVX_Vector *no) {
    *ne=Q6_Vsf_equals_Vqf32(gqa_qf_sub(
        Q6_Vqf32_vmpy_VsfVsf(e,cv),Q6_Vqf32_vmpy_VsfVsf(o,sv)));
    *no=Q6_Vsf_equals_Vqf32(gqa_qf_add(
        Q6_Vqf32_vmpy_VsfVsf(e,sv),Q6_Vqf32_vmpy_VsfVsf(o,cv)));
}
static void rope_q_heads(float *base,unsigned heads,unsigned off,HVX_Vector cv,HVX_Vector sv) {
    unsigned h=0;
    for (;h+4u<=heads;h+=4u) {
        float *p0=base+(size_t)h*128u+off;
        float *p1=p0+128u,*p2=p0+256u,*p3=p0+384u;
        HVX_Vector e0,o0,e1,o1,e2,o2,e3,o3;
        gqa_deint_pair(loadv_aligned(p0),loadv_aligned(p0+32),&e0,&o0);
        gqa_deint_pair(loadv_aligned(p1),loadv_aligned(p1+32),&e1,&o1);
        gqa_deint_pair(loadv_aligned(p2),loadv_aligned(p2+32),&e2,&o2);
        gqa_deint_pair(loadv_aligned(p3),loadv_aligned(p3+32),&e3,&o3);
        HVX_Vector ne0,no0,ne1,no1,ne2,no2,ne3,no3;
        rope_rot_pair(e0,o0,cv,sv,&ne0,&no0);
        rope_rot_pair(e1,o1,cv,sv,&ne1,&no1);
        rope_rot_pair(e2,o2,cv,sv,&ne2,&no2);
        rope_rot_pair(e3,o3,cv,sv,&ne3,&no3);
        HVX_Vector r0,r1,r2,r3;
        gqa_reint_pair(ne0,no0,&r0,&r1);
        storev_aligned(p0,r0); storev_aligned(p0+32,r1);
        gqa_reint_pair(ne1,no1,&r0,&r1);
        storev_aligned(p1,r0); storev_aligned(p1+32,r1);
        gqa_reint_pair(ne2,no2,&r2,&r3);
        storev_aligned(p2,r2); storev_aligned(p2+32,r3);
        gqa_reint_pair(ne3,no3,&r2,&r3);
        storev_aligned(p3,r2); storev_aligned(p3+32,r3);
    }
    for (;h<heads;h++) {
        float *p=base+(size_t)h*128u+off;
        HVX_Vector e,o,ne,no,r0,r1;
        gqa_deint_pair(loadv_aligned(p),loadv_aligned(p+32),&e,&o);
        rope_rot_pair(e,o,cv,sv,&ne,&no);
        gqa_reint_pair(ne,no,&r0,&r1);
        storev_aligned(p,r0); storev_aligned(p+32,r1);
    }
}
static void rope_k_heads(float *base,uint16_t *kc,unsigned heads,unsigned off,
                         HVX_Vector cv,HVX_Vector sv,int write_k) {
    for (unsigned h=0;h<heads;h++) {
        const unsigned o=h*128u+off;
        float *p=base+o;
        HVX_Vector e,o_,ne,no,r0,r1;
        gqa_deint_pair(loadv_aligned(p),loadv_aligned(p+32),&e,&o_);
        rope_rot_pair(e,o_,cv,sv,&ne,&no);
        if (write_k) {
            gqa_reint_pair(ne,no,&r0,&r1);
            storev_aligned(p,r0); storev_aligned(p+32,r1);
        }
        const HVX_Vector hf=Q6_Vhf_vcvt_VsfVsf(ne,no);
        __builtin_memcpy(kc+o,&hf,128);
    }
}
static void rope_v_conv(const float *base,uint16_t *vc,unsigned heads,unsigned off) {
    for (unsigned h=0;h<heads;h++) {
        const unsigned o=h*128u+off;
        const float *p=base+o;
        HVX_Vector e,o_;
        gqa_deint_pair(loadv_aligned(p),loadv_aligned(p+32),&e,&o_);
        const HVX_Vector hf=Q6_Vhf_vcvt_VsfVsf(e,o_);
        __builtin_memcpy(vc+o,&hf,128);
    }
}
#endif
__attribute__((visibility("hidden")))
void apx_rope_lane_batch(float *q,float *k,const float *v,const float *cos,
                         const float *sin,unsigned tokens,unsigned pos0,
                         unsigned qh,unsigned kh,unsigned d,unsigned head_half,
                         uint16_t *kc,uint16_t *vc,unsigned kv,
                         unsigned q_stride,unsigned k_stride,unsigned v_stride,
                         unsigned lane,unsigned lanes,int write_k) {
#if defined(APX_HVX)
    if (d==128u && (q_stride&31u)==0 && (k_stride&31u)==0 && (v_stride&31u)==0 &&
        (head_half&31u)==0 && (kv&63u)==0 &&
        ((((uintptr_t)q|(uintptr_t)k|(uintptr_t)v|(uintptr_t)cos|(uintptr_t)sin|
           (uintptr_t)kc|(uintptr_t)vc)&127u)==0)) {
        const unsigned total=tokens*2u;
        unsigned u=(total*lane)/lanes;
        const unsigned uend=(total*(lane+1u))/lanes;
        for (;u<uend;u++) {
            const unsigned t=u>>1, chunk=u&1u;
            const unsigned pos=pos0+t;
            if (chunk==0u && t+1u<tokens) {
                const uint64_t fq = Q6_P_combine_RR((int)(q_stride*4u), Q6_R_combine_RlRl((int)(qh*512u), 1));
                Q6_l2fetch_AP((void *)(uintptr_t)(q+(size_t)(t+1u)*q_stride), fq);
                const uint64_t fk = Q6_P_combine_RR((int)(k_stride*4u), Q6_R_combine_RlRl((int)(kh*512u), 1));
                Q6_l2fetch_AP((void *)(uintptr_t)(k+(size_t)(t+1u)*k_stride), fk);
                const uint64_t fv = Q6_P_combine_RR((int)(v_stride*4u), Q6_R_combine_RlRl((int)(kh*512u), 1));
                Q6_l2fetch_AP((void *)(uintptr_t)(v+(size_t)(t+1u)*v_stride), fv);
            }
            const size_t co=(size_t)t*head_half+(size_t)chunk*32u;
            const HVX_Vector cv=loadv_aligned(cos+co);
            const HVX_Vector sv=loadv_aligned(sin+co);
            const unsigned off=chunk*64u;
            const size_t ko=(size_t)pos*kv;
            rope_q_heads(q+(size_t)t*q_stride,qh,off,cv,sv);
            rope_k_heads(k+(size_t)t*k_stride,kc+ko,kh,off,cv,sv,write_k);
            rope_v_conv(v+(size_t)t*v_stride,vc+ko,kh,off);
        }
        return;
    }
#endif
    (void)write_k;
    for (unsigned t=lane;t<tokens;t+=lanes) {
        const unsigned pos=pos0+t;
        const size_t co=(size_t)t*head_half;
        const size_t ko=(size_t)pos*kv;
        apx_rope_kv(q+(size_t)t*q_stride,k+(size_t)t*k_stride,v+(size_t)t*v_stride,
                    cos+co,sin+co,qh,kh,d,kc+ko,vc+ko);
    }
}
#if defined(APX_HVX)
static void add_vec_chunks(float *dst,const float *src,unsigned chunks) {
    unsigned i=0;
    for (;i+2<=chunks;i+=2) {
        const HVX_Vector d0=loadv_aligned(dst+32u*(i+0)), s0=loadv_aligned(src+32u*(i+0));
        const HVX_Vector d1=loadv_aligned(dst+32u*(i+1)), s1=loadv_aligned(src+32u*(i+1));
        storev_aligned(dst+32u*(i+0),Q6_Vsf_vadd_VsfVsf(d0,s0));
        storev_aligned(dst+32u*(i+1),Q6_Vsf_vadd_VsfVsf(d1,s1));
    }
    for (;i<chunks;i++)
        storev_aligned(dst+32u*i,Q6_Vsf_vadd_VsfVsf(
            loadv_aligned(dst+32u*i),loadv_aligned(src+32u*i)));
}
#endif
__attribute__((visibility("hidden")))
void apx_add_lane_batch(float *dst,const float *src,unsigned n,unsigned tokens,
                        unsigned stride,unsigned lane,unsigned lanes) {
#if defined(APX_HVX)
    if (n>=32u && (n&31u)==0 && (stride&31u)==0 &&
        ((((uintptr_t)dst|(uintptr_t)src)&127u)==0)) {
        const unsigned nc=n/32u;
        const size_t total=(size_t)tokens*nc;
        size_t idx=(total*lane)/lanes;
        const size_t end=(total*(lane+1u))/lanes;
        while (idx<end) {
            const unsigned t=(unsigned)(idx/nc);
            const unsigned c=(unsigned)(idx%nc);
            size_t take=end-idx;
            if (take>nc-c) take=nc-c;
            add_vec_chunks(dst+(size_t)t*stride+(size_t)c*32u,
                           src+(size_t)t*stride+(size_t)c*32u,(unsigned)take);
            idx+=take;
        }
        return;
    }
#endif
    for (unsigned t=lane;t<tokens;t+=lanes)
        apx_add(dst+(size_t)t*stride,src+(size_t)t*stride,n);
}

#if defined(APX_HVX)
static inline HVX_Vector tile_load128a(const void *p) {
    HVX_Vector v;
    __builtin_memcpy(&v,__builtin_assume_aligned(p,128),128);
    return v;
}
static inline void tile_store128a(void *dst,HVX_Vector v) {
    __builtin_memcpy(__builtin_assume_aligned(dst,128),&v,128);
}
static inline void tile_store_out(float *dst,f32v z) {
    __builtin_memcpy(__builtin_assume_aligned(dst,128),&z,128);
}
static inline HVX_Vector tile_vsplat_f(float x) {
    uint32_t u;memcpy(&u,&x,4);
    return Q6_V_vsplat_R((int)u);
}
static inline HVX_Vector tile_vsplat_u32(uint32_t u) {
    return Q6_V_vsplat_R((int)u);
}
static inline f32v tile_f32v(HVX_Vector v) { return uf(vu(v)); }

static inline HVX_Vector tile_hsum_w(HVX_Vector d) {
    d=Q6_Vw_vadd_VwVw(d,Q6_V_vror_VR(d,64));
    d=Q6_Vw_vadd_VwVw(d,Q6_V_vror_VR(d,32));
    d=Q6_Vw_vadd_VwVw(d,Q6_V_vror_VR(d,16));
    d=Q6_Vw_vadd_VwVw(d,Q6_V_vror_VR(d,8));
    d=Q6_Vw_vadd_VwVw(d,Q6_V_vror_VR(d,4));
    return d;
}

#define TILE_REP32(x) x,x,x,x,x,x,x,x,x,x,x,x,x,x,x,x, \
                      x,x,x,x,x,x,x,x,x,x,x,x,x,x,x,x
static const _Alignas(128) uint32_t tile_lut_idx[8][32]={
    {TILE_REP32(0x06040200u)},{TILE_REP32(0x07050301u)},
    {TILE_REP32(0x0e0c0a08u)},{TILE_REP32(0x0f0d0b09u)},
    {TILE_REP32(0x16141210u)},{TILE_REP32(0x17151311u)},
    {TILE_REP32(0x1e1c1a18u)},{TILE_REP32(0x1f1d1b19u)},
};
static const _Alignas(128) uint32_t tile_lut_idx_l5[8][32]={
    {TILE_REP32(0x06020400u)},{TILE_REP32(0x07030501u)},
    {TILE_REP32(0x0e0a0c08u)},{TILE_REP32(0x0f0b0d09u)},
    {TILE_REP32(0x16121410u)},{TILE_REP32(0x17131511u)},
    {TILE_REP32(0x1e1a1c18u)},{TILE_REP32(0x1f1b1d19u)},
};
#undef TILE_REP32

// Group-major broadcast layout: per token one 12-vector block per group
// (pvax, pvbs, pvc0, pvc1, ae[0..3], ao[0..3]); vector loads then use
// compile-time offsets from one token base pointer per worker pass.
static inline void tile_pack_group_vec(HVX_Vector xv,uint8_t *d,unsigned g,
                                       unsigned layout,int need_q6) {
    uint8_t *blk=d+(size_t)g*(APX_TILE_VTCM_GROUP_VECS*128u);
    const HVX_Vector vmask_abs=tile_vsplat_u32(0x7fffffffu);
    const HVX_Vector v127=tile_vsplat_u32(127u);
    const HVX_Vector vn127=tile_vsplat_u32((uint32_t)(int32_t)-127);
    HVX_Vector m=Q6_V_vand_VV(xv,vmask_abs);
    m=Q6_Vw_vmax_VwVw(m,Q6_V_vror_VR(m,4));
    m=Q6_Vw_vmax_VwVw(m,Q6_V_vror_VR(m,8));
    m=Q6_Vw_vmax_VwVw(m,Q6_V_vror_VR(m,16));
    m=Q6_Vw_vmax_VwVw(m,Q6_V_vror_VR(m,32));
    m=Q6_Vw_vmax_VwVw(m,Q6_V_vror_VR(m,64));
    const uint32_t maxbits=(uint32_t)Q6_R_vextract_VR(m,0);
    float maxabs;
    __builtin_memcpy(&maxabs,&maxbits,4);
    const float ax=maxabs*(1.0f/127.0f);
    const float inv=maxabs>0.0f?leaf_rcp_f32(maxabs)*127.0f:0.0f;
    int32_t invbits;
    __builtin_memcpy(&invbits,&inv,4);
    const HVX_Vector sraw=Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vmpy_VsfRsf(xv,(int)invbits));
    const HVX_Vector sgn=Q6_V_vand_VV(sraw,tile_vsplat_u32(0x80000000u));
    const HVX_Vector half=Q6_V_vor_VV(sgn,tile_vsplat_u32(0x3f000000u));
    const HVX_Vector rounded=Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_VsfVsf(sraw,half));
    HVX_Vector qi=Q6_Vw_equals_Vsf(rounded);
    qi=Q6_Vw_vmax_VwVw(qi,vn127);
    qi=Q6_Vw_vmin_VwVw(qi,v127);
    if (need_q6) {
        static const _Alignas(128) uint32_t lo16_mask[32]={
            0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,
            0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,
            0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,
            0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,
            0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        const HVX_Vector vlow_half=tile_load128a(lo16_mask);
        const HVX_Vector qlo=Q6_V_vand_VV(qi,vlow_half);
        const HVX_Vector qhi=Q6_Vw_vsub_VwVw(qi,qlo);
        const int sum0=Q6_R_vextract_VR(tile_hsum_w(qlo),0);
        const int sum1=Q6_R_vextract_VR(tile_hsum_w(qhi),0);
        const int sumq=sum0+sum1;
        tile_store128a(blk+128u,tile_vsplat_f(ax*(float)sumq));
        tile_store128a(blk+256u,tile_vsplat_f(32.0f*(float)sum0));
        tile_store128a(blk+384u,tile_vsplat_f(32.0f*(float)sum1));
    } else {
        const int sumq=Q6_R_vextract_VR(tile_hsum_w(qi),0);
        tile_store128a(blk+128u,tile_vsplat_f(ax*(float)sumq));
    }
    const HVX_Vector h=Q6_Vh_vpack_VwVw_sat(qi,qi);
    const HVX_Vector b=Q6_Vb_vpack_VhVh_sat(h,h);
    const HVX_Vector tab=Q6_Vb_vshuff_Vb(b);
    tile_store128a(blk+0u,tile_vsplat_f(ax));
    const uint32_t (*lut)[32]=(layout==5u)?tile_lut_idx_l5:tile_lut_idx;
    for(unsigned j=0;j<4;j++){
        const HVX_Vector ae=Q6_Vb_vlut32_VbVbR(tile_load128a(lut[2u*j]),tab,0);
        const HVX_Vector ao=Q6_Vb_vlut32_VbVbR(tile_load128a(lut[2u*j+1u]),tab,0);
        tile_store128a(blk+512u+128u*j,ae);
        tile_store128a(blk+1024u+128u*j,ao);
    }
}
static inline void tile_pack_group(const float *x,uint8_t *d,unsigned g,
                                   unsigned layout,int need_q6) {
    tile_pack_group_vec(tile_load128a(x+(size_t)g*32u),d,g,layout,need_q6);
}

__attribute__((visibility("hidden")))
void apx_tile_pack_vtcm_flat_ex(const float *x,unsigned cols,void *vtcm_base,
                                size_t act_stride,unsigned tokens,
                                unsigned x_stride,unsigned unit0,unsigned unit1,
                                unsigned layout,int need_q6) {
    const unsigned G=cols/32u;
    const unsigned total=tokens*G;
    if(unit1>total) unit1=total;
    if(unit0>=unit1) return;
    if(tokens==1u){
        for(unsigned u=unit0;u<unit1;u++){
            tile_pack_group(x,(uint8_t *)vtcm_base,u,layout,need_q6);
        }
        return;
    }
    unsigned t=unit0/G,g=unit0-t*G;
    for(unsigned u=unit0;u<unit1;u++){
        tile_pack_group(x+(size_t)t*x_stride,
                        (uint8_t *)vtcm_base+(size_t)t*act_stride,g,layout,need_q6);
        if(++g==G){g=0u;++t;}
    }
}

__attribute__((visibility("hidden")))
void apx_tile_pack_vtcm_flat(const float *x,unsigned cols,void *vtcm_base,
                             size_t act_stride,unsigned tokens,
                             unsigned x_stride,unsigned unit0,unsigned unit1,
                             unsigned layout) {
    apx_tile_pack_vtcm_flat_ex(x,cols,vtcm_base,act_stride,tokens,x_stride,
                               unit0,unit1,layout,1);
}

__attribute__((visibility("hidden")))
void apx_tile_rms_pack_vtcm_flat(const float *x,const float *w_rms,float rms_r,
                                 unsigned cols,void *vtcm_base,
                                 unsigned unit0,unsigned unit1,
                                 unsigned layout,int need_q6) {
    const unsigned G=cols/32u;
    if(unit1>G) unit1=G;
    if(unit0>=unit1) return;
    int32_t rbits; __builtin_memcpy(&rbits,&rms_r,4);
    const HVX_Vector r_sf=Q6_V_vsplat_R((int)rbits);
    const HVX_Vector zero=Q6_V_vzero();
    if(((uintptr_t)w_rms&127u)==0){
        for(unsigned u=unit0;u<unit1;u++){
            const HVX_Vector xv=tile_load128a(x+(size_t)u*32u);
            const HVX_Vector wv=tile_load128a(w_rms+(size_t)u*32u);
            const HVX_Vector wr=Q6_Vqf32_vmpy_VsfVsf(wv,r_sf);
            const HVX_Vector y=Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(wr,Q6_Vqf32_vadd_VsfVsf(xv,zero)));
            tile_pack_group_vec(y,(uint8_t *)vtcm_base,u,layout,need_q6);
        }
    } else {
        for(unsigned u=unit0;u<unit1;u++){
            const HVX_Vector xv=tile_load128a(x+(size_t)u*32u);
            const HVX_Vector wv=loadu128(w_rms+(size_t)u*32u);
            const HVX_Vector wr=Q6_Vqf32_vmpy_VsfVsf(wv,r_sf);
            const HVX_Vector y=Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(wr,Q6_Vqf32_vadd_VsfVsf(xv,zero)));
            tile_pack_group_vec(y,(uint8_t *)vtcm_base,u,layout,need_q6);
        }
    }
}

__attribute__((visibility("hidden")))
void apx_tile_pack_vtcm(const float *x,unsigned cols,void *vtcm_dst) {
    apx_tile_pack_vtcm_flat(x,cols,vtcm_dst,apx_tile_act_bytes(cols),1u,0u,
                            0u,cols/32u,4u);
}

/* For each layout4 Q6 word, input byte j holds the four successive
 * 2-bit high fields for dot j. Transpose the 4x4 grid of 2-bit fields
 * in-place: exchange the low, then the high, bits of the row/col indices.
 * Output byte k then holds field k of all four dots; three byte shifts
 * and the shared 0x30 byte mask extract the original high planes.
 * This is an integer permutation only; no dot or FP accumulation changes. */
static inline HVX_Vector tile_q6_transpose_high(HVX_Vector x) {
    HVX_Vector t=Q6_V_vand_VV(Q6_V_vxor_VV(x,Q6_Vuw_vlsr_VuwR(x,6)),
                             tile_vsplat_u32(0x00cc00ccu));
    x=Q6_V_vxor_VV(Q6_V_vxor_VV(x,t),Q6_Vw_vasl_VwR(t,6));
    t=Q6_V_vand_VV(Q6_V_vxor_VV(x,Q6_Vuw_vlsr_VuwR(x,12)),
                  tile_vsplat_u32(0x0000f0f0u));
    return Q6_V_vxor_VV(Q6_V_vxor_VV(x,t),Q6_Vw_vasl_VwR(t,12));
}

static __attribute__((noinline)) void tile_q4_compute_v(
    float *out,const uint8_t *actv,const uint8_t *tile,unsigned cols) {
    const unsigned G=cols/32u;
    const HVX_Vector m0f=tile_vsplat_u32(0x0f0f0f0fu);
    const uint8_t *p=actv;
    f32v z=(f32v){0};
    for(unsigned g=0;g<G;g++){
        const uint8_t *grp=tile+(size_t)g*APX_TILE_Q4_GROUP_BYTES;
        const HVX_Vector hdr=tile_load128a(grp);
        const HVX_VectorPair sp=Q6_Wsf_vcvt_Vhf(hdr);
        const f32v sf=tile_f32v(Q6_V_lo_W(sp));
        const f32v mn=tile_f32v(Q6_V_hi_W(sp));
        HVX_Vector iacc=Q6_V_vzero();
        for(unsigned j=0;j<4;j++){
            const HVX_Vector raw=tile_load128a(grp+128u+128u*j);
            const HVX_Vector we=Q6_V_vand_VV(raw,m0f);
            const HVX_Vector wo=Q6_Vub_vlsr_VubR(raw,4);
            const HVX_Vector ae=tile_load128a(p+512u+128u*j);
            const HVX_Vector ao=tile_load128a(p+1024u+128u*j);
            iacc=Q6_Vw_vrmpyacc_VwVubVb(iacc,we,ae);
            iacc=Q6_Vw_vrmpyacc_VwVubVb(iacc,wo,ao);
        }
        const f32v fd=tile_f32v(Q6_Vsf_equals_Vw(iacc));
        const f32v vax=tile_f32v(tile_load128a(p+0u));
        const f32v vbs=tile_f32v(tile_load128a(p+128u));
        z=z+sf*(fd*vax)-mn*vbs;
        p+=APX_TILE_VTCM_GROUP_VECS*128u;
    }
    tile_store_out(out,z);
}

// Four tokens share one weight tile decode per group. Each token keeps the
// exact per-group accumulation and dequantization order of tile_q4_compute_v.
static __attribute__((noinline)) void tile_q4_compute_v4(
    float *out,unsigned out_stride,const uint8_t *actv,uint32_t act_stride,
    const uint8_t *tile,unsigned cols) {
    const unsigned G=cols/32u;
    const HVX_Vector m0f=tile_vsplat_u32(0x0f0f0f0fu);
    const uint8_t *p0=actv;
    const uint8_t *p1=p0+act_stride;
    const uint8_t *p2=p1+act_stride;
    const uint8_t *p3=p2+act_stride;
    f32v z0=(f32v){0},z1=(f32v){0},z2=(f32v){0},z3=(f32v){0};
    for(unsigned g=0;g<G;g++){
        const uint8_t *grp=tile+(size_t)g*APX_TILE_Q4_GROUP_BYTES;
        const HVX_Vector hdr=tile_load128a(grp);
        const HVX_VectorPair sp=Q6_Wsf_vcvt_Vhf(hdr);
        const f32v sf=tile_f32v(Q6_V_lo_W(sp));
        const f32v mn=tile_f32v(Q6_V_hi_W(sp));
        HVX_Vector i0=Q6_V_vzero(),i1=Q6_V_vzero(),
                   i2=Q6_V_vzero(),i3=Q6_V_vzero();
        for(unsigned j=0;j<4;j++){
            const HVX_Vector raw=tile_load128a(grp+128u+128u*j);
            const HVX_Vector we=Q6_V_vand_VV(raw,m0f);
            const HVX_Vector wo=Q6_Vub_vlsr_VubR(raw,4);
            const unsigned aeoff=512u+128u*j,aooff=1024u+128u*j;
            i0=Q6_Vw_vrmpyacc_VwVubVb(i0,we,tile_load128a(p0+aeoff));
            i1=Q6_Vw_vrmpyacc_VwVubVb(i1,we,tile_load128a(p1+aeoff));
            i2=Q6_Vw_vrmpyacc_VwVubVb(i2,we,tile_load128a(p2+aeoff));
            i3=Q6_Vw_vrmpyacc_VwVubVb(i3,we,tile_load128a(p3+aeoff));
            i0=Q6_Vw_vrmpyacc_VwVubVb(i0,wo,tile_load128a(p0+aooff));
            i1=Q6_Vw_vrmpyacc_VwVubVb(i1,wo,tile_load128a(p1+aooff));
            i2=Q6_Vw_vrmpyacc_VwVubVb(i2,wo,tile_load128a(p2+aooff));
            i3=Q6_Vw_vrmpyacc_VwVubVb(i3,wo,tile_load128a(p3+aooff));
        }
        {
            const f32v fd0=tile_f32v(Q6_Vsf_equals_Vw(i0));
            const f32v vax0=tile_f32v(tile_load128a(p0+0u));
            const f32v vbs0=tile_f32v(tile_load128a(p0+128u));
            z0=z0+sf*(fd0*vax0)-mn*vbs0;
            const f32v fd1=tile_f32v(Q6_Vsf_equals_Vw(i1));
            const f32v vax1=tile_f32v(tile_load128a(p1+0u));
            const f32v vbs1=tile_f32v(tile_load128a(p1+128u));
            z1=z1+sf*(fd1*vax1)-mn*vbs1;
            const f32v fd2=tile_f32v(Q6_Vsf_equals_Vw(i2));
            const f32v vax2=tile_f32v(tile_load128a(p2+0u));
            const f32v vbs2=tile_f32v(tile_load128a(p2+128u));
            z2=z2+sf*(fd2*vax2)-mn*vbs2;
            const f32v fd3=tile_f32v(Q6_Vsf_equals_Vw(i3));
            const f32v vax3=tile_f32v(tile_load128a(p3+0u));
            const f32v vbs3=tile_f32v(tile_load128a(p3+128u));
            z3=z3+sf*(fd3*vax3)-mn*vbs3;
        }
        p0+=APX_TILE_VTCM_GROUP_VECS*128u;
        p1+=APX_TILE_VTCM_GROUP_VECS*128u;
        p2+=APX_TILE_VTCM_GROUP_VECS*128u;
        p3+=APX_TILE_VTCM_GROUP_VECS*128u;
    }
    tile_store_out(out,z0);
    tile_store_out(out+out_stride,z1);
    tile_store_out(out+2u*out_stride,z2);
    tile_store_out(out+3u*out_stride,z3);
}

// Two tokens x two adjacent weight tiles: activation loads are shared across
// the tile pair while each weight tile decode is shared across the token pair.
// Per-(token,tile) accumulation and dequantization order is unchanged.
static __attribute__((noinline)) void tile_q4_compute_q2t2(
    float *out,unsigned out_stride,const uint8_t *actv,uint32_t act_stride,
    const uint8_t *tile0,const uint8_t *tile1,unsigned cols) {
    const unsigned G=cols/32u;
    const HVX_Vector m0f=tile_vsplat_u32(0x0f0f0f0fu);
    const uint8_t *p0=actv;
    const uint8_t *p1=p0+act_stride;
    f32v z0A=(f32v){0},z0B=(f32v){0},z1A=(f32v){0},z1B=(f32v){0};
    for(unsigned g=0;g<G;g++){
        const uint8_t *g0=tile0+(size_t)g*APX_TILE_Q4_GROUP_BYTES;
        const uint8_t *g1=tile1+(size_t)g*APX_TILE_Q4_GROUP_BYTES;
        const HVX_VectorPair sp0=Q6_Wsf_vcvt_Vhf(tile_load128a(g0));
        const HVX_VectorPair sp1=Q6_Wsf_vcvt_Vhf(tile_load128a(g1));
        const f32v sf0=tile_f32v(Q6_V_lo_W(sp0));
        const f32v mn0=tile_f32v(Q6_V_hi_W(sp0));
        const f32v sf1=tile_f32v(Q6_V_lo_W(sp1));
        const f32v mn1=tile_f32v(Q6_V_hi_W(sp1));
        HVX_Vector i0A=Q6_V_vzero(),i0B=Q6_V_vzero(),
                   i1A=Q6_V_vzero(),i1B=Q6_V_vzero();
        for(unsigned j=0;j<4;j++){
            const HVX_Vector raw0=tile_load128a(g0+128u+128u*j);
            const HVX_Vector raw1=tile_load128a(g1+128u+128u*j);
            const HVX_Vector we0=Q6_V_vand_VV(raw0,m0f);
            const HVX_Vector wo0=Q6_Vub_vlsr_VubR(raw0,4);
            const HVX_Vector we1=Q6_V_vand_VV(raw1,m0f);
            const HVX_Vector wo1=Q6_Vub_vlsr_VubR(raw1,4);
            const HVX_Vector ae0=tile_load128a(p0+512u+128u*j);
            const HVX_Vector ao0=tile_load128a(p0+1024u+128u*j);
            const HVX_Vector ae1=tile_load128a(p1+512u+128u*j);
            const HVX_Vector ao1=tile_load128a(p1+1024u+128u*j);
            i0A=Q6_Vw_vrmpyacc_VwVubVb(i0A,we0,ae0);
            i0B=Q6_Vw_vrmpyacc_VwVubVb(i0B,we1,ae0);
            i1A=Q6_Vw_vrmpyacc_VwVubVb(i1A,we0,ae1);
            i1B=Q6_Vw_vrmpyacc_VwVubVb(i1B,we1,ae1);
            i0A=Q6_Vw_vrmpyacc_VwVubVb(i0A,wo0,ao0);
            i0B=Q6_Vw_vrmpyacc_VwVubVb(i0B,wo1,ao0);
            i1A=Q6_Vw_vrmpyacc_VwVubVb(i1A,wo0,ao1);
            i1B=Q6_Vw_vrmpyacc_VwVubVb(i1B,wo1,ao1);
        }
        {
            const f32v vax0=tile_f32v(tile_load128a(p0+0u));
            const f32v vbs0=tile_f32v(tile_load128a(p0+128u));
            const f32v vax1=tile_f32v(tile_load128a(p1+0u));
            const f32v vbs1=tile_f32v(tile_load128a(p1+128u));
            const f32v fd0A=tile_f32v(Q6_Vsf_equals_Vw(i0A));
            z0A=z0A+sf0*(fd0A*vax0)-mn0*vbs0;
            const f32v fd0B=tile_f32v(Q6_Vsf_equals_Vw(i0B));
            z0B=z0B+sf1*(fd0B*vax0)-mn1*vbs0;
            const f32v fd1A=tile_f32v(Q6_Vsf_equals_Vw(i1A));
            z1A=z1A+sf0*(fd1A*vax1)-mn0*vbs1;
            const f32v fd1B=tile_f32v(Q6_Vsf_equals_Vw(i1B));
            z1B=z1B+sf1*(fd1B*vax1)-mn1*vbs1;
        }
        p0+=APX_TILE_VTCM_GROUP_VECS*128u;
        p1+=APX_TILE_VTCM_GROUP_VECS*128u;
    }
    tile_store_out(out,z0A);
    tile_store_out(out+32u,z0B);
    tile_store_out(out+out_stride,z1A);
    tile_store_out(out+out_stride+32u,z1B);
}

#define TILE_Q6_H1(P,TG,HIDX,Z,SFV,VAX) do { \
    const uint8_t *tile_tb_=(TG)+128u+(HIDX)*384u; \
    const HVX_Vector L0_=tile_load128a(tile_tb_); \
    const HVX_Vector L1_=tile_load128a(tile_tb_+128u); \
    const HVX_Vector Hv_=tile_q6_transpose_high(tile_load128a(tile_tb_+256u)); \
    HVX_Vector iacc_=Q6_V_vzero(); \
    { \
        const HVX_Vector low=Q6_V_vand_VV(L0_,m0f); \
        const HVX_Vector E=Q6_V_vand_VV(Q6_Vw_vasl_VwR(Hv_,4),m30); \
        iacc_=Q6_Vw_vrmpyacc_VwVubVb(iacc_,Q6_V_vor_VV(low,E), \
                                    tile_load128a((P)+512u+(HIDX)*256u)); \
    } \
    { \
        const HVX_Vector low=Q6_Vub_vlsr_VubR(L0_,4); \
        const HVX_Vector E=Q6_V_vand_VV(Q6_Vw_vasl_VwR(Hv_,2),m30); \
        iacc_=Q6_Vw_vrmpyacc_VwVubVb(iacc_,Q6_V_vor_VV(low,E), \
                                    tile_load128a((P)+1024u+(HIDX)*256u)); \
    } \
    { \
        const HVX_Vector low=Q6_V_vand_VV(L1_,m0f); \
        const HVX_Vector E=Q6_V_vand_VV(Hv_,m30); \
        iacc_=Q6_Vw_vrmpyacc_VwVubVb(iacc_,Q6_V_vor_VV(low,E), \
                                    tile_load128a((P)+640u+(HIDX)*256u)); \
    } \
    { \
        const HVX_Vector low=Q6_Vub_vlsr_VubR(L1_,4); \
        const HVX_Vector E=Q6_V_vand_VV(Q6_Vub_vlsr_VubR(Hv_,2),m30); \
        iacc_=Q6_Vw_vrmpyacc_VwVubVb(iacc_,Q6_V_vor_VV(low,E), \
                                    tile_load128a((P)+1152u+(HIDX)*256u)); \
    } \
    const f32v tile_fd_=tile_f32v(Q6_Vsf_equals_Vw(iacc_))- \
                        tile_f32v(tile_load128a((P)+256u+(HIDX)*128u)); \
    (Z)=(Z)+(SFV)*(tile_fd_*(VAX)); \
} while(0)

static __attribute__((noinline)) void tile_q6_compute_v(
    float *out,const uint8_t *actv,const uint8_t *tile,unsigned cols) {
    const unsigned G=cols/32u;
    const HVX_Vector m0f=tile_vsplat_u32(0x0f0f0f0fu);
    const HVX_Vector m30=tile_vsplat_u32(0x30303030u);
    const uint8_t *p=actv;
    f32v z=(f32v){0};
    for(unsigned g=0;g<G;g++){
        const uint8_t *grp=tile+(size_t)g*APX_TILE_Q6_GROUP_BYTES;
        const HVX_VectorPair sp=Q6_Wsf_vcvt_Vhf(tile_load128a(grp));
        const f32v sfv0=tile_f32v(Q6_V_lo_W(sp));
        const f32v sfv1=tile_f32v(Q6_V_hi_W(sp));
        const f32v vax=tile_f32v(tile_load128a(p+0u));
        TILE_Q6_H1(p,grp,0u,z,sfv0,vax);
        TILE_Q6_H1(p,grp,1u,z,sfv1,vax);
        p+=APX_TILE_VTCM_GROUP_VECS*128u;
    }
    tile_store_out(out,z);
}

// Four tokens share one weight tile decode and HSPREAD expansion per group
// and half. Each token preserves the original per-token update order.
#define TILE_Q6_H4(TG,HIDX) do { \
    const uint8_t *tile_tb_=(TG)+128u+(HIDX)*384u; \
    const HVX_Vector L0_=tile_load128a(tile_tb_); \
    const HVX_Vector L1_=tile_load128a(tile_tb_+128u); \
    const HVX_Vector Hv_=tile_q6_transpose_high(tile_load128a(tile_tb_+256u)); \
    HVX_Vector j0_=Q6_V_vzero(),j1_=Q6_V_vzero(), \
               j2_=Q6_V_vzero(),j3_=Q6_V_vzero(); \
    { \
        const HVX_Vector low=Q6_V_vand_VV(L0_,m0f); \
        const HVX_Vector E=Q6_V_vand_VV(Q6_Vw_vasl_VwR(Hv_,4),m30); \
        const HVX_Vector W=Q6_V_vor_VV(low,E); \
        j0_=Q6_Vw_vrmpyacc_VwVubVb(j0_,W,tile_load128a(p0+512u+(HIDX)*256u)); \
        j1_=Q6_Vw_vrmpyacc_VwVubVb(j1_,W,tile_load128a(p1+512u+(HIDX)*256u)); \
        j2_=Q6_Vw_vrmpyacc_VwVubVb(j2_,W,tile_load128a(p2+512u+(HIDX)*256u)); \
        j3_=Q6_Vw_vrmpyacc_VwVubVb(j3_,W,tile_load128a(p3+512u+(HIDX)*256u)); \
    } \
    { \
        const HVX_Vector low=Q6_Vub_vlsr_VubR(L0_,4); \
        const HVX_Vector E=Q6_V_vand_VV(Q6_Vw_vasl_VwR(Hv_,2),m30); \
        const HVX_Vector W=Q6_V_vor_VV(low,E); \
        j0_=Q6_Vw_vrmpyacc_VwVubVb(j0_,W,tile_load128a(p0+1024u+(HIDX)*256u)); \
        j1_=Q6_Vw_vrmpyacc_VwVubVb(j1_,W,tile_load128a(p1+1024u+(HIDX)*256u)); \
        j2_=Q6_Vw_vrmpyacc_VwVubVb(j2_,W,tile_load128a(p2+1024u+(HIDX)*256u)); \
        j3_=Q6_Vw_vrmpyacc_VwVubVb(j3_,W,tile_load128a(p3+1024u+(HIDX)*256u)); \
    } \
    { \
        const HVX_Vector low=Q6_V_vand_VV(L1_,m0f); \
        const HVX_Vector E=Q6_V_vand_VV(Hv_,m30); \
        const HVX_Vector W=Q6_V_vor_VV(low,E); \
        j0_=Q6_Vw_vrmpyacc_VwVubVb(j0_,W,tile_load128a(p0+640u+(HIDX)*256u)); \
        j1_=Q6_Vw_vrmpyacc_VwVubVb(j1_,W,tile_load128a(p1+640u+(HIDX)*256u)); \
        j2_=Q6_Vw_vrmpyacc_VwVubVb(j2_,W,tile_load128a(p2+640u+(HIDX)*256u)); \
        j3_=Q6_Vw_vrmpyacc_VwVubVb(j3_,W,tile_load128a(p3+640u+(HIDX)*256u)); \
    } \
    { \
        const HVX_Vector low=Q6_Vub_vlsr_VubR(L1_,4); \
        const HVX_Vector E=Q6_V_vand_VV(Q6_Vub_vlsr_VubR(Hv_,2),m30); \
        const HVX_Vector W=Q6_V_vor_VV(low,E); \
        j0_=Q6_Vw_vrmpyacc_VwVubVb(j0_,W,tile_load128a(p0+1152u+(HIDX)*256u)); \
        j1_=Q6_Vw_vrmpyacc_VwVubVb(j1_,W,tile_load128a(p1+1152u+(HIDX)*256u)); \
        j2_=Q6_Vw_vrmpyacc_VwVubVb(j2_,W,tile_load128a(p2+1152u+(HIDX)*256u)); \
        j3_=Q6_Vw_vrmpyacc_VwVubVb(j3_,W,tile_load128a(p3+1152u+(HIDX)*256u)); \
    } \
    const f32v sfv_=(HIDX)==0?sfv0_:sfv1_; \
    const f32v fd0_=tile_f32v(Q6_Vsf_equals_Vw(j0_))- \
                    tile_f32v(tile_load128a(p0+256u+(HIDX)*128u)); \
    z0=z0+sfv_*(fd0_*vax0); \
    const f32v fd1_=tile_f32v(Q6_Vsf_equals_Vw(j1_))- \
                    tile_f32v(tile_load128a(p1+256u+(HIDX)*128u)); \
    z1=z1+sfv_*(fd1_*vax1); \
    const f32v fd2_=tile_f32v(Q6_Vsf_equals_Vw(j2_))- \
                    tile_f32v(tile_load128a(p2+256u+(HIDX)*128u)); \
    z2=z2+sfv_*(fd2_*vax2); \
    const f32v fd3_=tile_f32v(Q6_Vsf_equals_Vw(j3_))- \
                    tile_f32v(tile_load128a(p3+256u+(HIDX)*128u)); \
    z3=z3+sfv_*(fd3_*vax3); \
} while(0)

static __attribute__((noinline)) void tile_q6_compute_v4(
    float *out,unsigned out_stride,const uint8_t *actv,uint32_t act_stride,
    const uint8_t *tile,unsigned cols) {
    const unsigned G=cols/32u;
    const HVX_Vector m0f=tile_vsplat_u32(0x0f0f0f0fu);
    const HVX_Vector m30=tile_vsplat_u32(0x30303030u);
    const uint8_t *p0=actv;
    const uint8_t *p1=p0+act_stride;
    const uint8_t *p2=p1+act_stride;
    const uint8_t *p3=p2+act_stride;
    f32v z0=(f32v){0},z1=(f32v){0},z2=(f32v){0},z3=(f32v){0};
    for(unsigned g=0;g<G;g++){
        const uint8_t *grp=tile+(size_t)g*APX_TILE_Q6_GROUP_BYTES;
        const HVX_VectorPair sp=Q6_Wsf_vcvt_Vhf(tile_load128a(grp));
        const f32v sfv0_=tile_f32v(Q6_V_lo_W(sp));
        const f32v sfv1_=tile_f32v(Q6_V_hi_W(sp));
        const f32v vax0=tile_f32v(tile_load128a(p0+0u));
        const f32v vax1=tile_f32v(tile_load128a(p1+0u));
        const f32v vax2=tile_f32v(tile_load128a(p2+0u));
        const f32v vax3=tile_f32v(tile_load128a(p3+0u));
        TILE_Q6_H4(grp,0u);
        TILE_Q6_H4(grp,1u);
        p0+=APX_TILE_VTCM_GROUP_VECS*128u;
        p1+=APX_TILE_VTCM_GROUP_VECS*128u;
        p2+=APX_TILE_VTCM_GROUP_VECS*128u;
        p3+=APX_TILE_VTCM_GROUP_VECS*128u;
    }
    tile_store_out(out,z0);
    tile_store_out(out+out_stride,z1);
    tile_store_out(out+2u*out_stride,z2);
    tile_store_out(out+3u*out_stride,z3);
}

#undef TILE_Q6_H4
#undef TILE_Q6_H1

#define TILE_Q6_H_BLOCK(TILE_PTR,Z,SFV,HIDX,CV,AE0,AO0,AE1,AO1) do { \
    const uint8_t *tile_tb_=(TILE_PTR)+(size_t)g*APX_TILE_Q6_GROUP_BYTES+ \
                            128u+(HIDX)*384u; \
    const HVX_Vector tile_L0_=tile_load128a(tile_tb_); \
    const HVX_Vector tile_L1_=tile_load128a(tile_tb_+128u); \
    const HVX_Vector tile_Hv_=tile_q6_transpose_high(tile_load128a(tile_tb_+256u)); \
    HVX_Vector tile_iacc_=Q6_V_vzero(); \
    { \
        const HVX_Vector low=Q6_V_vand_VV(tile_L0_,m0f); \
        const HVX_Vector E=Q6_V_vand_VV(Q6_Vw_vasl_VwR(tile_Hv_,4),m30); \
        tile_iacc_=Q6_Vw_vrmpyacc_VwVubVb(tile_iacc_,Q6_V_vor_VV(low,E),(AE0)); \
    } \
    { \
        const HVX_Vector low=Q6_Vub_vlsr_VubR(tile_L0_,4); \
        const HVX_Vector E=Q6_V_vand_VV(Q6_Vw_vasl_VwR(tile_Hv_,2),m30); \
        tile_iacc_=Q6_Vw_vrmpyacc_VwVubVb(tile_iacc_,Q6_V_vor_VV(low,E),(AO0)); \
    } \
    { \
        const HVX_Vector low=Q6_V_vand_VV(tile_L1_,m0f); \
        const HVX_Vector E=Q6_V_vand_VV(tile_Hv_,m30); \
        tile_iacc_=Q6_Vw_vrmpyacc_VwVubVb(tile_iacc_,Q6_V_vor_VV(low,E),(AE1)); \
    } \
    { \
        const HVX_Vector low=Q6_Vub_vlsr_VubR(tile_L1_,4); \
        const HVX_Vector E=Q6_V_vand_VV(Q6_Vub_vlsr_VubR(tile_Hv_,2),m30); \
        tile_iacc_=Q6_Vw_vrmpyacc_VwVubVb(tile_iacc_,Q6_V_vor_VV(low,E),(AO1)); \
    } \
    const f32v tile_fd_=tile_f32v(Q6_Vsf_equals_Vw(tile_iacc_))-tile_f32v(CV); \
    (Z)=(Z)+(SFV)*(tile_fd_*vax); \
} while(0)

static __attribute__((noinline)) void tile_q6_compute_v2(
    float *out,const uint8_t *actv,const uint8_t *tile0,
    const uint8_t *tile1,unsigned cols) {
    const unsigned G=cols/32u;
    const HVX_Vector m0f=tile_vsplat_u32(0x0f0f0f0fu);
    const HVX_Vector m30=tile_vsplat_u32(0x30303030u);
    const uint8_t *p=actv;
    f32v z0=(f32v){0},z1=(f32v){0};
    for(unsigned g=0;g<G;g++){
        const uint8_t *grp0=tile0+(size_t)g*APX_TILE_Q6_GROUP_BYTES;
        const uint8_t *grp1=tile1+(size_t)g*APX_TILE_Q6_GROUP_BYTES;
        const f32v vax=tile_f32v(tile_load128a(p+0u));
        {
            const HVX_Vector ae0=tile_load128a(p+512u);
            const HVX_Vector ao0=tile_load128a(p+1024u);
            const HVX_Vector ae1=tile_load128a(p+640u);
            const HVX_Vector ao1=tile_load128a(p+1152u);
            const HVX_Vector cv=tile_load128a(p+256u);
            const HVX_VectorPair sp0=Q6_Wsf_vcvt_Vhf(tile_load128a(grp0));
            const f32v sf0=tile_f32v(Q6_V_lo_W(sp0));
            TILE_Q6_H_BLOCK(tile0,z0,sf0,0u,cv,ae0,ao0,ae1,ao1);
            const HVX_VectorPair sp1=Q6_Wsf_vcvt_Vhf(tile_load128a(grp1));
            const f32v sf1=tile_f32v(Q6_V_lo_W(sp1));
            TILE_Q6_H_BLOCK(tile1,z1,sf1,0u,cv,ae0,ao0,ae1,ao1);
        }
        {
            const HVX_Vector ae0=tile_load128a(p+768u);
            const HVX_Vector ao0=tile_load128a(p+1280u);
            const HVX_Vector ae1=tile_load128a(p+896u);
            const HVX_Vector ao1=tile_load128a(p+1408u);
            const HVX_Vector cv=tile_load128a(p+384u);
            const HVX_VectorPair sp0=Q6_Wsf_vcvt_Vhf(tile_load128a(grp0));
            const f32v sf0=tile_f32v(Q6_V_hi_W(sp0));
            TILE_Q6_H_BLOCK(tile0,z0,sf0,1u,cv,ae0,ao0,ae1,ao1);
            const HVX_VectorPair sp1=Q6_Wsf_vcvt_Vhf(tile_load128a(grp1));
            const f32v sf1=tile_f32v(Q6_V_hi_W(sp1));
            TILE_Q6_H_BLOCK(tile1,z1,sf1,1u,cv,ae0,ao0,ae1,ao1);
        }
        p+=APX_TILE_VTCM_GROUP_VECS*128u;
    }
    tile_store_out(out,z0);
    tile_store_out(out+32u,z1);
}
#undef TILE_Q6_H_BLOCK

struct apx_tile_udma_desc {
    void *next;
    uint32_t flags;
    void *src;
    void *dst;
} __attribute__((aligned(128)));

static struct apx_tile_udma_desc
    g_apx_tile_dma_desc[APX_TILE_MAX_LANES][2] __attribute__((aligned(128)));

static inline void tile_dma_start(struct apx_tile_udma_desc *d,const void *src,
                                  void *dst,unsigned bytes) {
    d->next=NULL;
    d->flags=(bytes&0xffffffu)|(1u<<28)|(1u<<29);
    d->src=(void *)(uintptr_t)src;
    d->dst=dst;
    __asm__ volatile("dccleana(%0)\n\tsyncht\n\t" :: "r"(d) : "memory");
    __asm__ __volatile__("" ::: "memory");
    Q6_dmstart_A((void *)(uintptr_t)d);
    __asm__ __volatile__("" ::: "memory");
}
static inline uint32_t tile_dma_wait(void) {
    const uint32_t st=(uint32_t)Q6_R_dmwait();
    __asm__ __volatile__("" ::: "memory");
    return st;
}

__attribute__((visibility("hidden")))
int apx_tile_linear_vtcm_batch(float *out,const uint8_t *actv,uint32_t act_stride,
                               const uint8_t *w,unsigned cols,unsigned type,
                               unsigned first,unsigned end,unsigned tokens,
                               unsigned out_stride,void *vtcm_slot,unsigned lane) {
    if(lane>=APX_TILE_MAX_LANES||first>end||first%32u||end%32u) return -1;
    if(first==end) return 0;
    const size_t tb=apx_tile_bytes(type,cols);
    if(!tb||tb>APX_TILE_VTCM_BUF_BYTES) return -2;
    if(!tokens||tokens>32u) return -1;
    if(((uintptr_t)w&127u)||((uintptr_t)vtcm_slot&127u)||
       ((uintptr_t)out&127u)||((uintptr_t)actv&127u)) return -3;
    if(tokens>1&&((out_stride%32u)||(act_stride%128u))) return -3;
    uint8_t *buf[2]={(uint8_t *)vtcm_slot,
                     (uint8_t *)vtcm_slot+APX_TILE_VTCM_BUF_BYTES};
    struct apx_tile_udma_desc *ds[2]={&g_apx_tile_dma_desc[lane][0],
                                      &g_apx_tile_dma_desc[lane][1]};
    const unsigned t0=first/32u,t1=end/32u;
    int err=0,outstanding=0;
    if(tokens>1&&type==APX_Q4_K&&2u*tb<=APX_TILE_VTCM_BUF_BYTES){
        const unsigned ntiles=t1-t0;
        const unsigned nb=(ntiles+1u)/2u;
        const unsigned cnt0=(t0+2u<=t1)?2u:1u;
        tile_dma_start(ds[0],w+(size_t)t0*tb,buf[0],(unsigned)(cnt0*tb));
        outstanding=1;
        {
            const uint32_t st=tile_dma_wait();
            outstanding=0;
            if(st) err=(int)st;
        }
        for(unsigned bi=0;bi<nb&&!err;bi++){
            const unsigned cur=bi&1u;
            const unsigned ts=t0+2u*bi;
            const unsigned cnt=(ts+2u<=t1)?2u:1u;
            if(bi+1u<nb){
                const unsigned nxt=cur^1u;
                const unsigned ns=ts+2u;
                const unsigned ncnt=(ns+2u<=t1)?2u:1u;
                tile_dma_start(ds[nxt],w+(size_t)ns*tb,buf[nxt],
                               (unsigned)(ncnt*tb));
                outstanding=1;
            }
            const unsigned tile_off=ts*32u;
            unsigned tok=0;
            if(cnt==2u){
                for(;tok+2u<=tokens;tok+=2u){
                    float *o=out+(size_t)tok*out_stride+tile_off;
                    const uint8_t *act=actv+(size_t)tok*act_stride;
                    tile_q4_compute_q2t2(o,out_stride,act,act_stride,
                                         buf[cur],buf[cur]+tb,cols);
                }
                if(tok<tokens){
                    float *o=out+(size_t)tok*out_stride+tile_off;
                    const uint8_t *act=actv+(size_t)tok*act_stride;
                    tile_q4_compute_v(o,act,buf[cur],cols);
                    tile_q4_compute_v(o+32u,act,buf[cur]+tb,cols);
                }
            } else {
                for(;tok+4u<=tokens;tok+=4u){
                    float *o=out+(size_t)tok*out_stride+tile_off;
                    const uint8_t *act=actv+(size_t)tok*act_stride;
                    tile_q4_compute_v4(o,out_stride,act,act_stride,buf[cur],cols);
                }
                for(;tok<tokens;tok++){
                    float *o=out+(size_t)tok*out_stride+tile_off;
                    const uint8_t *act=actv+(size_t)tok*act_stride;
                    tile_q4_compute_v(o,act,buf[cur],cols);
                }
            }
            if(bi+1u<nb){
                const uint32_t st=tile_dma_wait();
                outstanding=0;
                if(st) err=(int)st;
            }
        }
    } else if(tokens>1){
        tile_dma_start(ds[0],w+(size_t)t0*tb,buf[0],(unsigned)tb);
        outstanding=1;
        {
            const uint32_t st=tile_dma_wait();
            outstanding=0;
            if(st) err=(int)st;
        }
        for(unsigned t=t0;t<t1&&!err;t++){
            const unsigned cur=(t-t0)&1u;
            if(t+1u<t1){
                const unsigned nxt=cur^1u;
                tile_dma_start(ds[nxt],w+(size_t)(t+1u)*tb,buf[nxt],
                               (unsigned)tb);
                outstanding=1;
            }
            const unsigned tile_off=t*32u;
            unsigned tok=0;
            for(;tok+4u<=tokens;tok+=4u){
                float *o=out+(size_t)tok*out_stride+tile_off;
                const uint8_t *act=actv+(size_t)tok*act_stride;
                if(type==APX_Q4_K)
                    tile_q4_compute_v4(o,out_stride,act,act_stride,buf[cur],cols);
                else
                    tile_q6_compute_v4(o,out_stride,act,act_stride,buf[cur],cols);
            }
            for(;tok<tokens;tok++){
                float *o=out+(size_t)tok*out_stride+tile_off;
                const uint8_t *act=actv+(size_t)tok*act_stride;
                if(type==APX_Q4_K)
                    tile_q4_compute_v(o,act,buf[cur],cols);
                else
                    tile_q6_compute_v(o,act,buf[cur],cols);
            }
            if(t+1u<t1){
                const uint32_t st=tile_dma_wait();
                outstanding=0;
                if(st) err=(int)st;
            }
        }
    } else if(tokens==1u&&type==APX_Q4_K&&2u*tb<=APX_TILE_VTCM_BUF_BYTES){
        const unsigned ntiles=t1-t0;
        const unsigned nb=(ntiles+1u)/2u;
        const unsigned cnt0=(t0+2u<=t1)?2u:1u;
        tile_dma_start(ds[0],w+(size_t)t0*tb,buf[0],(unsigned)(cnt0*tb));
        outstanding=1;
        {
            const uint32_t st=tile_dma_wait();
            outstanding=0;
            if(st) err=(int)st;
        }
        for(unsigned bi=0;bi<nb&&!err;bi++){
            const unsigned cur=bi&1u;
            const unsigned ts=t0+2u*bi;
            const unsigned cnt=(ts+2u<=t1)?2u:1u;
            if(bi+1u<nb){
                const unsigned nxt=cur^1u;
                const unsigned ns=ts+2u;
                const unsigned ncnt=(ns+2u<=t1)?2u:1u;
                tile_dma_start(ds[nxt],w+(size_t)ns*tb,buf[nxt],
                               (unsigned)(ncnt*tb));
                outstanding=1;
            }
            float *o=out+(size_t)ts*32u;
            tile_q4_compute_v(o,actv,buf[cur],cols);
            if(cnt==2u)
                tile_q4_compute_v(o+32u,actv,buf[cur]+tb,cols);
            if(bi+1u<nb){
                const uint32_t st=tile_dma_wait();
                outstanding=0;
                if(st) err=(int)st;
            }
        }
    } else if(type==APX_Q6_K&&2u*tb<=APX_TILE_VTCM_BUF_BYTES){
        const unsigned ntiles=t1-t0;
        const unsigned nb=(ntiles+1u)/2u;
        const unsigned cnt0=(t0+2u<=t1)?2u:1u;
        tile_dma_start(ds[0],w+(size_t)t0*tb,buf[0],(unsigned)(cnt0*tb));
        outstanding=1;
        {
            const uint32_t st=tile_dma_wait();
            outstanding=0;
            if(st) err=(int)st;
        }
        for(unsigned bi=0;bi<nb&&!err;bi++){
            const unsigned cur=bi&1u;
            const unsigned ts=t0+2u*bi;
            const unsigned cnt=(ts+2u<=t1)?2u:1u;
            if(bi+1u<nb){
                const unsigned nxt=cur^1u;
                const unsigned ns=ts+2u;
                const unsigned ncnt=(ns+2u<=t1)?2u:1u;
                tile_dma_start(ds[nxt],w+(size_t)ns*tb,buf[nxt],
                               (unsigned)(ncnt*tb));
                outstanding=1;
            }
            for(unsigned t=0;t<tokens;t++){
                float *o=out+(size_t)t*out_stride+(size_t)ts*32u;
                const uint8_t *act=actv+(size_t)t*act_stride;
                if(cnt==2u)
                    tile_q6_compute_v2(o,act,buf[cur],buf[cur]+tb,cols);
                else
                    tile_q6_compute_v(o,act,buf[cur],cols);
            }
            if(bi+1u<nb){
                const uint32_t st=tile_dma_wait();
                outstanding=0;
                if(st) err=(int)st;
            }
        }
    } else {
        tile_dma_start(ds[0],w+(size_t)t0*tb,buf[0],(unsigned)tb);
        outstanding=1;
        {
            const uint32_t st=tile_dma_wait();
            outstanding=0;
            if(st) err=(int)st;
        }
        for(unsigned t=t0;t<t1&&!err;t++){
            const unsigned cur=(t-t0)&1u;
            if(t+1u<t1){
                const unsigned nxt=cur^1u;
                tile_dma_start(ds[nxt],w+(size_t)(t+1u)*tb,buf[nxt],(unsigned)tb);
                outstanding=1;
            }
            for(unsigned tok=0;tok<tokens;tok++){
                float *o=out+(size_t)tok*out_stride+(size_t)t*32u;
                const uint8_t *act=actv+(size_t)tok*act_stride;
                if(type==APX_Q4_K)
                    tile_q4_compute_v(o,act,buf[cur],cols);
                else
                    tile_q6_compute_v(o,act,buf[cur],cols);
            }
            if(t+1u<t1){
                const uint32_t st=tile_dma_wait();
                outstanding=0;
                if(st) err=(int)st;
            }
        }
    }
    if(outstanding){
        const uint32_t st=tile_dma_wait();
        if(!err&&st) err=(int)st;
    }
    return err;
}

__attribute__((visibility("hidden")))
int apx_tile_linear_vtcm(float *out,const uint8_t *actv,const uint8_t *w,
                         unsigned cols,unsigned type,unsigned first,unsigned end,
                         void *vtcm_slot,unsigned lane) {
    return apx_tile_linear_vtcm_batch(out,actv,0,w,cols,type,first,end,1,0,
                                      vtcm_slot,lane);
}

/* ---- v0.4 layout 5 (zero-bloat compact 32-row tiles + pre-transposed Q6 qh) ---- */
static inline HVX_Vector tile5_u8_byte(HVX_Vector v,unsigned idx,HVX_Vector mff) {
    return idx?Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v,8u*idx),mff):Q6_V_vand_VV(v,mff);
}
static inline HVX_Vector tile5_i8_byte(HVX_Vector v,unsigned idx) {
    return Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(v,24u-8u*idx),24u);
}

/* Returns QF32 results via pointers when caller wants register-resident SwiGLU/argmax. */
static __attribute__((noinline)) void tile5_q4_compute_v_qf(
    HVX_Vector *out_sf,const uint8_t *actv,const uint8_t *tile,unsigned cols) {
    const unsigned nb=cols/256u;
    const HVX_Vector m0f=tile_vsplat_u32(0x0f0f0f0fu);
    const HVX_Vector m3f=tile_vsplat_u32(0x3f3f3f3fu);
    const HVX_Vector m30=tile_vsplat_u32(0x30303030u);
    const HVX_Vector mff=tile_vsplat_u32(0x000000ffu);
    const HVX_Vector zero=Q6_V_vzero();
    const uint8_t *p=actv;
    HVX_Vector z=Q6_Vqf32_vadd_VsfVsf(zero,zero);
    for(unsigned b=0;b<nb;b++){
        const uint8_t *sb=tile+(size_t)b*APX_COMPACT_Q4_SB_BYTES;
        const HVX_VectorPair sp=Q6_Wsf_vcvt_Vhf(tile_load128a(sb));
        const HVX_Vector dv=Q6_V_lo_W(sp);
        const HVX_Vector mv=Q6_V_hi_W(sp);
        const HVX_Vector h0=tile_load128a(sb+128u);
        const HVX_Vector h1=tile_load128a(sb+256u);
        const HVX_Vector h2=tile_load128a(sb+384u);
        const HVX_Vector s03=Q6_V_vand_VV(h0,m3f);
        const HVX_Vector m03=Q6_V_vand_VV(h1,m3f);
        const HVX_Vector s47=Q6_V_vor_VV(Q6_V_vand_VV(h2,m0f),Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(h0,2),m30));
        const HVX_Vector m47=Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(h2,4),m0f),Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(h1,2),m30));
        for(unsigned gb=0;gb<8u;gb++){
            const HVX_Vector sv=tile5_u8_byte(gb<4u?s03:s47,gb&3u,mff);
            const HVX_Vector nv=tile5_u8_byte(gb<4u?m03:m47,gb&3u,mff);
            const HVX_Vector sf_qf=Q6_Vqf32_vmpy_VsfVsf(dv,Q6_Vsf_equals_Vw(sv));
            const HVX_Vector mn_qf=Q6_Vqf32_vmpy_VsfVsf(mv,Q6_Vsf_equals_Vw(nv));
            const uint8_t *gd=sb+512u+(size_t)gb*512u;
            HVX_Vector iacc=zero;
            for(unsigned j=0;j<4u;j++){
                const HVX_Vector raw=tile_load128a(gd+128u*j);
                iacc=Q6_Vw_vrmpyacc_VwVubVb(iacc,Q6_V_vand_VV(raw,m0f),tile_load128a(p+512u+128u*j));
                iacc=Q6_Vw_vrmpyacc_VwVubVb(iacc,Q6_Vub_vlsr_VubR(raw,4),tile_load128a(p+1024u+128u*j));
            }
            const HVX_Vector fd_qf=Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(iacc),tile_load128a(p+0u));
            const HVX_Vector bs_qf=Q6_Vqf32_vadd_VsfVsf(tile_load128a(p+128u),zero);
            z=Q6_Vqf32_vadd_Vqf32Vqf32(z,Q6_Vqf32_vmpy_Vqf32Vqf32(sf_qf,fd_qf));
            z=Q6_Vqf32_vsub_Vqf32Vqf32(z,Q6_Vqf32_vmpy_Vqf32Vqf32(mn_qf,bs_qf));
            p+=APX_TILE_VTCM_GROUP_VECS*128u;
        }
    }
    *out_sf=Q6_Vsf_equals_Vqf32(z);
}
static __attribute__((noinline)) void tile5_q4_compute_v(
    float *out,const uint8_t *actv,const uint8_t *tile,unsigned cols) {
    HVX_Vector z;
    tile5_q4_compute_v_qf(&z,actv,tile,cols);
    tile_store128a(out,z);
}

static __attribute__((noinline)) void tile5_q4_compute_v2_qf(
    HVX_Vector *out0_sf,HVX_Vector *out1_sf,const uint8_t *actv,
    const uint8_t *tile0,const uint8_t *tile1,unsigned cols) {
    const unsigned nb=cols/256u;
    const HVX_Vector m0f=tile_vsplat_u32(0x0f0f0f0fu);
    const HVX_Vector m3f=tile_vsplat_u32(0x3f3f3f3fu);
    const HVX_Vector m30=tile_vsplat_u32(0x30303030u);
    const HVX_Vector mff=tile_vsplat_u32(0x000000ffu);
    const HVX_Vector zero=Q6_V_vzero();
    const uint8_t *p=actv;
    HVX_Vector z0=Q6_Vqf32_vadd_VsfVsf(zero,zero);
    HVX_Vector z1=Q6_Vqf32_vsub_VsfVsf(zero,zero);
    __asm__("" : "+v"(z0), "+v"(z1));
    for(unsigned b=0;b<nb;b++){
        const uint8_t *sb0=tile0+(size_t)b*APX_COMPACT_Q4_SB_BYTES;
        const uint8_t *sb1=tile1+(size_t)b*APX_COMPACT_Q4_SB_BYTES;
        const HVX_VectorPair sp0=Q6_Wsf_vcvt_Vhf(tile_load128a(sb0));
        const HVX_Vector d0=Q6_V_lo_W(sp0);
        const HVX_Vector m0=Q6_V_hi_W(sp0);
        const HVX_VectorPair sp1=Q6_Wsf_vcvt_Vhf(tile_load128a(sb1));
        const HVX_Vector d1=Q6_V_lo_W(sp1);
        const HVX_Vector m1=Q6_V_hi_W(sp1);
        {
            const HVX_Vector s0 = Q6_V_vand_VV(tile_load128a(sb0+128u),m3f);
            const HVX_Vector m0v = Q6_V_vand_VV(tile_load128a(sb0+256u),m3f);
            const HVX_Vector s1 = Q6_V_vand_VV(tile_load128a(sb1+128u),m3f);
            const HVX_Vector m1v = Q6_V_vand_VV(tile_load128a(sb1+256u),m3f);
            #pragma clang loop unroll(disable)
            for(unsigned gb=0;gb<4u;gb++){
                const uint8_t *gd0=sb0+512u+(size_t)gb*512u;
                const uint8_t *gd1=sb1+512u+(size_t)gb*512u;
                HVX_Vector ia0=zero,ia1=zero;
                for(unsigned j=0;j<4u;j++){
                    const HVX_Vector ae=tile_load128a(p+512u+128u*j);
                    const HVX_Vector ao=tile_load128a(p+1024u+128u*j);
                    const HVX_Vector r0=tile_load128a(gd0+128u*j);
                    const HVX_Vector r1=tile_load128a(gd1+128u*j);
                    ia0=Q6_Vw_vrmpyacc_VwVubVb(ia0,Q6_V_vand_VV(r0,m0f),ae);
                    ia0=Q6_Vw_vrmpyacc_VwVubVb(ia0,Q6_Vub_vlsr_VubR(r0,4),ao);
                    ia1=Q6_Vw_vrmpyacc_VwVubVb(ia1,Q6_V_vand_VV(r1,m0f),ae);
                    ia1=Q6_Vw_vrmpyacc_VwVubVb(ia1,Q6_Vub_vlsr_VubR(r1,4),ao);
                }
                const HVX_Vector vax=tile_load128a(p+0u);
                const HVX_Vector vbs_qf=Q6_Vqf32_vadd_VsfVsf(tile_load128a(p+128u),zero);
                const HVX_Vector sf0=Q6_Vqf32_vmpy_VsfVsf(d0,Q6_Vsf_equals_Vw(tile5_u8_byte(s0,gb,mff)));
                const HVX_Vector mn0=Q6_Vqf32_vmpy_VsfVsf(m0,Q6_Vsf_equals_Vw(tile5_u8_byte(m0v,gb,mff)));
                z0=Q6_Vqf32_vadd_Vqf32Vqf32(z0,Q6_Vqf32_vmpy_Vqf32Vqf32(sf0,Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ia0),vax)));
                z0=Q6_Vqf32_vsub_Vqf32Vqf32(z0,Q6_Vqf32_vmpy_Vqf32Vqf32(mn0,vbs_qf));
                const HVX_Vector sf1=Q6_Vqf32_vmpy_VsfVsf(d1,Q6_Vsf_equals_Vw(tile5_u8_byte(s1,gb,mff)));
                const HVX_Vector mn1=Q6_Vqf32_vmpy_VsfVsf(m1,Q6_Vsf_equals_Vw(tile5_u8_byte(m1v,gb,mff)));
                z1=Q6_Vqf32_vadd_Vqf32Vqf32(z1,Q6_Vqf32_vmpy_Vqf32Vqf32(sf1,Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ia1),vax)));
                z1=Q6_Vqf32_vsub_Vqf32Vqf32(z1,Q6_Vqf32_vmpy_Vqf32Vqf32(mn1,vbs_qf));
                p+=APX_TILE_VTCM_GROUP_VECS*128u;
            }
        }
        {
            const HVX_Vector sh0 = tile_load128a(sb0+384u);
            const HVX_Vector s0 = Q6_V_vor_VV(Q6_V_vand_VV(sh0,m0f),
                                              Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(tile_load128a(sb0+128u),2),m30));
            const HVX_Vector m0v = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(sh0,4),m0f),
                                               Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(tile_load128a(sb0+256u),2),m30));
            const HVX_Vector sh1 = tile_load128a(sb1+384u);
            const HVX_Vector s1 = Q6_V_vor_VV(Q6_V_vand_VV(sh1,m0f),
                                              Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(tile_load128a(sb1+128u),2),m30));
            const HVX_Vector m1v = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(sh1,4),m0f),
                                               Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(tile_load128a(sb1+256u),2),m30));
            #pragma clang loop unroll(disable)
            for(unsigned idx=0;idx<4u;idx++){
                const unsigned gb=4u+idx;
                const uint8_t *gd0=sb0+512u+(size_t)gb*512u;
                const uint8_t *gd1=sb1+512u+(size_t)gb*512u;
                HVX_Vector ia0=zero,ia1=zero;
                for(unsigned j=0;j<4u;j++){
                    const HVX_Vector ae=tile_load128a(p+512u+128u*j);
                    const HVX_Vector ao=tile_load128a(p+1024u+128u*j);
                    const HVX_Vector r0=tile_load128a(gd0+128u*j);
                    const HVX_Vector r1=tile_load128a(gd1+128u*j);
                    ia0=Q6_Vw_vrmpyacc_VwVubVb(ia0,Q6_V_vand_VV(r0,m0f),ae);
                    ia0=Q6_Vw_vrmpyacc_VwVubVb(ia0,Q6_Vub_vlsr_VubR(r0,4),ao);
                    ia1=Q6_Vw_vrmpyacc_VwVubVb(ia1,Q6_V_vand_VV(r1,m0f),ae);
                    ia1=Q6_Vw_vrmpyacc_VwVubVb(ia1,Q6_Vub_vlsr_VubR(r1,4),ao);
                }
                const HVX_Vector vax=tile_load128a(p+0u);
                const HVX_Vector vbs_qf=Q6_Vqf32_vadd_VsfVsf(tile_load128a(p+128u),zero);
                const HVX_Vector sf0=Q6_Vqf32_vmpy_VsfVsf(d0,Q6_Vsf_equals_Vw(tile5_u8_byte(s0,idx,mff)));
                const HVX_Vector mn0=Q6_Vqf32_vmpy_VsfVsf(m0,Q6_Vsf_equals_Vw(tile5_u8_byte(m0v,idx,mff)));
                z0=Q6_Vqf32_vadd_Vqf32Vqf32(z0,Q6_Vqf32_vmpy_Vqf32Vqf32(sf0,Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ia0),vax)));
                z0=Q6_Vqf32_vsub_Vqf32Vqf32(z0,Q6_Vqf32_vmpy_Vqf32Vqf32(mn0,vbs_qf));
                const HVX_Vector sf1=Q6_Vqf32_vmpy_VsfVsf(d1,Q6_Vsf_equals_Vw(tile5_u8_byte(s1,idx,mff)));
                const HVX_Vector mn1=Q6_Vqf32_vmpy_VsfVsf(m1,Q6_Vsf_equals_Vw(tile5_u8_byte(m1v,idx,mff)));
                z1=Q6_Vqf32_vadd_Vqf32Vqf32(z1,Q6_Vqf32_vmpy_Vqf32Vqf32(sf1,Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ia1),vax)));
                z1=Q6_Vqf32_vsub_Vqf32Vqf32(z1,Q6_Vqf32_vmpy_Vqf32Vqf32(mn1,vbs_qf));
                p+=APX_TILE_VTCM_GROUP_VECS*128u;
            }
        }
    }
    *out0_sf=Q6_Vsf_equals_Vqf32(z0);
    *out1_sf=Q6_Vsf_equals_Vqf32(z1);
}
static __attribute__((noinline)) void tile5_q4_compute_v2(
    float *out,const uint8_t *actv,const uint8_t *tile0,const uint8_t *tile1,unsigned cols) {
    HVX_Vector z0,z1;
    tile5_q4_compute_v2_qf(&z0,&z1,actv,tile0,tile1,cols);
    tile_store128a(out,z0);
    tile_store128a(out+32u,z1);
}

#define TILE5_Q6_HALF_QF(TB_PTR,ZQF,SFQF,CV,AE0,AO0,AE1,AO1) do { \
    const HVX_Vector tL0_=tile_load128a((TB_PTR)); \
    const HVX_Vector tL1_=tile_load128a((TB_PTR)+128u); \
    const HVX_Vector tHv_=tile_load128a((TB_PTR)+256u); /* pre-transposed */ \
    HVX_Vector tia_=zero; \
    tia_=Q6_Vw_vrmpyacc_VwVubVb(tia_,Q6_V_vor_VV(Q6_V_vand_VV(tL0_,m0f),Q6_V_vand_VV(Q6_Vw_vasl_VwR(tHv_,4),m30)),(AE0)); \
    tia_=Q6_Vw_vrmpyacc_VwVubVb(tia_,Q6_V_vor_VV(Q6_Vub_vlsr_VubR(tL0_,4),Q6_V_vand_VV(Q6_Vw_vasl_VwR(tHv_,2),m30)),(AO0)); \
    tia_=Q6_Vw_vrmpyacc_VwVubVb(tia_,Q6_V_vor_VV(Q6_V_vand_VV(tL1_,m0f),Q6_V_vand_VV(tHv_,m30)),(AE1)); \
    tia_=Q6_Vw_vrmpyacc_VwVubVb(tia_,Q6_V_vor_VV(Q6_Vub_vlsr_VubR(tL1_,4),Q6_V_vand_VV(Q6_Vub_vlsr_VubR(tHv_,2),m30)),(AO1)); \
    const HVX_Vector tfd_=Q6_Vqf32_vsub_VsfVsf(Q6_Vsf_equals_Vw(tia_),(CV)); \
    (ZQF)=Q6_Vqf32_vadd_Vqf32Vqf32((ZQF),Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32((SFQF),vax_qf),tfd_)); \
} while(0)

static __attribute__((noinline)) void tile5_q6_compute_v_qf(
    HVX_Vector *out_sf,const uint8_t *actv,const uint8_t *tile,unsigned cols) {
    const unsigned np=cols/512u;
    const HVX_Vector m0f=tile_vsplat_u32(0x0f0f0f0fu);
    const HVX_Vector m30=tile_vsplat_u32(0x30303030u);
    const HVX_Vector zero=Q6_V_vzero();
    const uint8_t *p=actv;
    HVX_Vector z=Q6_Vqf32_vadd_VsfVsf(zero,zero);
    for(unsigned pr=0;pr<np;pr++){
        const uint8_t *pd=tile+(size_t)pr*APX_COMPACT_Q6_PAIR_BYTES;
        const HVX_VectorPair dp=Q6_Wsf_vcvt_Vhf(tile_load128a(pd));
        const HVX_Vector dpair[2]={Q6_V_lo_W(dp),Q6_V_hi_W(dp)};
        for(unsigned s=0;s<2u;s++){
            const HVX_Vector dv=dpair[s];
            const uint8_t *sd=pd+128u+(size_t)s*APX_COMPACT_Q6_SB_BYTES;
            for(unsigned gb=0;gb<8u;gb++){
                const HVX_Vector scw=tile_load128a(sd+(size_t)(gb>>1)*128u);
                const unsigned bi=(gb&1u)*2u;
                const HVX_Vector sf0=Q6_Vqf32_vmpy_VsfVsf(dv,Q6_Vsf_equals_Vw(tile5_i8_byte(scw,bi)));
                const HVX_Vector sf1=Q6_Vqf32_vmpy_VsfVsf(dv,Q6_Vsf_equals_Vw(tile5_i8_byte(scw,bi+1u)));
                const HVX_Vector vax_qf=Q6_Vqf32_vadd_VsfVsf(tile_load128a(p+0u),zero);
                const uint8_t *gb_ptr=sd+512u+(size_t)(2u*gb)*384u;
                TILE5_Q6_HALF_QF(gb_ptr,z,sf0,tile_load128a(p+256u),
                                 tile_load128a(p+512u),tile_load128a(p+1024u),
                                 tile_load128a(p+640u),tile_load128a(p+1152u));
                TILE5_Q6_HALF_QF(gb_ptr+384u,z,sf1,tile_load128a(p+384u),
                                 tile_load128a(p+768u),tile_load128a(p+1280u),
                                 tile_load128a(p+896u),tile_load128a(p+1408u));
                p+=APX_TILE_VTCM_GROUP_VECS*128u;
            }
        }
    }
    *out_sf=Q6_Vsf_equals_Vqf32(z);
}
static __attribute__((noinline)) void tile5_q6_compute_v(
    float *out,const uint8_t *actv,const uint8_t *tile,unsigned cols) {
    HVX_Vector z;
    tile5_q6_compute_v_qf(&z,actv,tile,cols);
    tile_store128a(out,z);
}

#define TILE5_Q6_TERM_QF(TB_PTR,OUT_QF,SFQF,CV,AE0,AO0,AE1,AO1) do { \
    const HVX_Vector tL0_=tile_load128a((TB_PTR)); \
    const HVX_Vector tL1_=tile_load128a((TB_PTR)+128u); \
    const HVX_Vector tHv_=tile_load128a((TB_PTR)+256u); /* pre-transposed */ \
    HVX_Vector tia_=zero; \
    tia_=Q6_Vw_vrmpyacc_VwVubVb(tia_,Q6_V_vor_VV(Q6_V_vand_VV(tL0_,m0f),Q6_V_vand_VV(Q6_Vw_vasl_VwR(tHv_,4),m30)),(AE0)); \
    tia_=Q6_Vw_vrmpyacc_VwVubVb(tia_,Q6_V_vor_VV(Q6_Vub_vlsr_VubR(tL0_,4),Q6_V_vand_VV(Q6_Vw_vasl_VwR(tHv_,2),m30)),(AO0)); \
    tia_=Q6_Vw_vrmpyacc_VwVubVb(tia_,Q6_V_vor_VV(Q6_V_vand_VV(tL1_,m0f),Q6_V_vand_VV(tHv_,m30)),(AE1)); \
    tia_=Q6_Vw_vrmpyacc_VwVubVb(tia_,Q6_V_vor_VV(Q6_Vub_vlsr_VubR(tL1_,4),Q6_V_vand_VV(Q6_Vub_vlsr_VubR(tHv_,2),m30)),(AO1)); \
    const HVX_Vector tfd_=Q6_Vqf32_vsub_VsfVsf(Q6_Vsf_equals_Vw(tia_),(CV)); \
    (OUT_QF)=Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32((SFQF),vax_qf),tfd_); \
} while(0)

static __attribute__((noinline)) void tile5_q6_compute_v2_qf(
    HVX_Vector *out0_sf,HVX_Vector *out1_sf,const uint8_t *actv,
    const uint8_t *tile0,const uint8_t *tile1,unsigned cols) {
    const unsigned np=cols/512u;
    const HVX_Vector m0f=tile_vsplat_u32(0x0f0f0f0fu);
    const HVX_Vector m30=tile_vsplat_u32(0x30303030u);
    const HVX_Vector zero=Q6_V_vzero();
    const uint8_t *p=actv;
    HVX_Vector z0=zero;
    HVX_Vector z1=zero;
    for(unsigned pr=0;pr<np;pr++){
        const uint8_t *pd0=tile0+(size_t)pr*APX_COMPACT_Q6_PAIR_BYTES;
        const uint8_t *pd1=tile1+(size_t)pr*APX_COMPACT_Q6_PAIR_BYTES;
        /* Hoist d0/d1 out of gb loop (was reloaded & converted 16x per superblock!). */
        const HVX_VectorPair dp0=Q6_Wsf_vcvt_Vhf(tile_load128a(pd0));
        const HVX_VectorPair dp1=Q6_Wsf_vcvt_Vhf(tile_load128a(pd1));
        for(unsigned s=0;s<2u;s++){
            const HVX_Vector d0=s?Q6_V_hi_W(dp0):Q6_V_lo_W(dp0);
            const HVX_Vector d1=s?Q6_V_hi_W(dp1):Q6_V_lo_W(dp1);
            const uint8_t *sd0=pd0+128u+(size_t)s*APX_COMPACT_Q6_SB_BYTES;
            const uint8_t *sd1=pd1+128u+(size_t)s*APX_COMPACT_Q6_SB_BYTES;
            #pragma clang loop unroll(disable)
            for(unsigned gb=0;gb<8u;gb++){
                const HVX_Vector vax_qf=Q6_Vqf32_vadd_VsfVsf(tile_load128a(p+0u),zero);
                const HVX_Vector scw0=tile_load128a(sd0+(size_t)(gb>>1)*128u);
                const HVX_Vector scw1=tile_load128a(sd1+(size_t)(gb>>1)*128u);
                const unsigned bi=(gb&1u)*2u;
                const uint8_t *gp0=sd0+512u+(size_t)(2u*gb)*384u;
                const uint8_t *gp1=sd1+512u+(size_t)(2u*gb)*384u;
                {
                    const HVX_Vector ae0=tile_load128a(p+512u),ao0=tile_load128a(p+1024u);
                    const HVX_Vector ae1=tile_load128a(p+640u),ao1=tile_load128a(p+1152u);
                    const HVX_Vector cv=tile_load128a(p+256u);
                    const HVX_Vector sf0=Q6_Vqf32_vmpy_VsfVsf(d0,Q6_Vsf_equals_Vw(tile5_i8_byte(scw0,bi)));
                    HVX_Vector t0a,t1a;
                    TILE5_Q6_TERM_QF(gp0,t0a,sf0,cv,ae0,ao0,ae1,ao1);
                    z0=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t0a,z0));
                    const HVX_Vector sf1=Q6_Vqf32_vmpy_VsfVsf(d1,Q6_Vsf_equals_Vw(tile5_i8_byte(scw1,bi)));
                    TILE5_Q6_TERM_QF(gp1,t1a,sf1,cv,ae0,ao0,ae1,ao1);
                    z1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t1a,z1));
                }
                {
                    const HVX_Vector ae0=tile_load128a(p+768u),ao0=tile_load128a(p+1280u);
                    const HVX_Vector ae1=tile_load128a(p+896u),ao1=tile_load128a(p+1408u);
                    const HVX_Vector cv=tile_load128a(p+384u);
                    const HVX_Vector sf0=Q6_Vqf32_vmpy_VsfVsf(d0,Q6_Vsf_equals_Vw(tile5_i8_byte(scw0,bi+1u)));
                    HVX_Vector t0b,t1b;
                    TILE5_Q6_TERM_QF(gp0+384u,t0b,sf0,cv,ae0,ao0,ae1,ao1);
                    z0=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t0b,z0));
                    const HVX_Vector sf1=Q6_Vqf32_vmpy_VsfVsf(d1,Q6_Vsf_equals_Vw(tile5_i8_byte(scw1,bi+1u)));
                    TILE5_Q6_TERM_QF(gp1+384u,t1b,sf1,cv,ae0,ao0,ae1,ao1);
                    z1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t1b,z1));
                }
                p+=APX_TILE_VTCM_GROUP_VECS*128u;
            }
        }
    }
    *out0_sf=z0;
    *out1_sf=z1;
}
static __attribute__((noinline)) void tile5_q6_compute_v2(
    float *out,const uint8_t *actv,const uint8_t *tile0,const uint8_t *tile1,unsigned cols) {
    HVX_Vector z0,z1;
    tile5_q6_compute_v2_qf(&z0,&z1,actv,tile0,tile1,cols);
    tile_store128a(out,z0);
    tile_store128a(out+32u,z1);
}
#undef TILE5_Q6_TERM_QF
#undef TILE5_Q6_HALF_QF

__attribute__((visibility("hidden")))
int apx_compact_linear_vtcm_batch(float *out,const uint8_t *actv,uint32_t act_stride,
                                  const uint8_t *w,unsigned cols,unsigned type,
                                  unsigned first,unsigned end,unsigned tokens,
                                  unsigned out_stride,void *vtcm_slot,unsigned lane) {
    if(lane>=APX_TILE_MAX_LANES||first>end||first%32u||end%32u) return -1;
    if(first==end) return 0;
    const size_t tb=apx_compact_tile_bytes(type,cols);
    if(!tb||tb>APX_TILE_VTCM_BUF_BYTES) return -2;
    if(!tokens||tokens>32u) return -1;
    if(((uintptr_t)w&127u)||((uintptr_t)vtcm_slot&127u)||
       ((uintptr_t)out&127u)||((uintptr_t)actv&127u)) return -3;
    if(tokens>1&&((out_stride%32u)||(act_stride%128u))) return -3;
    uint8_t *buf[2]={(uint8_t *)vtcm_slot,
                     (uint8_t *)vtcm_slot+APX_TILE_VTCM_BUF_BYTES};
    struct apx_tile_udma_desc *ds[2]={&g_apx_tile_dma_desc[lane][0],
                                      &g_apx_tile_dma_desc[lane][1]};
    const unsigned t0=first/32u,t1=end/32u;
    int err=0,outstanding=0;
    if(2u*tb<=APX_TILE_VTCM_BUF_BYTES){
        const unsigned ntiles=t1-t0;
        const unsigned nb=(ntiles+1u)/2u;
        const unsigned cnt0=(t0+2u<=t1)?2u:1u;
        tile_dma_start(ds[0],w+(size_t)t0*tb,buf[0],(unsigned)(cnt0*tb));
        outstanding=1;
        {
            const uint32_t st=tile_dma_wait();
            outstanding=0;
            if(st) err=(int)st;
        }
        for(unsigned bi=0;bi<nb&&!err;bi++){
            const unsigned cur=bi&1u;
            const unsigned ts=t0+2u*bi;
            const unsigned cnt=(ts+2u<=t1)?2u:1u;
            if(bi+1u<nb){
                const unsigned nxt=cur^1u;
                const unsigned ns=ts+2u;
                const unsigned ncnt=(ns+2u<=t1)?2u:1u;
                tile_dma_start(ds[nxt],w+(size_t)ns*tb,buf[nxt],(unsigned)(ncnt*tb));
                outstanding=1;
            }
            for(unsigned t=0;t<tokens;t++){
                float *o=out+(size_t)t*out_stride+(size_t)ts*32u;
                const uint8_t *act=actv+(size_t)t*act_stride;
                if(type==APX_Q4_K){
                    if(cnt==2u) tile5_q4_compute_v2(o,act,buf[cur],buf[cur]+tb,cols);
                    else tile5_q4_compute_v(o,act,buf[cur],cols);
                } else {
                    if(cnt==2u) tile5_q6_compute_v2(o,act,buf[cur],buf[cur]+tb,cols);
                    else tile5_q6_compute_v(o,act,buf[cur],cols);
                }
            }
            if(bi+1u<nb){
                const uint32_t st=tile_dma_wait();
                outstanding=0;
                if(st) err=(int)st;
            }
        }
    } else {
        tile_dma_start(ds[0],w+(size_t)t0*tb,buf[0],(unsigned)tb);
        outstanding=1;
        {
            const uint32_t st=tile_dma_wait();
            outstanding=0;
            if(st) err=(int)st;
        }
        for(unsigned t=t0;t<t1&&!err;t++){
            const unsigned cur=(t-t0)&1u;
            if(t+1u<t1){
                const unsigned nxt=cur^1u;
                tile_dma_start(ds[nxt],w+(size_t)(t+1u)*tb,buf[nxt],(unsigned)tb);
                outstanding=1;
            }
            for(unsigned tok=0;tok<tokens;tok++){
                float *o=out+(size_t)tok*out_stride+(size_t)t*32u;
                const uint8_t *act=actv+(size_t)tok*act_stride;
                if(type==APX_Q4_K) tile5_q4_compute_v(o,act,buf[cur],cols);
                else tile5_q6_compute_v(o,act,buf[cur],cols);
            }
            if(t+1u<t1){
                const uint32_t st=tile_dma_wait();
                outstanding=0;
                if(st) err=(int)st;
            }
        }
    }
    if(outstanding){
        const uint32_t st=tile_dma_wait();
        if(!err&&st) err=(int)st;
    }
    return err;
}

static inline void tile_run_pack_hook(const struct apx_tile_pack_hook *hook) {
    if (!hook) return;
    if (hook->w_rms)
        apx_tile_rms_pack_vtcm_flat(hook->x, hook->w_rms, hook->rms_r, hook->cols,
                                    hook->act_dst, hook->u0, hook->u1,
                                    hook->layout, hook->need_q6);
    else
        apx_tile_pack_vtcm_flat_ex(hook->x, hook->cols, hook->act_dst,
                                   apx_tile_act_bytes(hook->cols), 1u, 0u,
                                   hook->u0, hook->u1, hook->layout, hook->need_q6);
    __asm__ volatile("syncht" ::: "memory");
    if (hook->done_cnt && hook->total_lanes > 1u) {
        __atomic_add_fetch(hook->done_cnt, 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(hook->done_cnt, __ATOMIC_ACQUIRE) < hook->total_lanes) {
#if defined(__hexagon__)
            __asm__ volatile("pause(#16)" ::: "memory");
#endif
        }
    }
}
static inline void tile_amax_update_vec(HVX_Vector v, uint32_t start,
                                        HVX_Vector *best_v, HVX_Vector *best_i,
                                        HVX_Vector *bad_acc, int *inited) {
    static const _Alignas(128) uint32_t lane_seq[32] = {
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    };
    const HVX_Vector exp_mask = Q6_V_vsplat_R((int)0x7f800000u);
    const HVX_Vector cur_i = Q6_Vw_vadd_VwVw(tile_load128a(lane_seq), Q6_V_vsplat_R((int)start));
    const HVX_VectorPred is_bad = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, exp_mask), exp_mask);
    if (!*inited) {
        *best_v = v;
        *best_i = cur_i;
        *bad_acc = Q6_V_vmux_QVV(is_bad, exp_mask, Q6_V_vzero());
        *inited = 1;
        return;
    }
    *bad_acc = Q6_V_vmux_QVV(is_bad, exp_mask, *bad_acc);
    const HVX_VectorPred is_gt = Q6_Q_vcmp_gt_VsfVsf(v, *best_v);
    *best_v = Q6_V_vmux_QVV(is_gt, v, *best_v);
    *best_i = Q6_V_vmux_QVV(is_gt, cur_i, *best_i);
}
static inline void tile_amax_finalize(HVX_Vector best_v, HVX_Vector best_i,
                                      HVX_Vector bad_acc, int inited,
                                      struct apx_tile_argmax_out *out) {
    if (!inited) {
        out->idx = 0u; out->val = -3.402823466e+38f; out->bad = 0; return;
    }
    _Alignas(128) uint32_t bad32[32], idx32[32];
    _Alignas(128) float val32[32];
    __builtin_memcpy(bad32, &bad_acc, 128);
    __builtin_memcpy(val32, &best_v, 128);
    __builtin_memcpy(idx32, &best_i, 128);
    uint32_t bad_or = 0u;
    for (unsigned j = 0; j < 32u; ++j) bad_or |= bad32[j];
    if (bad_or) { out->bad = 5; return; }
    uint32_t bi = idx32[0];
    float bv = val32[0];
    for (unsigned j = 1u; j < 32u; ++j) {
        if (val32[j] > bv || (val32[j] == bv && idx32[j] < bi)) {
            bv = val32[j];
            bi = idx32[j];
        }
    }
    out->idx = bi;
    out->val = bv;
    out->bad = 0;
}

__attribute__((visibility("hidden")))
int apx_compact_linear_vtcm_ex(float *out,const uint8_t *actv,const uint8_t *w,
                               unsigned cols,unsigned type,unsigned first,unsigned end,
                               void *vtcm_slot,unsigned lane,
                               const struct apx_tile_pack_hook *hook,
                               struct apx_tile_argmax_out *amax_out) {
    if(lane>=APX_TILE_MAX_LANES||first>end||first%32u||end%32u) return -1;
    if(first==end){ tile_run_pack_hook(hook); if(amax_out) tile_amax_finalize(Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero(),0,amax_out); return 0; }
    const size_t tb=apx_compact_tile_bytes(type,cols);
    if(!tb||tb>APX_TILE_VTCM_BUF_BYTES) return -2;
    if(((uintptr_t)w&127u)||((uintptr_t)vtcm_slot&127u)||
       ((uintptr_t)out&127u)||((uintptr_t)actv&127u)) return -3;
    uint8_t *buf[2]={(uint8_t *)vtcm_slot,
                     (uint8_t *)vtcm_slot+APX_TILE_VTCM_BUF_BYTES};
    struct apx_tile_udma_desc *ds[2]={&g_apx_tile_dma_desc[lane][0],
                                      &g_apx_tile_dma_desc[lane][1]};
    const unsigned t0=first/32u,t1=end/32u;
    int err=0,outstanding=0,am_inited=0;
    HVX_Vector am_v=Q6_V_vzero(),am_i=Q6_V_vzero(),am_bad=Q6_V_vzero();
    if(2u*tb<=APX_TILE_VTCM_BUF_BYTES){
        const unsigned ntiles=t1-t0;
        const unsigned nb=(ntiles+1u)/2u;
        const unsigned cnt0=(t0+2u<=t1)?2u:1u;
        tile_dma_start(ds[0],w+(size_t)t0*tb,buf[0],(unsigned)(cnt0*tb));
        outstanding=1;
        tile_run_pack_hook(hook);
        {
            const uint32_t st=tile_dma_wait();
            outstanding=0;
            if(st) err=(int)st;
        }
        for(unsigned bi=0;bi<nb&&!err;bi++){
            const unsigned cur=bi&1u;
            const unsigned ts=t0+2u*bi;
            const unsigned cnt=(ts+2u<=t1)?2u:1u;
            if(bi+1u<nb){
                const unsigned nxt=cur^1u;
                const unsigned ns=ts+2u;
                const unsigned ncnt=(ns+2u<=t1)?2u:1u;
                tile_dma_start(ds[nxt],w+(size_t)ns*tb,buf[nxt],(unsigned)(ncnt*tb));
                outstanding=1;
            }
            if(amax_out){
                HVX_Vector z0,z1;
                if(type==APX_Q4_K){
                    if(cnt==2u) tile5_q4_compute_v2_qf(&z0,&z1,actv,buf[cur],buf[cur]+tb,cols);
                    else tile5_q4_compute_v_qf(&z0,actv,buf[cur],cols);
                } else {
                    if(cnt==2u) tile5_q6_compute_v2_qf(&z0,&z1,actv,buf[cur],buf[cur]+tb,cols);
                    else tile5_q6_compute_v_qf(&z0,actv,buf[cur],cols);
                }
                tile_amax_update_vec(z0,ts*32u,&am_v,&am_i,&am_bad,&am_inited);
                if(cnt==2u) tile_amax_update_vec(z1,(ts+1u)*32u,&am_v,&am_i,&am_bad,&am_inited);
            } else {
                float *o=out+(size_t)ts*32u;
                if(type==APX_Q4_K){
                    if(cnt==2u) tile5_q4_compute_v2(o,actv,buf[cur],buf[cur]+tb,cols);
                    else tile5_q4_compute_v(o,actv,buf[cur],cols);
                } else {
                    if(cnt==2u) tile5_q6_compute_v2(o,actv,buf[cur],buf[cur]+tb,cols);
                    else tile5_q6_compute_v(o,actv,buf[cur],cols);
                }
            }
            if(bi+1u<nb){
                const uint32_t st=tile_dma_wait();
                outstanding=0;
                if(st) err=(int)st;
            }
        }
    } else {
        tile_dma_start(ds[0],w+(size_t)t0*tb,buf[0],(unsigned)tb);
        outstanding=1;
        tile_run_pack_hook(hook);
        {
            const uint32_t st=tile_dma_wait();
            outstanding=0;
            if(st) err=(int)st;
        }
        for(unsigned t=t0;t<t1&&!err;t++){
            const unsigned cur=(t-t0)&1u;
            if(t+1u<t1){
                const unsigned nxt=cur^1u;
                tile_dma_start(ds[nxt],w+(size_t)(t+1u)*tb,buf[nxt],(unsigned)tb);
                outstanding=1;
            }
            if(amax_out){
                HVX_Vector z0;
                if(type==APX_Q4_K) tile5_q4_compute_v_qf(&z0,actv,buf[cur],cols);
                else tile5_q6_compute_v_qf(&z0,actv,buf[cur],cols);
                tile_amax_update_vec(z0,t*32u,&am_v,&am_i,&am_bad,&am_inited);
            } else {
                float *o=out+(size_t)t*32u;
                if(type==APX_Q4_K) tile5_q4_compute_v(o,actv,buf[cur],cols);
                else tile5_q6_compute_v(o,actv,buf[cur],cols);
            }
            if(t+1u<t1){
                const uint32_t st=tile_dma_wait();
                outstanding=0;
                if(st) err=(int)st;
            }
        }
    }
    if(outstanding){
        const uint32_t st=tile_dma_wait();
        if(!err&&st) err=(int)st;
    }
    if(amax_out&&!err) tile_amax_finalize(am_v,am_i,am_bad,am_inited,amax_out);
    return err;
}

static inline void tile_dma_start_pair(struct apx_tile_udma_desc *d0,
                                       struct apx_tile_udma_desc *d1,
                                       const void *src0,void *dst0,unsigned bytes0,
                                       const void *src1,void *dst1,unsigned bytes1) {
    d0->next=d1;
    d0->flags=(bytes0&0xffffffu)|(1u<<28)|(1u<<29);
    d0->src=(void *)(uintptr_t)src0;
    d0->dst=dst0;
    d1->next=NULL;
    d1->flags=(bytes1&0xffffffu)|(1u<<28)|(1u<<29);
    d1->src=(void *)(uintptr_t)src1;
    d1->dst=dst1;
    __asm__ volatile("dccleana(%0)\n\tdccleana(%1)\n\tsyncht\n\t"
                     :: "r"(d0), "r"(d1) : "memory");
    __asm__ __volatile__("" ::: "memory");
    Q6_dmstart_A((void *)(uintptr_t)d0);
    __asm__ __volatile__("" ::: "memory");
}

static struct apx_tile_udma_desc
    g_apx_tile_dma_desc_gu[APX_TILE_MAX_LANES][2][2] __attribute__((aligned(128)));

__attribute__((visibility("hidden")))
int apx_compact_gate_up_swiglu_pack(uint8_t *act_down,const uint8_t *act_in,
                                    const uint8_t *w_gate,const uint8_t *w_up,
                                    unsigned cols,unsigned first,unsigned end,
                                    void *vtcm_slot,unsigned lane,int down_need_q6,
                                    const struct apx_tile_pack_hook *hook) {
    if(lane>=APX_TILE_MAX_LANES||first>end||first%32u||end%32u) return -1;
    if(first==end){ tile_run_pack_hook(hook); return 0; }
    const size_t tb=apx_compact_tile_bytes(APX_Q4_K,cols);
    /* Two gate + two up tiles must fit in one half of the double buffer. */
    if(!tb||4u*tb>APX_TILE_VTCM_BUF_BYTES) return -2;
    if(((uintptr_t)w_gate&127u)||((uintptr_t)w_up&127u)||
       ((uintptr_t)vtcm_slot&127u)||((uintptr_t)act_in&127u)||
       ((uintptr_t)act_down&127u)) return -3;
    uint8_t *buf[2]={(uint8_t *)vtcm_slot,
                     (uint8_t *)vtcm_slot+APX_TILE_VTCM_BUF_BYTES};
    const unsigned t0=first/32u,t1=end/32u;
    const unsigned ntiles=t1-t0;
    const unsigned nb=(ntiles+1u)/2u;
    const unsigned cnt0=(t0+2u<=t1)?2u:1u;
    const unsigned up_off=(unsigned)(2u*tb);
    int err=0,outstanding=0;
    tile_dma_start_pair(&g_apx_tile_dma_desc_gu[lane][0][0],
                        &g_apx_tile_dma_desc_gu[lane][0][1],
                        w_gate+(size_t)t0*tb,buf[0],(unsigned)(cnt0*tb),
                        w_up+(size_t)t0*tb,buf[0]+up_off,(unsigned)(cnt0*tb));
    outstanding=1;
    tile_run_pack_hook(hook);
    {
        const uint32_t st=tile_dma_wait();
        outstanding=0;
        if(st) err=(int)st;
    }
    for(unsigned bi=0;bi<nb&&!err;bi++){
        const unsigned cur=bi&1u;
        const unsigned ts=t0+2u*bi;
        const unsigned cnt=(ts+2u<=t1)?2u:1u;
        if(bi+1u<nb){
            const unsigned nxt=cur^1u;
            const unsigned ns=ts+2u;
            const unsigned ncnt=(ns+2u<=t1)?2u:1u;
            tile_dma_start_pair(&g_apx_tile_dma_desc_gu[lane][nxt][0],
                                &g_apx_tile_dma_desc_gu[lane][nxt][1],
                                w_gate+(size_t)ns*tb,buf[nxt],(unsigned)(ncnt*tb),
                                w_up+(size_t)ns*tb,buf[nxt]+up_off,(unsigned)(ncnt*tb));
            outstanding=1;
        }
        HVX_Vector g0,g1,u0,u1;
        if(cnt==2u){
            tile5_q4_compute_v2_qf(&g0,&g1,act_in,buf[cur],buf[cur]+tb,cols);
            tile5_q4_compute_v2_qf(&u0,&u1,act_in,buf[cur]+up_off,buf[cur]+up_off+tb,cols);
            tile_pack_group_vec(swiglu_qf32_vec(g0,u0),act_down,ts,5u,down_need_q6);
            tile_pack_group_vec(swiglu_qf32_vec(g1,u1),act_down,ts+1u,5u,down_need_q6);
        } else {
            tile5_q4_compute_v_qf(&g0,act_in,buf[cur],cols);
            tile5_q4_compute_v_qf(&u0,act_in,buf[cur]+up_off,cols);
            tile_pack_group_vec(swiglu_qf32_vec(g0,u0),act_down,ts,5u,down_need_q6);
        }
        if(bi+1u<nb){
            const uint32_t st=tile_dma_wait();
            outstanding=0;
            if(st) err=(int)st;
        }
    }
    if(outstanding){
        const uint32_t st=tile_dma_wait();
        if(!err&&st) err=(int)st;
    }
    return err;
}

__attribute__((visibility("hidden")))
int apx_compact_linear_vtcm(float *out,const uint8_t *actv,const uint8_t *w,
                            unsigned cols,unsigned type,unsigned first,unsigned end,
                            void *vtcm_slot,unsigned lane) {
    return apx_compact_linear_vtcm_ex(out,actv,w,cols,type,first,end,
                                      vtcm_slot,lane,NULL,NULL);
}
#endif

int apx_argmax_f32_range(const float *x, unsigned start, unsigned end,
                         uint32_t *out_idx, float *out_val) {
    if (!x || start >= end || !out_idx || !out_val) return 1;
#if defined(APX_HVX)
    if (end - start >= 32u) {
        static const _Alignas(128) uint32_t lane_seq[32] = {
            0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
            16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        };
        const HVX_Vector exp_mask = Q6_V_vsplat_R((int)0x7f800000u);
        const HVX_Vector step32 = Q6_V_vsplat_R(32);
        HVX_Vector cur_i = Q6_Vw_vadd_VwVw(loadu128(lane_seq), Q6_V_vsplat_R((int)start));
        HVX_Vector best_v = loadu128(x + start);
        HVX_Vector best_i = cur_i;
        HVX_VectorPred bad_q = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(best_v, exp_mask), exp_mask);
        HVX_Vector bad_acc = Q6_V_vmux_QVV(bad_q, exp_mask, Q6_V_vzero());
        unsigned k = start + 32u;
        for (; k + 32u <= end; k += 32u) {
            cur_i = Q6_Vw_vadd_VwVw(cur_i, step32);
            const HVX_Vector v = loadu128(x + k);
            const HVX_VectorPred is_bad = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, exp_mask), exp_mask);
            bad_acc = Q6_V_vmux_QVV(is_bad, exp_mask, bad_acc);
            const HVX_VectorPred is_gt = Q6_Q_vcmp_gt_VsfVsf(v, best_v);
            best_v = Q6_V_vmux_QVV(is_gt, v, best_v);
            best_i = Q6_V_vmux_QVV(is_gt, cur_i, best_i);
        }
        _Alignas(128) uint32_t bad32[32], idx32[32];
        _Alignas(128) float val32[32];
        __builtin_memcpy(bad32, &bad_acc, 128);
        __builtin_memcpy(val32, &best_v, 128);
        __builtin_memcpy(idx32, &best_i, 128);
        uint32_t bad_or = 0u;
        for (unsigned j = 0; j < 32u; ++j) bad_or |= bad32[j];
        if (bad_or) return 5;
        uint32_t bi = idx32[0];
        float bv = val32[0];
        for (unsigned j = 1u; j < 32u; ++j) {
            if (val32[j] > bv || (val32[j] == bv && idx32[j] < bi)) {
                bv = val32[j];
                bi = idx32[j];
            }
        }
        for (; k < end; ++k) {
            uint32_t bits;
            memcpy(&bits, &x[k], 4);
            if ((bits & 0x7f800000u) == 0x7f800000u) return 5;
            if (x[k] > bv) { bv = x[k]; bi = k; }
        }
        *out_idx = bi;
        *out_val = bv;
        return 0;
    }
#endif
    uint32_t bits0;
    memcpy(&bits0, &x[start], 4);
    if ((bits0 & 0x7f800000u) == 0x7f800000u) return 5;
    uint32_t bi = start;
    float bv = x[start];
    for (unsigned k = start + 1u; k < end; ++k) {
        uint32_t bits;
        memcpy(&bits, &x[k], 4);
        if ((bits & 0x7f800000u) == 0x7f800000u) return 5;
        if (x[k] > bv) { bv = x[k]; bi = k; }
    }
    *out_idx = bi;
    *out_val = bv;
    return 0;
}
