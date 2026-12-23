#ifndef APX_GQA_DECODE_D3_H
#define APX_GQA_DECODE_D3_H

#include <stdint.h>

// Decode-step single-row GQA lane entry with the 3+3+2 query-head schedule
// (three-head and two-head tiles). Defined in gqa_decode_d3.c; falls back to
// apx_gqa_lane_decode for shapes outside the fast path.
__attribute__((visibility("hidden")))
void d3_gqa_lane_decode(float *out, const float *q, const uint16_t *k, const uint16_t *v,
                        float *scratch, unsigned hq, unsigned hk, unsigned d,
                        unsigned visible, unsigned lane, unsigned lanes);

__attribute__((visibility("hidden")))
void d3_gqa_split_merge(float *out, unsigned hq, unsigned hk, unsigned d,
                        unsigned visible, unsigned lanes);

#endif
