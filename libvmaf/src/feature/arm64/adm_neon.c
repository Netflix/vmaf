/**
 *
 *  Copyright 2016-2026 Netflix, Inc.
 *
 *     Licensed under the BSD+Patent License (the "License");
 *     you may not use this file except in compliance with the License.
 *     You may obtain a copy of the License at
 *
 *         https://opensource.org/licenses/BSDplusPatent
 *
 *     Unless required by applicable law or agreed to in writing, software
 *     distributed under the License is distributed on an "AS IS" BASIS,
 *     WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *     See the License for the specific language governing permissions and
 *     limitations under the License.
 *
 */

#include <arm_neon.h>
#include <stdbool.h>
#include <stdint.h>

#include "adm_neon.h"
#include "feature/common/macros.h"

/* The output columns [c0, c1) of a wavelet row. Those outside of [first, last) reflect at the picture border. */
typedef struct DwtCols { int c0, c1, first, last; } DwtCols;

static inline DwtCols dwt_cols(const AdmBuffer *buf, int w)
{
    DwtCols c = { MAX(buf->dwt_col0, 0), MIN(buf->dwt_col1, (w + 1) / 2), 0, 0 };
    c.first = MAX(c.c0, 1);
    c.last = MIN(c.c1, (w - 1) / 2);
    return c;
}

static inline int32_t dwt_border_tap(const int16_t *f, const int32_t s[4], int shift)
{
    const int64_t sum = (int64_t)f[0] * s[0] + (int64_t)f[1] * s[1] + (int64_t)f[2] * s[2] + (int64_t)f[3] * s[3];
    return (int32_t)((sum + (1 << (shift - 1))) >> shift);
}

static inline int32x4_t dwt_mac_lo(const int16x8_t s[4], int16x4_t f)
{
    int32x4_t sum = vmull_lane_s16(vget_low_s16(s[0]), f, 0);
    sum = vmlal_lane_s16(sum, vget_low_s16(s[1]), f, 1);
    sum = vmlal_lane_s16(sum, vget_low_s16(s[2]), f, 2);
    return vmlal_lane_s16(sum, vget_low_s16(s[3]), f, 3);
}

static inline int32x4_t dwt_mac_hi(const int16x8_t s[4], int16x4_t f)
{
    int32x4_t sum = vmull_high_lane_s16(s[0], f, 0);
    sum = vmlal_high_lane_s16(sum, s[1], f, 1);
    sum = vmlal_high_lane_s16(sum, s[2], f, 2);
    return vmlal_high_lane_s16(sum, s[3], f, 3);
}

static inline int16x8_t dwt_filter_s16(const int16x8_t s[4], int16x4_t f, int32x4_t shift)
{
    return vcombine_s16(vmovn_s32(vrshlq_s32(dwt_mac_lo(s, f), shift)),
                        vmovn_s32(vrshlq_s32(dwt_mac_hi(s, f), shift)));
}

static FORCE_INLINE void dwt2_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int src_stride,
                                  int dst_stride, bool wide, int bits, int i, int hvd_row, int col_in0, int col_in1,
                                  DwtCols cols)
{
    const int16x4_t lo = vld1_s16(dwt2_db2_coeffs_lo), hi = vld1_s16(dwt2_db2_coeffs_hi);
    int16_t *tmp[2] = { buf->tmp_ref, (int16_t *)buf->tmp_ref + w };

    const uint16x8_t half = vdupq_n_u16(1 << (bits - 1));
    const int32x4_t shift_vp = vdupq_n_s32(-bits), shift_hp = vdupq_n_s32(-16);
    for (int jv = col_in0; jv < col_in1; jv += 8) {
        const int j = MIN(jv, col_in1 - 8);
        int16x8_t s[4];
        for (int k = 0; k < 4; k++) {
            const size_t p = (size_t)buf->ind_y[k][i] * src_stride + j;
            const uint16x8_t v = wide ? vld1q_u16((const uint16_t *)src + p) :
                                        vmovl_u8(vld1_u8((const uint8_t *)src + p));
            s[k] = vreinterpretq_s16_u16(vsubq_u16(v, half));
        }
        vst1q_s16(tmp[0] + j, dwt_filter_s16(s, lo, shift_vp));
        vst1q_s16(tmp[1] + j, dwt_filter_s16(s, hi, shift_vp));
    }

    int32_t *a = dst->band_a32 + (size_t)i * dst_stride;
    int16_t *out[2][2] = {
        { NULL, dst->band_v + (size_t)hvd_row * dst_stride },
        { dst->band_h + (size_t)hvd_row * dst_stride, dst->band_d + (size_t)hvd_row * dst_stride },
    };
    for (int v = 0; v < 2; v++) {
        for (int jv = cols.first; jv < cols.last; jv += 8) {
            const int j = MIN(jv, cols.last - 8);
            const int16x8x2_t s0 = vld2q_s16(tmp[v] + 2 * j - 1), s1 = vld2q_s16(tmp[v] + 2 * j + 1);
            const int16x8_t s[4] = { s0.val[0], s0.val[1], s1.val[0], s1.val[1] };
            const int16x8_t l = dwt_filter_s16(s, lo, shift_hp);
            if (v) {
                vst1q_s16(out[v][0] + j, l);
            } else {
                vst1q_s32(a + j, vmovl_s16(vget_low_s16(l)));
                vst1q_s32(a + j + 4, vmovl_high_s16(l));
            }
            vst1q_s16(out[v][1] + j, dwt_filter_s16(s, hi, shift_hp));
        }
        for (int j = cols.c0 < cols.first ? cols.c0 : cols.last; j < cols.c1; j = MAX(j + 1, cols.last)) {
            int32_t s[4];
            for (int k = 0; k < 4; k++)
                s[k] = tmp[v][buf->ind_x[k][j]];
            const int16_t l = dwt_border_tap(dwt2_db2_coeffs_lo, s, 16);
            if (v)
                out[v][0][j] = l;
            else
                a[j] = l;
            out[v][1][j] = dwt_border_tap(dwt2_db2_coeffs_hi, s, 16);
        }
    }
}

void adm_dwt2_8_neon_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h, int src_stride,
                         int dst_stride, int i, int hvd_row, int col_in0, int col_in1)
{
    const DwtCols cols = dwt_cols(buf, w);
    if (cols.last - cols.first < 8)
        adm_dwt2_8_row(src, dst, buf, w, h, src_stride, dst_stride, i, hvd_row, col_in0, col_in1);
    else
        dwt2_row(src, dst, buf, w, src_stride, dst_stride, false, 8, i, hvd_row, col_in0, col_in1, cols);
}

void adm_dwt2_16_neon_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h, int src_stride,
                          int dst_stride, int i, int hvd_row, int col_in0, int col_in1)
{
    const DwtCols cols = dwt_cols(buf, w);
    if (cols.last - cols.first < 8)
        adm_dwt2_16_row(src, dst, buf, w, h, src_stride, dst_stride, i, hvd_row, col_in0, col_in1);
    else
        dwt2_row(src, dst, buf, w, src_stride, dst_stride, true, buf->bpc, i, hvd_row, col_in0, col_in1, cols);
}

static inline int32x4_t dwt_filter_s32(const int32x4_t s[4], const int16_t *f, int64x2_t shift)
{
    int64x2_t lo = vmull_n_s32(vget_low_s32(s[0]), f[0]), hi = vmull_high_n_s32(s[0], f[0]);
    for (int k = 1; k < 4; k++) {
        lo = vmlal_n_s32(lo, vget_low_s32(s[k]), f[k]);
        hi = vmlal_high_n_s32(hi, s[k], f[k]);
    }
    return vmovn_high_s64(vmovn_s64(vrshlq_s64(lo, shift)), vrshlq_s64(hi, shift));
}

static inline void dwt2_s123_row(const int32_t *src, const i4_adm_dwt_band_t *dst, AdmBuffer *buf, int w,
                                 int src_stride, int dst_stride, int scale, int i, int hvd_row, int col_in0,
                                 int col_in1, DwtCols cols)
{
    const int16_t *filter[2] = { dwt2_db2_coeffs_lo, dwt2_db2_coeffs_hi };
    const int shift_hp = scale == 2 ? 16 : 15;
    const int64x2_t neg_vp = vdupq_n_s64(scale == 1 ? 0 : -16), neg_hp = vdupq_n_s64(-shift_hp);
    int32_t *tmp[2] = { buf->tmp_ref, (int32_t *)buf->tmp_ref + w };

    for (int jv = col_in0; jv < col_in1; jv += 4) {
        const int j = MIN(jv, col_in1 - 4);
        int32x4_t s[4];
        for (int k = 0; k < 4; k++)
            s[k] = vld1q_s32(src + (size_t)buf->ind_y[k][i] * src_stride + j);
        for (int f = 0; f < 2; f++)
            vst1q_s32(tmp[f] + j, dwt_filter_s32(s, filter[f], neg_vp));
    }

    int32_t *out[2][2] = {
        { dst->band_a + (size_t)i * dst_stride, dst->band_v + (size_t)hvd_row * dst_stride },
        { dst->band_h + (size_t)hvd_row * dst_stride, dst->band_d + (size_t)hvd_row * dst_stride },
    };
    for (int v = 0; v < 2; v++) {
        for (int jv = cols.first; jv < cols.last; jv += 4) {
            const int j = MIN(jv, cols.last - 4);
            const int32x4x2_t s0 = vld2q_s32(tmp[v] + 2 * j - 1), s1 = vld2q_s32(tmp[v] + 2 * j + 1);
            const int32x4_t s[4] = { s0.val[0], s0.val[1], s1.val[0], s1.val[1] };
            for (int f = 0; f < 2; f++)
                vst1q_s32(out[v][f] + j, dwt_filter_s32(s, filter[f], neg_hp));
        }
        for (int j = cols.c0 < cols.first ? cols.c0 : cols.last; j < cols.c1; j = MAX(j + 1, cols.last)) {
            int32_t s[4];
            for (int k = 0; k < 4; k++)
                s[k] = tmp[v][buf->ind_x[k][j]];
            for (int f = 0; f < 2; f++)
                out[v][f][j] = dwt_border_tap(filter[f], s, shift_hp);
        }
    }
}

void adm_dwt2_s123_combined_neon_row(const int32_t *i4_ref_scale, const int32_t *i4_curr_dis, AdmBuffer *buf, int w,
                                     int h, int ref_stride, int dis_stride, int dst_stride, int scale, int i,
                                     int hvd_row, int col_in0, int col_in1)
{
    const DwtCols cols = dwt_cols(buf, w);
    if (cols.last - cols.first < 4) {
        adm_dwt2_s123_combined_row(i4_ref_scale, i4_curr_dis, buf, w, h, ref_stride, dis_stride, dst_stride, scale, i,
                                   hvd_row, col_in0, col_in1);
        return;
    }
    dwt2_s123_row(i4_ref_scale, &buf->i4_ref_dwt2, buf, w, ref_stride, dst_stride, scale, i, hvd_row, col_in0, col_in1,
                  cols);
    dwt2_s123_row(i4_curr_dis, &buf->i4_dis_dwt2, buf, w, dis_stride, dst_stride, scale, i, hvd_row, col_in0, col_in1,
                  cols);
}
