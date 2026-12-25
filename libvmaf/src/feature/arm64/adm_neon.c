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
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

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

/* The angle test of adm_angle_flag(). The products of two floats are exact in double. */
static inline uint32x4_t angle_flag(float32x4_t ot, float32x4_t oo, float32x4_t tt)
{
    const float64x2_t cos_sq = vdupq_n_f64((float)ADM_COS_1DEG_SQ);
    const float64x2_t ot0 = vcvt_f64_f32(vget_low_f32(ot)), ot1 = vcvt_high_f64_f32(ot);
    const float64x2_t oo0 = vcvt_f64_f32(vget_low_f32(oo)), oo1 = vcvt_high_f64_f32(oo);
    const float64x2_t tt0 = vcvt_f64_f32(vget_low_f32(tt)), tt1 = vcvt_high_f64_f32(tt);
    const uint64x2_t f0 = vcgeq_f64(vmulq_f64(ot0, ot0), vmulq_f64(vmulq_f64(cos_sq, oo0), tt0));
    const uint64x2_t f1 = vcgeq_f64(vmulq_f64(ot1, ot1), vmulq_f64(vmulq_f64(cos_sq, oo1), tt1));
    return vandq_u32(vcgezq_f32(ot), vuzp1q_u32(vreinterpretq_u32_u64(f0), vreinterpretq_u32_u64(f1)));
}

static inline int32x4_t decouple_limit(int32x4_t rst, int32x4_t gained, int32x4_t t, int32x4_t o, int32x4_t k,
                                       uint32x4_t flag)
{
    const uint32x4_t on = vandq_u32(flag, vcgtzq_s32(k));
    rst = vbslq_s32(vandq_u32(on, vcgtzq_s32(o)), vminq_s32(gained, t), rst);
    return vbslq_s32(vandq_u32(on, vcltzq_s32(o)), vmaxq_s32(gained, t), rst);
}

static inline int32x4_t div_lookup4(const int32_t *lut, int32x4_t i)
{
    int32x4_t v = vld1q_dup_s32(lut + vgetq_lane_s32(i, 0));
    v = vld1q_lane_s32(lut + vgetq_lane_s32(i, 1), v, 1);
    v = vld1q_lane_s32(lut + vgetq_lane_s32(i, 2), v, 2);
    return vld1q_lane_s32(lut + vgetq_lane_s32(i, 3), v, 3);
}

static inline int32x4_t decouple_clamp_k(int32x4_t k)
{
    return vminq_s32(vmaxq_s32(k, vdupq_n_s32(0)), vdupq_n_s32(32768));
}

static inline int32x4_t decouple4(int32x4_t o, int32x4_t t, uint32x4_t flag, int32_t gain, const int32_t *lut)
{
    /* (div * t + 2^14) >> 15 is (2 * div * (t << 16) + 2^31) >> 32 */
    const int32x4_t k = decouple_clamp_k(vqrdmulhq_s32(div_lookup4(lut, o), vshlq_n_s32(t, 16)));
    const int32x4_t rst = vrshrq_n_s32(vmulq_s32(k, o), 15);
    return decouple_limit(rst, vmulq_n_s32(rst, gain), t, o, k, flag);
}

/* The largest sum, 2^31, saturates to 2^31 - 1, which is the same float. */
static inline float32x4_t dot_s16(int16x4_t a0, int16x4_t b0, int16x4_t a1, int16x4_t b1)
{
    return vcvtq_f32_s32(vqaddq_s32(vmull_s16(a0, b0), vmull_s16(a1, b1)));
}

static inline uint32x4_t angle_flag_s16(int16x4_t oh, int16x4_t ov, int16x4_t th, int16x4_t tv)
{
    return angle_flag(dot_s16(oh, th, ov, tv), dot_s16(oh, oh, ov, ov), dot_s16(th, th, tv, tv));
}

static inline bool gain_is_small_int(double gain)
{
    return gain >= 1.0 && gain <= 32767.0 && gain == (int32_t)gain;
}

void adm_decouple_neon_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                           double adm_enhn_gain_limit, int32_t *adm_div_lookup)
{
    if (right - left < 8 || !gain_is_small_int(adm_enhn_gain_limit)) {
        adm_decouple_row(buf, src_row, dst_row, left, right, stride, adm_enhn_gain_limit, adm_div_lookup);
        return;
    }
    const size_t so = (size_t)src_row * stride, d = (size_t)dst_row * stride;
    const int16_t *ref[3] = { buf->ref_dwt2.band_h + so, buf->ref_dwt2.band_v + so, buf->ref_dwt2.band_d + so };
    const int16_t *dis[3] = { buf->dis_dwt2.band_h + so, buf->dis_dwt2.band_v + so, buf->dis_dwt2.band_d + so };
    int16_t *r[3] = { buf->decouple_r.band_h + d, buf->decouple_r.band_v + d, buf->decouple_r.band_d + d };
    int16_t *a[3] = { buf->decouple_a.band_h + d, buf->decouple_a.band_v + d, buf->decouple_a.band_d + d };
    const int32_t *lut = adm_div_lookup + 32768;
    const int32_t gain = adm_enhn_gain_limit;

    for (int jv = left; jv < right; jv += 8) {
        const int j = MIN(jv, right - 8);
        int16x8_t o[3], t[3];
        for (int b = 0; b < 3; b++) {
            o[b] = vld1q_s16(ref[b] + j);
            t[b] = vld1q_s16(dis[b] + j);
        }
        const uint32x4_t f0 = angle_flag_s16(vget_low_s16(o[0]), vget_low_s16(o[1]), vget_low_s16(t[0]),
                                             vget_low_s16(t[1]));
        const uint32x4_t f1 = angle_flag_s16(vget_high_s16(o[0]), vget_high_s16(o[1]), vget_high_s16(t[0]),
                                             vget_high_s16(t[1]));
        for (int b = 0; b < 3; b++) {
            const int32x4_t r0 = decouple4(vmovl_s16(vget_low_s16(o[b])), vmovl_s16(vget_low_s16(t[b])), f0, gain, lut);
            const int32x4_t r1 = decouple4(vmovl_high_s16(o[b]), vmovl_high_s16(t[b]), f1, gain, lut);
            const int16x8_t rst = vmovn_high_s32(vmovn_s32(r0), r1);
            vst1q_s16(r[b] + j, rst);
            vst1q_s16(a[b] + j, vsubq_s16(t[b], rst));
        }
    }
}

/* Going through double rounds twice above 2^53, so there the low 11 bits are folded into bit 11 first. Scalar
 * conversions aren't safe: clang 18 to 20 merge them into the vector ones without that step. */
static inline float32x2_t cvt_f32_s64(int64x2_t x)
{
    const int64x2_t low = vdupq_n_s64(0x7ff);
    const int64x2_t folded = vbicq_s64(vorrq_s64(x, vaddq_s64(vandq_s64(x, low), low)), low);
    const uint64x2_t big = vcgeq_s64(vabsq_s64(x), vdupq_n_s64((int64_t)1 << 53));
    return vcvt_f32_f64(vcvtq_f64_s64(vbslq_s64(big, folded, x)));
}

static inline float32x4_t dot_s32(int32x4_t a0, int32x4_t b0, int32x4_t a1, int32x4_t b1)
{
    const int64x2_t lo = vmlal_s32(vmull_s32(vget_low_s32(a0), vget_low_s32(b0)), vget_low_s32(a1), vget_low_s32(b1));
    const int64x2_t hi = vmlal_high_s32(vmull_high_s32(a0, b0), a1, b1);
    return vcombine_f32(cvt_f32_s64(lo), cvt_f32_s64(hi));
}

static inline int32x4_t decouple4_s123(int32x4_t o, int32x4_t t, uint32x4_t flag, int32_t gain, const int32_t *lut)
{
    /* get_best15_from32() where the denominator has more than 15 bits */
    const uint32x4_t abs_o = vreinterpretq_u32_s32(vabsq_s32(o));
    const int32x4_t clz = vreinterpretq_s32_u32(vclzq_u32(abs_o));
    const int32x4_t neg = vminq_s32(vsubq_s32(clz, vdupq_n_s32(17)), vdupq_n_s32(0));
    const int32x4_t div = div_lookup4(lut, vreinterpretq_s32_u32(vrshlq_u32(abs_o, neg)));
    const int32x4_t num = vbslq_s32(vcltzq_s32(o), vnegq_s32(div), div), shift = vsubq_s32(neg, vdupq_n_s32(15));
    const int64x2_t k0 = vrshlq_s64(vmull_s32(vget_low_s32(num), vget_low_s32(t)), vmovl_s32(vget_low_s32(shift)));
    const int64x2_t k1 = vrshlq_s64(vmull_high_s32(num, t), vmovl_high_s32(shift));
    const int32x4_t k = decouple_clamp_k(vqmovn_high_s64(vqmovn_s64(k0), k1));

    const int32x4_t rst = vrshrn_high_n_s64(vrshrn_n_s64(vmull_s32(vget_low_s32(k), vget_low_s32(o)), 15),
                                            vmull_high_s32(k, o), 15);
    const int32x4_t gained = vqmovn_high_s64(vqmovn_s64(vmull_n_s32(vget_low_s32(rst), gain)),
                                             vmull_high_n_s32(rst, gain));
    return decouple_limit(rst, gained, t, o, k, flag);
}

void adm_decouple_s123_neon_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                                double adm_enhn_gain_limit, int32_t *adm_div_lookup)
{
    if (right - left < 4 || !gain_is_small_int(adm_enhn_gain_limit)) {
        adm_decouple_s123_row(buf, src_row, dst_row, left, right, stride, adm_enhn_gain_limit, adm_div_lookup);
        return;
    }
    const i4_adm_dwt_band_t *rf = &buf->i4_ref_dwt2, *di = &buf->i4_dis_dwt2;
    const i4_adm_dwt_band_t *dr = &buf->i4_decouple_r, *da = &buf->i4_decouple_a;
    const size_t so = (size_t)src_row * stride, d = (size_t)dst_row * stride;
    const int32_t *ref[3] = { rf->band_h + so, rf->band_v + so, rf->band_d + so };
    const int32_t *dis[3] = { di->band_h + so, di->band_v + so, di->band_d + so };
    int32_t *r[3] = { dr->band_h + d, dr->band_v + d, dr->band_d + d };
    int32_t *a[3] = { da->band_h + d, da->band_v + d, da->band_d + d };
    const int32_t *lut = adm_div_lookup + 32768;
    const int32_t gain = adm_enhn_gain_limit;

    for (int jv = left; jv < right; jv += 4) {
        const int j = MIN(jv, right - 4);
        int32x4_t o[3], t[3];
        for (int b = 0; b < 3; b++) {
            o[b] = vld1q_s32(ref[b] + j);
            t[b] = vld1q_s32(dis[b] + j);
        }
        const uint32x4_t flag = angle_flag(dot_s32(o[0], t[0], o[1], t[1]), dot_s32(o[0], o[0], o[1], o[1]),
                                           dot_s32(t[0], t[0], t[1], t[1]));
        for (int b = 0; b < 3; b++) {
            const int32x4_t rst = decouple4_s123(o[b], t[b], flag, gain, lut);
            vst1q_s32(r[b] + j, rst);
            vst1q_s32(a[b] + j, vsubq_s32(t[b], rst));
        }
    }
}

static inline void cm_row_csf(int32_t *sum_dst, int32_t *cen_dst, const adm_dwt_band_t *dec, const uint16_t rfactor[3],
                              size_t off, int n)
{
    static const int32_t add[3] = { 16384, 16384, 65535 };
    static const int shift[3] = { 15, 15, 17 };
    const int16_t *band[3] = { dec->band_h + off, dec->band_v + off, dec->band_d + off };
    for (int pv = 0; pv < n; pv += 8) {
        const int p = MIN(pv, n - 8);
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, c0 = s0, c1 = s0;
        for (int b = 0; b < 3; b++) {
            const int16x8_t x = vld1q_s16(band[b] + p);
            const int32x4_t rnd = vdupq_n_s32(add[b]), neg = vdupq_n_s32(-shift[b]);
            const int32x4_t x0 = vmlaq_n_s32(rnd, vmovl_s16(vget_low_s16(x)), rfactor[b]);
            const int32x4_t x1 = vmlaq_n_s32(rnd, vmovl_high_s16(x), rfactor[b]);
            const uint16x8_t a = vreinterpretq_u16_s16(
                vabsq_s16(vmovn_high_s32(vmovn_s32(vshlq_s32(x0, neg)), vshlq_s32(x1, neg))));
            const uint32x4_t m0 = vmull_n_u16(vget_low_u16(a), ONE_BY_30), m1 = vmull_high_n_u16(a, ONE_BY_30);
            const int16x8_t flt = vreinterpretq_s16_u16(vrshrn_high_n_u32(vrshrn_n_u32(m0, 12), m1, 12));
            const int16x8_t ang = vreinterpretq_s16_u16(vrshrn_high_n_u32(vrshrn_n_u32(m0, 11), m1, 11));
            s0 = vaddw_s16(s0, vget_low_s16(flt));
            s1 = vaddw_high_s16(s1, flt);
            c0 = vaddq_s32(c0, vsubl_s16(vget_low_s16(ang), vget_low_s16(flt)));
            c1 = vaddq_s32(c1, vsubl_high_s16(ang, flt));
        }
        vst1q_s32(sum_dst + p, s0);
        vst1q_s32(sum_dst + p + 4, s1);
        vst1q_s32(cen_dst + p, c0);
        vst1q_s32(cen_dst + p + 4, c1);
    }
}

static inline int32x4_t i4_cm_csf(int32x4_t x, uint32_t rfactor)
{
    const int32x4_t rf = vdupq_n_s32(rfactor);
    return vabsq_s32(vrshrn_high_n_s64(vrshrn_n_s64(vmull_s32(vget_low_s32(x), vget_low_s32(rf)), 28),
                                       vmull_high_s32(x, rf), 28));
}

/* The rounding term of the C code is -2^31. */
static inline int32x4_t i4_cm_scale(int32x4_t a, int32_t k)
{
    const int64x2_t add = vdupq_n_s64(INT32_MIN);
    return vshrn_high_n_s64(vshrn_n_s64(vmlal_n_s32(add, vget_low_s32(a), k), 32), vmlal_high_n_s32(add, a, k), 32);
}

static inline void i4_cm_row_csf(int32_t *sum_dst, int32_t *cen_dst, const i4_adm_dwt_band_t *dec,
                                 const uint32_t rfactor[3], size_t off, int n)
{
    const int32_t *band[3] = { dec->band_h + off, dec->band_v + off, dec->band_d + off };
    for (int pv = 0; pv < n; pv += 4) {
        const int p = MIN(pv, n - 4);
        int32x4_t sum = vdupq_n_s32(0), cen = sum;
        for (int b = 0; b < 3; b++) {
            const int32x4_t a = i4_cm_csf(vld1q_s32(band[b] + p), rfactor[b]);
            const int32x4_t flt = i4_cm_scale(a, 143165577);
            sum = vaddq_s32(sum, flt);
            cen = vaddq_s32(cen, vsubq_s32(i4_cm_scale(a, I4_ONE_BY_15), flt));
        }
        vst1q_s32(sum_dst + p, sum);
        vst1q_s32(cen_dst + p, cen);
    }
}

/* The neighbours of each pixel and its own centre term. */
static inline int32x4_t cm_threshold(const int32_t *t_row, const int32_t *cen)
{
    return vaddq_s32(vaddq_s32(vld1q_s32(t_row), vld1q_s32(t_row + 1)),
                     vaddq_s32(vld1q_s32(t_row + 2), vld1q_s32(cen + 1)));
}

/* Clears the first n lanes, which the previous vector has added already. */
static inline int32x4_t cm_skip(int32x4_t x, int n)
{
    static const int32_t mask[8] = { 0, 0, 0, 0, -1, -1, -1, -1 };
    return vandq_s32(x, vld1q_s32(mask + 4 - n));
}

static inline int64x2_t cm_add_cube(int64x2_t acc, int32x4_t x, int shift_sq, int shift_cub)
{
    const int64x2_t neg_sq = vdupq_n_s64(-shift_sq), neg_cub = vdupq_n_s64(-shift_cub);
    const int32x2_t sq0 = vmovn_s64(vrshlq_s64(vmull_s32(vget_low_s32(x), vget_low_s32(x)), neg_sq));
    const int32x2_t sq1 = vmovn_s64(vrshlq_s64(vmull_high_s32(x, x), neg_sq));
    acc = vaddq_s64(acc, vrshlq_s64(vmull_s32(sq0, vget_low_s32(x)), neg_cub));
    return vaddq_s64(acc, vrshlq_s64(vmull_s32(sq1, vget_high_s32(x)), neg_cub));
}

static inline void cm_accum_row(int64_t inner[3], const adm_dwt_band_t *src, const uint16_t rfactor[3], size_t off,
                                const int32_t *t_row, const int32_t *cen, int n, const int shift_cub[3])
{
    static const int shift_sub[3] = { 10, 10, 12 }, shift_sq[3] = { 29, 29, 30 };
    const int16_t *band[3] = { src->band_h + off, src->band_v + off, src->band_d + off };
    int64x2_t acc[3] = { vdupq_n_s64(0), vdupq_n_s64(0), vdupq_n_s64(0) };
    for (int qv = 0; qv < n; qv += 4) {
        const int q = MIN(qv, n - 4);
        const int32x4_t thr = cm_threshold(t_row + q, cen + q);
        for (int b = 0; b < 3; b++) {
            const int32x4_t x = vabsq_s32(vmulq_n_s32(vmovl_s16(vld1_s16(band[b] + q)), rfactor[b]));
            const int32x4_t over = vsubq_s32(x, vshlq_s32(thr, vdupq_n_s32(shift_sub[b])));
            acc[b] = cm_add_cube(acc[b], cm_skip(vmaxq_s32(over, vdupq_n_s32(0)), qv - q), shift_sq[b], shift_cub[b]);
        }
    }
    for (int b = 0; b < 3; b++)
        inner[b] = vaddvq_s64(acc[b]);
}

static inline void i4_cm_accum_row(int64_t inner[3], const i4_adm_dwt_band_t *src, const uint32_t rfactor[3],
                                   size_t off, const int32_t *t_row, const int32_t *cen, int n, const int shift_cub[3])
{
    const int32_t *band[3] = { src->band_h + off, src->band_v + off, src->band_d + off };
    int64x2_t acc[3] = { vdupq_n_s64(0), vdupq_n_s64(0), vdupq_n_s64(0) };
    for (int qv = 0; qv < n; qv += 4) {
        const int q = MIN(qv, n - 4);
        const int32x4_t thr = cm_threshold(t_row + q, cen + q);
        for (int b = 0; b < 3; b++) {
            const int32x4_t over = vsubq_s32(i4_cm_csf(vld1q_s32(band[b] + q), rfactor[b]), thr);
            acc[b] = cm_add_cube(acc[b], cm_skip(vmaxq_s32(over, vdupq_n_s32(0)), qv - q), 30, shift_cub[b]);
        }
    }
    for (int b = 0; b < 3; b++)
        inner[b] = vaddvq_s64(acc[b]);
}

typedef struct CmPipe {
    AdmBuffer *buf;
    int stride, scale, left, right, top, bottom;
    int dec_left, dec_right, in0, in1;
} CmPipe;

static FORCE_INLINE void cm_dwt_row(const CmPipe *c, int r)
{
    if (c->scale)
        adm_pipe_dwt_row_s123(c->buf, c->scale, r, c->stride, c->in0, c->in1);
    else
        adm_pipe_dwt_row(c->buf, r, c->stride, c->in0, c->in1);
}

static FORCE_INLINE void cm_decouple_row(const CmPipe *c, int r)
{
    AdmBuffer *buf = c->buf;
    const int ring = ADM_RING_ROW(r);
    cm_dwt_row(c, r);
    if (c->scale)
        adm_decouple_s123_neon_row(buf, ring, ring, c->dec_left, c->dec_right, c->stride, buf->enhn_gain_limit,
                                   buf->div_lookup);
    else
        adm_decouple_neon_row(buf, ring, ring, c->dec_left, c->dec_right, c->stride, buf->enhn_gain_limit,
                              buf->div_lookup);
    if (r < c->top || r >= c->bottom)
        return;
    uint64_t den[3];
    if (c->scale)
        adm_csf_den_s123_row(&buf->i4_ref_dwt2, c->scale, ring, c->left, c->right, c->stride, buf->den_shift_cub, den);
    else
        adm_csf_den_scale_row(&buf->ref_dwt2, ring, c->left, c->right, c->stride, den);
    const uint64_t add = buf->den_shift_accum ? (uint64_t)1 << (buf->den_shift_accum - 1) : 0;
    for (int b = 0; b < 3; b++)
        buf->den_accum[b] += (den[b] + add) >> buf->den_shift_accum;
}

/* Even passes mask the restored image with the additive impairment, odd ones do the opposite. */
static FORCE_INLINE void cm_csf_row(const CmPipe *c, int p, int r, const AdmCsf *csf, int32_t *sum, int32_t *cen, int n)
{
    const AdmBuffer *buf = c->buf;
    const size_t off = (size_t)ADM_RING_ROW(r) * c->stride + c->left - 1;
    if (c->scale)
        i4_cm_row_csf(sum, cen, p & 1 ? &buf->i4_decouple_r : &buf->i4_decouple_a, csf->rfactor, off, n);
    else
        cm_row_csf(sum, cen, p & 1 ? &buf->decouple_r : &buf->decouple_a, csf->i_rfactor, off, n);
}

/* adm_dwt_decouple_cm() for scale 0 and i4_adm_dwt_decouple_cm() for the others. The left border is at least 1. */
static FORCE_INLINE void decouple_cm(AdmBuffer *buf, int w, int h, int stride, int scale, const AdmCsf *const csf[2],
                                     int n_vd, const int shift_cub[3], const int final_shift[3], float num[2],
                                     float aim[2])
{
    CmPipe c = { .buf = buf, .stride = stride, .scale = scale };
    c.left = w * ADM_BORDER_FACTOR - 0.5;
    c.top = h * ADM_BORDER_FACTOR - 0.5;
    c.right = w - c.left;
    c.bottom = h - c.top;
    adm_decouple_cols(w, &c.dec_left, &c.dec_right);
    dwt2_tap_range(buf->pipe_w, MAX(buf->dwt_col0, 0), MIN(buf->dwt_col1, w), &c.in0, &c.in1);

    const bool edge = c.top == 0;
    const int n_out = c.right - c.left, n_t = n_out + 2, n_tp = (n_t + 15) & ~15;
    const int shift_accum = ceil(log2(h));
    int64_t accum[4][3] = { { 0 } };
    int32_t *sum[4][3], *cen[4][2], *t_row[4];
    for (int p = 0; p < 2 * n_vd; p++) {
        int32_t *base = buf->cm_scratch + (size_t)p * 6 * n_tp;
        for (int k = 0; k < 3; k++)
            sum[p][k] = base + k * n_tp;
        for (int k = 0; k < 2; k++)
            cen[p][k] = base + (3 + k) * n_tp;
        t_row[p] = base + 5 * n_tp;
    }

    for (int r = MAX(buf->dwt_row0, 0); r < c.top - 1; r++)
        cm_dwt_row(&c, r);
    for (int r = edge ? 0 : c.top - 1; r <= c.top; r++) {
        cm_decouple_row(&c, r);
        for (int p = 0; p < 2 * n_vd; p++)
            cm_csf_row(&c, p, r, csf[p >> 1], sum[p][r - c.top + 1], cen[p][r & 1], n_t);
    }

    for (int i = c.top; i < c.bottom; i++) {
        const bool last = i == h - 1;
        if (!last)
            cm_decouple_row(&c, i + 1);
        for (int p = 0; p < 2 * n_vd; p++) {
            int32_t **s = sum[p];
            if (last)
                memcpy(s[2], s[1], n_t * sizeof(int32_t));
            else
                cm_csf_row(&c, p, i + 1, csf[p >> 1], s[2], cen[p][(i + 1) & 1], n_t);
            if (i == 0)
                memcpy(s[0], s[2], n_t * sizeof(int32_t));
            for (int q = 0; q < n_t; q++)
                t_row[p][q] = s[0][q] + s[1][q] + s[2][q];

            const size_t off = (size_t)ADM_RING_ROW(i) * stride + c.left;
            int64_t inner[3];
            if (scale)
                i4_cm_accum_row(inner, p & 1 ? &buf->i4_decouple_a : &buf->i4_decouple_r, csf[p >> 1]->rfactor, off,
                                t_row[p], cen[p][i & 1], n_out, shift_cub);
            else
                cm_accum_row(inner, p & 1 ? &buf->decouple_a : &buf->decouple_r, csf[p >> 1]->i_rfactor, off,
                             t_row[p], cen[p][i & 1], n_out, shift_cub);
            for (int b = 0; b < 3; b++)
                accum[p][b] += (inner[b] + ((int64_t)1 << (shift_accum - 1))) >> shift_accum;

            int32_t *oldest = s[0];
            s[0] = s[1];
            s[1] = s[2];
            s[2] = oldest;
        }
    }
    for (int r = c.bottom + 1; r < MIN(buf->dwt_row1, h); r++)
        cm_dwt_row(&c, r);

    for (int p = 0; p < 2 * n_vd; p++) {
        const double nw = p & 1 ? 0.0 : csf[p >> 1]->noise_weight;
        float score[3];
        for (int b = 0; b < 3; b++) {
            const double div = pow(2, final_shift[b] - shift_cub[b] - shift_accum);
            /* The C code divides in single precision after scale 0. */
            const float f = scale ? (float)accum[p][b] / (float)div : (float)(accum[p][b] / div);
            score[b] = powf(f, 1.0f / 3.0f) + powf((c.bottom - c.top) * n_out * nw, 1.0f / 3.0f);
        }
        (p & 1 ? aim : num)[p >> 1] = score[0] + score[1] + score[2];
    }
}

/* Tiny bands are left to the C code: the cube shifts are not positive up to 16 columns, and very short bands would
 * score differently. */
static inline bool cm_too_small(int w, int h)
{
    return w <= 16 || h < 4;
}

void adm_dwt_decouple_cm_neon(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    static const int final_shift[3] = { 52, 52, 57 };
    if (cm_too_small(w, h)) {
        adm_dwt_decouple_cm(buf, w, h, src_stride, csf, n_vd, num, aim);
        return;
    }
    const int bits = ceil(log2(w)), shift_cub[3] = { bits - 4, bits - 4, bits - 3 };
    decouple_cm(buf, w, h, src_stride, 0, csf, n_vd, shift_cub, final_shift, num, aim);
}

void i4_adm_dwt_decouple_cm_neon(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2],
        int n_vd, float num[2], float aim[2])
{
    static const int final_shift[3][3] = { { 45, 45, 45 }, { 39, 39, 39 }, { 36, 36, 36 } };
    bool wide_factor = false;
    for (int v = 0; v < n_vd; v++)
        for (int b = 0; b < 3; b++)
            wide_factor |= csf[v]->rfactor[b] > INT32_MAX;
    if (cm_too_small(w, h) || wide_factor) {
        i4_adm_dwt_decouple_cm(buf, w, h, src_stride, scale, csf, n_vd, num, aim);
        return;
    }
    const int bits = ceil(log2(w)), shift_cub[3] = { bits, bits, bits };
    decouple_cm(buf, w, h, src_stride, scale, csf, n_vd, shift_cub, final_shift[scale - 1], num, aim);
}
