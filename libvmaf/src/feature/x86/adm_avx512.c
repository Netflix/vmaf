/**
 *
 *  Copyright 2016-2020 Netflix, Inc.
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

#include <stdbool.h>

#include "feature/barten_csf_tools.h"
#include "feature/integer_adm.h"
#include "feature/x86/adm_avx512.h"
#include "adm_avx512.h"
#include <immintrin.h>

static inline int64_t mm_hadd_epi64(__m128i v)
{
#if defined(__x86_64__) || defined(_M_X64)
    return (int64_t)_mm_extract_epi64(v, 0) + (int64_t)_mm_extract_epi64(v, 1);
#else
    int64_t lanes[2];
    _mm_storeu_si128((__m128i *)lanes, v);
    return lanes[0] + lanes[1];
#endif
}

// i = 0, j = 0: indices y: 1,0,1, x: 1,0,1  for Fixed-point

// i = 0, j = w-1: indices y: 1,0,1, x: w-2, w-1, w-1

// i = 0, j = 1, ..., w-2: indices y: 1,0,1, x: j-1,j,j+1

// i = h-1, j = 0: indices y: h-2,h-1,h-1, x: 1,0,1

// i = h-1, j = w-1: indices y: h-2,h-1,h-1, x: w-2, w-1, w-1

// i = h-1, j = 1, ..., w-2: indices y: h-2,h-1,h-1, x: j-1,j,j+1

// i = 1,..,h-2, j = 1,..,w-2: indices y: i-1,i,i+1, x: j-1,j,j+1

// i = 1,..,h-2, j = 0: indices y: i-1,i,i+1, x: 1,0,1

// i = 1,..,h-2, j = w-1: indices y: i-1,i,i+1, x: w-2,w-1,w-1

// i = 0, j = 0: indices y: 1,0,1, x: 1,0,1  for Fixed-point

// i = 0, j = w-1: indices y: 1,0,1, x: w-2, w-1, w-1

// i = 0, j = 1, ..., w-2: indices y: 1,0,1, x: j-1,j,j+1

// i = h-1, j = 0: indices y: h-2,h-1,h-1, x: 1,0,1

// i = h-1, j = w-1: indices y: h-2,h-1,h-1, x: w-2, w-1, w-1

// i = h-1, j = 1, ..., w-2: indices y: h-2,h-1,h-1, x: j-1,j,j+1

// i = 1,..,h-2, j = 1,..,w-2: indices y: i-1,i,i+1, x: j-1,j,j+1

// i = 1,..,h-2, j = 0: indices y: i-1,i,i+1, x: 1,0,1

// i = 1,..,h-2, j = w-1: indices y: i-1,i,i+1, x: w-2,w-1,w-1

#define ADM_CM_ACCUM_ROUND_avx512(x, thr, shift_xsub, x_sq, add_shift_xsq, shift_xsq, val, \
                           add_shift_xcub, shift_xcub, accum_inner_lo, accum_inner_hi) \
{ \
    x = _mm512_sub_epi32(_mm512_abs_epi32(x), _mm512_slli_epi32(thr, shift_xsub)); \
    x = _mm512_max_epi32(x, _mm512_setzero_si512()); \
    __m512i x_sq_lo = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(x, x), _mm512_set1_epi64(add_shift_xsq)), shift_xsq); \
    __m512i x_sq_hi = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(_mm512_srli_epi64(x, 32), _mm512_srli_epi64(x, 32)), _mm512_set1_epi64(add_shift_xsq)), shift_xsq); \
    x_sq_lo = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(x_sq_lo, x), _mm512_set1_epi64(add_shift_xcub)), shift_xcub); \
    x_sq_hi = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(x_sq_hi, _mm512_srli_epi64(x, 32)), _mm512_set1_epi64(add_shift_xcub)), shift_xcub); \
    accum_inner_lo = _mm512_add_epi64(accum_inner_lo, x_sq_lo); \
    accum_inner_hi = _mm512_add_epi64(accum_inner_hi, x_sq_hi); \
}

#define ADM_CM_ACCUM_APPROX_avx512(x, thr, shift_xsub, scale_f, facc) \
{ \
    const __m512i xx_ = _mm512_max_epi32(_mm512_sub_epi32(_mm512_abs_epi32(x), _mm512_slli_epi32(thr, shift_xsub)), _mm512_setzero_si512()); \
    const __m512 xf_ = _mm512_cvtepi32_ps(xx_); \
    facc = _mm512_fmadd_ps(_mm512_mul_ps(xf_, xf_), _mm512_mul_ps(xf_, scale_f), facc); \
}

#define I4_ADM_CM_ACCUM_APPROX_avx512(x, thr, shift_xsub, scale_d, dacc) \
{ \
    const __m512i xx_ = _mm512_max_epi64(_mm512_sub_epi64(_mm512_abs_epi64(x), _mm512_srli_epi64(thr, shift_xsub)), _mm512_setzero_si512()); \
    const __m512d xd_ = _mm512_cvtepi64_pd(xx_); \
    dacc = _mm512_fmadd_pd(_mm512_mul_pd(xd_, xd_), _mm512_mul_pd(xd_, scale_d), dacc); \
}

#define I4_ADM_CM_ACCUM_ROUND_avx512(x, thr, shift_xsub, x_sq, add_shift_xsq, shift_xsq, val, \
                           add_shift_xcub, shift_xcub, accum_inner) \
{ \
    x = _mm512_sub_epi64(_mm512_abs_epi64(x), _mm512_srli_epi64(thr, shift_xsub)); \
    x = _mm512_max_epi64(x, _mm512_setzero_si512()); \
    __m512i x_sq = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(x, x), _mm512_set1_epi64(add_shift_xsq)), shift_xsq); \
    x_sq = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(x_sq, x), _mm512_set1_epi64(add_shift_xcub)), shift_xcub); \
    accum_inner = _mm512_add_epi64(accum_inner, x_sq); \
}

void adm_decouple_avx512_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                         double adm_enhn_gain_limit, int32_t* adm_div_lookup)
{
    const float const_cos_1deg_sq = ADM_COS_1DEG_SQ;

    const adm_dwt_band_t *ref = &buf->ref_dwt2;
    const adm_dwt_band_t *dis = &buf->dis_dwt2;
    const adm_dwt_band_t *r = &buf->decouple_r;
    const adm_dwt_band_t *a = &buf->decouple_a;
    const int16_t *const ref_h = ref->band_h + src_row * stride;
    const int16_t *const ref_v = ref->band_v + src_row * stride;
    const int16_t *const ref_d = ref->band_d + src_row * stride;
    const int16_t *const dis_h = dis->band_h + src_row * stride;
    const int16_t *const dis_v = dis->band_v + src_row * stride;
    const int16_t *const dis_d = dis->band_d + src_row * stride;
    int16_t *const r_h = r->band_h + dst_row * stride;
    int16_t *const r_v = r->band_v + dst_row * stride;
    int16_t *const r_d = r->band_d + dst_row * stride;
    int16_t *const a_h = a->band_h + dst_row * stride;
    int16_t *const a_v = a->band_v + dst_row * stride;
    int16_t *const a_d = a->band_d + dst_row * stride;

#define ADM_DIV_PROD(div, t) \
            _mm512_add_epi32(_mm512_slli_epi32(_mm512_mullo_epi32(_mm512_srai_epi32(div, 16), t), 1), \
                             _mm512_srai_epi32(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_and_si512(div, mask_lo16), t), const_16384_32b), 15))
#define DEC0_BLOCK(M) { \
            __m512i oh = _mm512_cvtepi16_epi32(_mm256_maskz_loadu_epi16(M, ref_h + j)); \
            __m512i ov = _mm512_cvtepi16_epi32(_mm256_maskz_loadu_epi16(M, ref_v + j)); \
            __m512i od = _mm512_cvtepi16_epi32(_mm256_maskz_loadu_epi16(M, ref_d + j)); \
            __m512i th = _mm512_cvtepi16_epi32(_mm256_maskz_loadu_epi16(M, dis_h + j)); \
            __m512i tv = _mm512_cvtepi16_epi32(_mm256_maskz_loadu_epi16(M, dis_v + j)); \
            __m512i td = _mm512_cvtepi16_epi32(_mm256_maskz_loadu_epi16(M, dis_d + j)); \
\
            /* Calculate angle_flag using double precision */ \
            __m512i oh_ov = _mm512_or_si512(_mm512_and_si512(oh, _mm512_set1_epi32(0xFFFF)), _mm512_slli_epi32(ov, 16)); \
            __m512i th_tv = _mm512_or_si512(_mm512_and_si512(th, _mm512_set1_epi32(0xFFFF)), _mm512_slli_epi32(tv, 16)); \
\
            __m512i o_mag_sq = _mm512_madd_epi16(oh_ov, oh_ov); \
            __m512i ot_dp = _mm512_madd_epi16(oh_ov, th_tv); \
            __m512i t_mag_sq = _mm512_madd_epi16(th_tv, th_tv); \
\
            __m512 ot_dp_ps = _mm512_mul_ps(inv_4096, _mm512_cvtepi32_ps(ot_dp)); \
            __m512 o_mag_sq_ps = _mm512_mul_ps(inv_4096, _mm512_cvtepi32_ps(o_mag_sq)); \
            __m512 t_mag_sq_ps = _mm512_mul_ps(inv_4096, _mm512_cvtepi32_ps(t_mag_sq)); \
\
            __mmask16 gt_0 = _mm512_cmp_ps_mask(ot_dp_ps, _mm512_setzero_ps(), 13); \
            __m512d ot_dp_pd_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(ot_dp_ps)); \
            __m512d ot_dp_pd_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(ot_dp_ps, 1)); \
            __m512d ot_dp_sq_lo = _mm512_mul_pd(ot_dp_pd_lo, ot_dp_pd_lo); \
            __m512d ot_dp_sq_hi = _mm512_mul_pd(ot_dp_pd_hi, ot_dp_pd_hi); \
            __m512d o_mag_sq_pd_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(o_mag_sq_ps)); \
            __m512d o_mag_sq_pd_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(o_mag_sq_ps, 1)); \
            __m512d t_mag_sq_pd_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(t_mag_sq_ps)); \
            __m512d t_mag_sq_pd_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(t_mag_sq_ps, 1)); \
            __m512d o_mag_sq_t_mag_sq_lo = _mm512_mul_pd(o_mag_sq_pd_lo, t_mag_sq_pd_lo); \
            __m512d o_mag_sq_t_mag_sq_hi = _mm512_mul_pd(o_mag_sq_pd_hi, t_mag_sq_pd_hi); \
            __m512d ot_mag_sq_cos1_lo = _mm512_mul_pd(o_mag_sq_t_mag_sq_lo, cos_1deg_sq_pd); \
            __m512d ot_mag_sq_cos1_hi = _mm512_mul_pd(o_mag_sq_t_mag_sq_hi, cos_1deg_sq_pd); \
            __mmask8 cmp_ot_cosot_mag_lo = _mm512_cmp_pd_mask(ot_dp_sq_lo, ot_mag_sq_cos1_lo, 13); \
            __mmask8 cmp_ot_cosot_mag_hi = _mm512_cmp_pd_mask(ot_dp_sq_hi, ot_mag_sq_cos1_hi, 13); \
            __mmask16 angle_flag = _kand_mask16(gt_0, cmp_ot_cosot_mag_lo | ((__mmask16)cmp_ot_cosot_mag_hi << 8)); \
\
            __m512i oh_div = _mm512_i32gather_epi32(_mm512_add_epi32(oh, _mm512_set1_epi32(32768)), adm_div_lookup, 4); \
            __m512i ov_div = _mm512_i32gather_epi32(_mm512_add_epi32(ov, _mm512_set1_epi32(32768)), adm_div_lookup, 4); \
            __m512i od_div = _mm512_i32gather_epi32(_mm512_add_epi32(od, _mm512_set1_epi32(32768)), adm_div_lookup, 4); \
\
            /* (lookup * t + 16384) >> 15 without 64 bit lanes: with lookup = l1 * 65536 + l0, l0 in [0, 65535] and \
             * |l1| <= 2^14, the product is l1 * t * 65536 + l0 * t, so the result is 2 * l1 * t + ((l0 * t + 16384) >> 15) \
             * exactly. t is a 16 bit value, so both products and the sum are below 2^31. */ \
            const __m512i mask_lo16 = _mm512_set1_epi32(0xFFFF); \
            const __m512i const_16384_32b = _mm512_set1_epi32(16384); \
            __m512i tmp_kh = ADM_DIV_PROD(oh_div, th); \
            __m512i tmp_kv = ADM_DIV_PROD(ov_div, tv); \
            __m512i tmp_kd = ADM_DIV_PROD(od_div, td); \
\
            /* Handle division by zero */ \
            __mmask16 eqz_oh = _mm512_cmp_epi32_mask(oh, _mm512_setzero_si512(), 0); \
            __mmask16 eqz_ov = _mm512_cmp_epi32_mask(ov, _mm512_setzero_si512(), 0); \
            __mmask16 eqz_od = _mm512_cmp_epi32_mask(od, _mm512_setzero_si512(), 0); \
\
            tmp_kh = _mm512_mask_blend_epi32(eqz_oh, tmp_kh, _mm512_set1_epi32(32768)); \
            tmp_kv = _mm512_mask_blend_epi32(eqz_ov, tmp_kv, _mm512_set1_epi32(32768)); \
            tmp_kd = _mm512_mask_blend_epi32(eqz_od, tmp_kd, _mm512_set1_epi32(32768)); \
\
            /* clamp to [0, 32768] */ \
            tmp_kh = _mm512_max_epi32(tmp_kh, _mm512_setzero_si512()); \
            tmp_kh = _mm512_min_epi32(tmp_kh, _mm512_set1_epi32(32768)); \
            tmp_kv = _mm512_max_epi32(tmp_kv, _mm512_setzero_si512()); \
            tmp_kv = _mm512_min_epi32(tmp_kv, _mm512_set1_epi32(32768)); \
            tmp_kd = _mm512_max_epi32(tmp_kd, _mm512_setzero_si512()); \
            tmp_kd = _mm512_min_epi32(tmp_kd, _mm512_set1_epi32(32768)); \
\
            /* calculate rst values: ((kh * oh) + 16384) >> 15 */ \
            __m512i rst_h = _mm512_mullo_epi32(tmp_kh, oh); \
            __m512i rst_v = _mm512_mullo_epi32(tmp_kv, ov); \
            __m512i rst_d = _mm512_mullo_epi32(tmp_kd, od); \
\
            rst_h = _mm512_add_epi32(rst_h, const_16384_32b); \
            rst_v = _mm512_add_epi32(rst_v, const_16384_32b); \
            rst_d = _mm512_add_epi32(rst_d, const_16384_32b); \
\
            rst_h = _mm512_srai_epi32(rst_h, 15); \
            rst_v = _mm512_srai_epi32(rst_v, 15); \
            rst_d = _mm512_srai_epi32(rst_d, 15); \
\
            /* The signs of rst_*_f = (k / 32768) * (o / 64) with k clamped to [0, 32768]: it is positive where k > 0 and */ \
            /* o > 0, negative where k > 0 and o < 0, and zero where k == 0. Both factors are exact in float. */ \
            const __m512i zero_i = _mm512_setzero_si512(); \
            const __mmask16 pos_kh = _mm512_cmpgt_epi32_mask(tmp_kh, zero_i); \
            const __mmask16 pos_kv = _mm512_cmpgt_epi32_mask(tmp_kv, zero_i); \
            const __mmask16 pos_kd = _mm512_cmpgt_epi32_mask(tmp_kd, zero_i); \
            __mmask16 gt0_rst_h_f = _mm512_mask_cmpgt_epi32_mask(pos_kh, oh, zero_i); \
            __mmask16 lt0_rst_h_f = _mm512_mask_cmplt_epi32_mask(pos_kh, oh, zero_i); \
            __mmask16 gt0_rst_v_f = _mm512_mask_cmpgt_epi32_mask(pos_kv, ov, zero_i); \
            __mmask16 lt0_rst_v_f = _mm512_mask_cmplt_epi32_mask(pos_kv, ov, zero_i); \
            __mmask16 gt0_rst_d_f = _mm512_mask_cmpgt_epi32_mask(pos_kd, od, zero_i); \
            __mmask16 lt0_rst_d_f = _mm512_mask_cmplt_epi32_mask(pos_kd, od, zero_i); \
\
            __m512i rst_h_gain, rst_v_gain, rst_d_gain; \
            if (gain_is_int) { \
                /* an integer gain makes the product exact, and |rst| <= 32768 keeps it within int32 */ \
                rst_h_gain = _mm512_mullo_epi32(rst_h, gain_i); \
                rst_v_gain = _mm512_mullo_epi32(rst_v, gain_i); \
                rst_d_gain = _mm512_mullo_epi32(rst_d, gain_i); \
            } else { \
                /* Apply gain using double precision to match scalar accuracy */ \
                __m512d adm_gain_d = _mm512_set1_pd(adm_enhn_gain_limit); \
                __m512d rst_h_gainlo_d = _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti32x8_epi32(rst_h, 0)), adm_gain_d); \
                __m512d rst_h_gainhi_d = _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti32x8_epi32(rst_h, 1)), adm_gain_d); \
                rst_h_gain = _mm512_inserti32x8(_mm512_castsi256_si512(_mm512_cvttpd_epi32(rst_h_gainlo_d)), _mm512_cvttpd_epi32(rst_h_gainhi_d), 1); \
                __m512d rst_v_gainlo_d = _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti32x8_epi32(rst_v, 0)), adm_gain_d); \
                __m512d rst_v_gainhi_d = _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti32x8_epi32(rst_v, 1)), adm_gain_d); \
                rst_v_gain = _mm512_inserti32x8(_mm512_castsi256_si512(_mm512_cvttpd_epi32(rst_v_gainlo_d)), _mm512_cvttpd_epi32(rst_v_gainhi_d), 1); \
                __m512d rst_d_gainlo_d = _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti32x8_epi32(rst_d, 0)), adm_gain_d); \
                __m512d rst_d_gainhi_d = _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti32x8_epi32(rst_d, 1)), adm_gain_d); \
                rst_d_gain = _mm512_inserti32x8(_mm512_castsi256_si512(_mm512_cvttpd_epi32(rst_d_gainlo_d)), _mm512_cvttpd_epi32(rst_d_gainhi_d), 1); \
            } \
\
            __m512i h_min = _mm512_min_epi32(rst_h_gain, th); \
            __m512i v_min = _mm512_min_epi32(rst_v_gain, tv); \
            __m512i d_min = _mm512_min_epi32(rst_d_gain, td); \
\
            __m512i h_max = _mm512_max_epi32(rst_h_gain, th); \
            __m512i v_max = _mm512_max_epi32(rst_v_gain, tv); \
            __m512i d_max = _mm512_max_epi32(rst_d_gain, td); \
\
            h_min = _mm512_mask_blend_epi32(gt0_rst_h_f, _mm512_setzero_epi32(), h_min); \
            h_max = _mm512_mask_blend_epi32(lt0_rst_h_f, _mm512_setzero_epi32(), h_max); \
            v_min = _mm512_mask_blend_epi32(gt0_rst_v_f, _mm512_setzero_epi32(), v_min); \
            v_max = _mm512_mask_blend_epi32(lt0_rst_v_f, _mm512_setzero_epi32(), v_max); \
            d_min = _mm512_mask_blend_epi32(gt0_rst_d_f, _mm512_setzero_epi32(), d_min); \
            d_max = _mm512_mask_blend_epi32(lt0_rst_d_f, _mm512_setzero_epi32(), d_max); \
\
            __mmask16 mask_min_max_h = _kor_mask16(gt0_rst_h_f, lt0_rst_h_f); \
            __mmask16 mask_min_max_v = _kor_mask16(gt0_rst_v_f, lt0_rst_v_f); \
            __mmask16 mask_min_max_d = _kor_mask16(gt0_rst_d_f, lt0_rst_d_f); \
\
            __m512i h_min_max = _mm512_or_si512(h_min, h_max); \
            __m512i v_min_max = _mm512_or_si512(v_min, v_max); \
            __m512i d_min_max = _mm512_or_si512(d_min, d_max); \
\
            h_min_max = _mm512_mask_blend_epi32(mask_min_max_h, rst_h, h_min_max); \
            v_min_max = _mm512_mask_blend_epi32(mask_min_max_v, rst_v, v_min_max); \
            d_min_max = _mm512_mask_blend_epi32(mask_min_max_d, rst_d, d_min_max); \
\
            rst_h = _mm512_mask_blend_epi32(angle_flag, rst_h, h_min_max); \
            rst_v = _mm512_mask_blend_epi32(angle_flag, rst_v, v_min_max); \
            rst_d = _mm512_mask_blend_epi32(angle_flag, rst_d, d_min_max); \
\
            th = _mm512_sub_epi32(th, rst_h); \
            tv = _mm512_sub_epi32(tv, rst_v); \
            td = _mm512_sub_epi32(td, rst_d); \
\
            /*__m512i perm = _mm512_set_epi16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0); */ \
            int16_t values[32] = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}; \
\
            __m512i perm = _mm512_loadu_si512((void const*)values); \
            rst_h = _mm512_permutexvar_epi16(perm, rst_h); \
            rst_v = _mm512_permutexvar_epi16(perm, rst_v); \
            rst_d = _mm512_permutexvar_epi16(perm, rst_d); \
            th = _mm512_permutexvar_epi16(perm, th); \
            tv = _mm512_permutexvar_epi16(perm, tv); \
            td = _mm512_permutexvar_epi16(perm, td); \
\
            _mm256_mask_storeu_epi16(r_h + j, M, _mm512_castsi512_si256(rst_h)); \
            _mm256_mask_storeu_epi16(r_v + j, M, _mm512_castsi512_si256(rst_v)); \
            _mm256_mask_storeu_epi16(r_d + j, M, _mm512_castsi512_si256(rst_d)); \
            _mm256_mask_storeu_epi16(a_h + j, M, _mm512_castsi512_si256(th)); \
            _mm256_mask_storeu_epi16(a_v + j, M, _mm512_castsi512_si256(tv)); \
            _mm256_mask_storeu_epi16(a_d + j, M, _mm512_castsi512_si256(td)); \
\
}
    __m512 inv_4096 = _mm512_set1_ps(1.0f / 4096.0f);
    const bool gain_is_int = adm_enhn_gain_limit == floor(adm_enhn_gain_limit) && fabs(adm_enhn_gain_limit) <= 65535.0;
    const __m512i gain_i = _mm512_set1_epi32(gain_is_int ? (int32_t) adm_enhn_gain_limit : 0);
    __m512d cos_1deg_sq_pd = _mm512_set1_pd(const_cos_1deg_sq);

    {
        const __mmask16 full = (__mmask16)0xFFFF;
        int j = left;
        for (; j + 16 <= right; j += 16)
            DEC0_BLOCK(full)
        if (j < right) {
            const __mmask16 m = (__mmask16)((1u << (right - j)) - 1);
            DEC0_BLOCK(m)
        }
    }
#undef DEC0_BLOCK
#undef ADM_DIV_PROD
}

#define calc_angle(ot_dp, o_mag_sq, t_mag_sq, angle_flag) \
{ \
angle_flag = ((((float)ot_dp / 4096.0) >= 0.0f) && \
                (((float)ot_dp / 4096.0) * ((float)ot_dp / 4096.0) >= \
                    cos_1deg_sq * ((float)o_mag_sq / 4096.0) * ((float)t_mag_sq / 4096.0))); \
} \

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#define extract_epi64 _mm256_extract_epi64
#else
static inline int64_t extract_epi64(__m256i a, const int index)
{
    // Fallback for 32-bit where _mm256_extract_epi64 is not available.
    // Based on how GCC implements _mm256_extract_epi64.
    // Uses a switch to ensure constant indices since clang will complain.
    switch (index) {
    case 0: {
        __m128i y = _mm256_extractf128_si256(a, 0);
        return ((uint64_t)_mm_extract_epi32(y, 1) << 32) | (unsigned)_mm_extract_epi32(y, 0);
    }
    case 1: {
        __m128i y = _mm256_extractf128_si256(a, 0);
        return ((uint64_t)_mm_extract_epi32(y, 3) << 32) | (unsigned)_mm_extract_epi32(y, 2);
    }
    case 2: {
        __m128i y = _mm256_extractf128_si256(a, 1);
        return ((uint64_t)_mm_extract_epi32(y, 1) << 32) | (unsigned)_mm_extract_epi32(y, 0);
    }
    case 3: {
        __m128i y = _mm256_extractf128_si256(a, 1);
        return ((uint64_t)_mm_extract_epi32(y, 3) << 32) | (unsigned)_mm_extract_epi32(y, 2);
    }
    default: return 0;
    }
}
#endif

static inline __mmask8 adm_angle_mask8(__m512i dp, __m512i om, __m512i tm, __m512d cos_d)
{
    const __m512d k = _mm512_set1_pd(1.0 / 4096.0);
    __m512d fdp = _mm512_mul_pd(_mm512_cvtps_pd(_mm512_cvtepi64_ps(dp)), k);
    __m512d fom = _mm512_mul_pd(_mm512_cvtps_pd(_mm512_cvtepi64_ps(om)), k);
    __m512d ftm = _mm512_mul_pd(_mm512_cvtps_pd(_mm512_cvtepi64_ps(tm)), k);
    __m512d rhs = _mm512_mul_pd(_mm512_mul_pd(cos_d, fom), ftm);
    return _mm512_cmp_pd_mask(fdp, _mm512_setzero_pd(), _CMP_GE_OQ) &
           _mm512_cmp_pd_mask(_mm512_mul_pd(fdp, fdp), rhs, _CMP_GE_OQ);
}

static inline __m512i adm_widen_lo(__m512i x) { return _mm512_unpacklo_epi32(x, _mm512_srai_epi32(x, 31)); }
static inline __m512i adm_widen_hi(__m512i x) { return _mm512_unpackhi_epi32(x, _mm512_srai_epi32(x, 31)); }
static inline __m512i adm_narrow(__m512i lo, __m512i hi)
{
    return _mm512_castps_si512(_mm512_shuffle_ps(_mm512_castsi512_ps(lo), _mm512_castsi512_ps(hi), 0x88));
}

void adm_decouple_s123_avx512_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                              double adm_enhn_gain_limit, int32_t* adm_div_lookup)
{
    const float cos_1deg_sq = ADM_COS_1DEG_SQ;

    const i4_adm_dwt_band_t *ref = &buf->i4_ref_dwt2;
    const i4_adm_dwt_band_t *dis = &buf->i4_dis_dwt2;
    const i4_adm_dwt_band_t *r = &buf->i4_decouple_r;
    const i4_adm_dwt_band_t *a = &buf->i4_decouple_a;
    const int32_t *const ref_h = ref->band_h + src_row * stride;
    const int32_t *const ref_v = ref->band_v + src_row * stride;
    const int32_t *const ref_d = ref->band_d + src_row * stride;
    const int32_t *const dis_h = dis->band_h + src_row * stride;
    const int32_t *const dis_v = dis->band_v + src_row * stride;
    const int32_t *const dis_d = dis->band_d + src_row * stride;
    int32_t *const r_h = r->band_h + dst_row * stride;
    int32_t *const r_v = r->band_v + dst_row * stride;
    int32_t *const r_d = r->band_d + dst_row * stride;
    int32_t *const a_h = a->band_h + dst_row * stride;
    int32_t *const a_v = a->band_v + dst_row * stride;
    int32_t *const a_d = a->band_d + dst_row * stride;
    // * The computation of the score is not required for the regions
    // which lie outside the frame borders
    
#define DEC_BLOCK(M) { \
        /* oh, ov, od, th, tv, td as int32 * 16 elements */ \
        __m512i oh_epi32 = _mm512_maskz_loadu_epi32(M, ref_h + j); \
        __m512i ov_epi32 = _mm512_maskz_loadu_epi32(M, ref_v + j); \
        __m512i od_epi32 = _mm512_maskz_loadu_epi32(M, ref_d + j); \
        __m512i th_epi32 = _mm512_maskz_loadu_epi32(M, dis_h + j); \
        __m512i tv_epi32 = _mm512_maskz_loadu_epi32(M, dis_v + j); \
        __m512i td_epi32 = _mm512_maskz_loadu_epi32(M, dis_d + j); \
\
			/* oh, ov, od, th, tv, td as int64 */ \
        __m512i oh_lo_epi64 = adm_widen_lo(oh_epi32); \
        __m512i oh_hi_epi64 = adm_widen_hi(oh_epi32); \
        __m512i ov_lo_epi64 = adm_widen_lo(ov_epi32); \
        __m512i ov_hi_epi64 = adm_widen_hi(ov_epi32); \
        __m512i od_lo_epi64 = adm_widen_lo(od_epi32); \
        __m512i od_hi_epi64 = adm_widen_hi(od_epi32); \
        __m512i th_lo_epi64 = adm_widen_lo(th_epi32); \
        __m512i th_hi_epi64 = adm_widen_hi(th_epi32); \
        __m512i tv_lo_epi64 = adm_widen_lo(tv_epi32); \
        __m512i tv_hi_epi64 = adm_widen_hi(tv_epi32); \
        __m512i td_lo_epi64 = adm_widen_lo(td_epi32); \
        __m512i td_hi_epi64 = adm_widen_hi(td_epi32); \
\
        /* ot_dp, o_mag_sq, t_mag_sq as int64 */ \
        __m512i ot_dp_lo_epi64 = _mm512_add_epi64(_mm512_mul_epi32(oh_lo_epi64, th_lo_epi64), \
                                                  _mm512_mul_epi32(ov_lo_epi64, tv_lo_epi64)); \
        __m512i ot_dp_hi_epi64 = _mm512_add_epi64(_mm512_mul_epi32(oh_hi_epi64, th_hi_epi64), \
                                                  _mm512_mul_epi32(ov_hi_epi64, tv_hi_epi64)); \
        __m512i o_mag_sq_lo_epi64 = _mm512_add_epi64(_mm512_mul_epi32(oh_lo_epi64, oh_lo_epi64), \
                                                  _mm512_mul_epi32(ov_lo_epi64, ov_lo_epi64)); \
        __m512i o_mag_sq_hi_epi64 = _mm512_add_epi64(_mm512_mul_epi32(oh_hi_epi64, oh_hi_epi64), \
                                                  _mm512_mul_epi32(ov_hi_epi64, ov_hi_epi64)); \
        __m512i t_mag_sq_lo_epi64 = _mm512_add_epi64(_mm512_mul_epi32(th_lo_epi64, th_lo_epi64), \
                                                  _mm512_mul_epi32(tv_lo_epi64, tv_lo_epi64)); \
        __m512i t_mag_sq_hi_epi64 = _mm512_add_epi64(_mm512_mul_epi32(th_hi_epi64, th_hi_epi64), \
                                                  _mm512_mul_epi32(tv_hi_epi64, tv_hi_epi64)); \
\
        const __m512d cos_1deg_sq_d = _mm512_set1_pd((double)cos_1deg_sq); \
        const __mmask8 angle_lo_m = adm_angle_mask8(ot_dp_lo_epi64, o_mag_sq_lo_epi64, t_mag_sq_lo_epi64, cos_1deg_sq_d); \
        const __mmask8 angle_hi_m = adm_angle_mask8(ot_dp_hi_epi64, o_mag_sq_hi_epi64, t_mag_sq_hi_epi64, cos_1deg_sq_d); \
\
        __m512i abs_oh_epi32 = _mm512_abs_epi32(oh_epi32); \
        __m512i abs_ov_epi32 = _mm512_abs_epi32(ov_epi32); \
        __m512i abs_od_epi32 = _mm512_abs_epi32(od_epi32); \
\
        /* cmpgt_epi32 returns 1 : 0 if a < b. We really want -1 : 1 to match c code, so we include an or_si256. */ \
        __m512i kh_sign_epi32 = _mm512_mask_blend_epi32(_mm512_cmplt_epi32_mask(oh_epi32, _mm512_setzero_si512()), const_1_epi32, const_n1_epi32); \
        __m512i kv_sign_epi32 = _mm512_mask_blend_epi32(_mm512_cmplt_epi32_mask(ov_epi32, _mm512_setzero_si512()), const_1_epi32, const_n1_epi32); \
        __m512i kd_sign_epi32 = _mm512_mask_blend_epi32(_mm512_cmplt_epi32_mask(od_epi32, _mm512_setzero_si512()), const_1_epi32, const_n1_epi32); \
\
        __m512i kh_shift_epi32 =  _mm512_sub_epi32(_mm512_set1_epi32(17), _mm512_lzcnt_epi32(abs_oh_epi32)); \
        __m512i tmp_kh_msb_epi32 = _mm512_srlv_epi32( _mm512_add_epi32(abs_oh_epi32, \
                                                                       _mm512_sllv_epi32(const_1_epi32, \
                                                                                         _mm512_sub_epi32(kh_shift_epi32, const_1_epi32))), kh_shift_epi32); \
        __mmask16 mask_kh_msb = _mm512_cmp_epi32_mask(abs_oh_epi32,const_32768_epi32,_MM_CMPINT_LT); \
        __m512i kh_msb_epi32 = _mm512_mask_blend_epi32(mask_kh_msb, tmp_kh_msb_epi32, abs_oh_epi32); \
        kh_shift_epi32 = _mm512_mask_blend_epi32(mask_kh_msb, kh_shift_epi32, _mm512_setzero_si512()); \
\
        __m512i kv_shift_epi32 =  _mm512_sub_epi32(_mm512_set1_epi32(17), _mm512_lzcnt_epi32(abs_ov_epi32)); \
        __m512i tmp_kv_msb_epi32 = _mm512_srlv_epi32( _mm512_add_epi32(abs_ov_epi32, \
                                                                       _mm512_sllv_epi32(const_1_epi32, \
                                                                                         _mm512_sub_epi32(kv_shift_epi32, const_1_epi32))), kv_shift_epi32); \
        __mmask16 mask_kv_msb = _mm512_cmp_epi32_mask(abs_ov_epi32,const_32768_epi32,_MM_CMPINT_LT); \
        __m512i kv_msb_epi32 = _mm512_mask_blend_epi32(mask_kv_msb, tmp_kv_msb_epi32, abs_ov_epi32); \
        kv_shift_epi32 = _mm512_mask_blend_epi32(mask_kv_msb, kv_shift_epi32, _mm512_setzero_si512()); \
\
        __m512i kd_shift_epi32 =  _mm512_sub_epi32(_mm512_set1_epi32(17), _mm512_lzcnt_epi32(abs_od_epi32)); \
        __m512i tmp_kd_msb_epi32 = _mm512_srlv_epi32( _mm512_add_epi32(abs_od_epi32, \
                                                                       _mm512_sllv_epi32(const_1_epi32, \
                                                                                         _mm512_sub_epi32(kd_shift_epi32, const_1_epi32))), kd_shift_epi32); \
        __mmask16 mask_kd_msb = _mm512_cmp_epi32_mask(abs_od_epi32,const_32768_epi32,_MM_CMPINT_LT); \
        __m512i kd_msb_epi32 = _mm512_mask_blend_epi32(mask_kd_msb, tmp_kd_msb_epi32, abs_od_epi32); \
        kd_shift_epi32 = _mm512_mask_blend_epi32(mask_kd_msb, kd_shift_epi32, _mm512_setzero_si512()); \
\
         /* tmp_kh as int64 */ \
         __m512i div_lookup_kh_epi32 = _mm512_i32gather_epi32(_mm512_add_epi32(kh_msb_epi32, const_32768_epi32),adm_div_lookup, 4); \
         __m512i one_kh_shift_epi32 = _mm512_sllv_epi32(const_1_epi32, _mm512_add_epi32(const_14_epi32, kh_shift_epi32)); \
         __m512i fifteen_kh_epi32 = _mm512_add_epi32(const_15_epi32, kh_shift_epi32); \
         __m512i tmp_kh_lo_cond2_epi64 = _mm512_mul_epi32(                  adm_widen_lo(div_lookup_kh_epi32), \
                                                           _mm512_mul_epi32(th_lo_epi64, \
                                                                            adm_widen_lo(kh_sign_epi32))); \
         tmp_kh_lo_cond2_epi64 = _mm512_srav_epi64(_mm512_add_epi64(tmp_kh_lo_cond2_epi64, \
                                             adm_widen_lo(one_kh_shift_epi32)), \
                                             adm_widen_lo(fifteen_kh_epi32)); \
         __mmask16 mask_kh_lo = _mm512_cmpeq_epi64_mask( oh_lo_epi64, const_0_epi64); \
         __m512i tmp_kh_lo_epi64 = _mm512_mask_blend_epi64(mask_kh_lo, tmp_kh_lo_cond2_epi64, const_32768_epi64); \
         __m512i tmp_kh_hi_cond2_epi64 = _mm512_mul_epi32(                  adm_widen_hi(div_lookup_kh_epi32), \
                                                           _mm512_mul_epi32(th_hi_epi64, \
                                                                            adm_widen_hi(kh_sign_epi32))); \
         tmp_kh_hi_cond2_epi64 = _mm512_srav_epi64(_mm512_add_epi64(tmp_kh_hi_cond2_epi64, \
                                            adm_widen_hi(one_kh_shift_epi32)), \
                                            adm_widen_hi(fifteen_kh_epi32)); \
         __mmask16 mask_kh_hi = _mm512_cmpeq_epi64_mask( oh_hi_epi64, const_0_epi64); \
         __m512i tmp_kh_hi_epi64 = _mm512_mask_blend_epi64(mask_kh_hi, tmp_kh_hi_cond2_epi64, const_32768_epi64); \
          /* tmp_kv as int64 */ \
         __m512i div_lookup_kv_epi32 = _mm512_i32gather_epi32(_mm512_add_epi32(kv_msb_epi32, const_32768_epi32),adm_div_lookup, 4); \
         __m512i one_kv_shift_epi32 = _mm512_sllv_epi32(const_1_epi32, _mm512_add_epi32(const_14_epi32, kv_shift_epi32)); \
         __m512i fifteen_kv_epi32 = _mm512_add_epi32(const_15_epi32, kv_shift_epi32); \
         __m512i tmp_kv_lo_cond2_epi64 = _mm512_mul_epi32(                  adm_widen_lo(div_lookup_kv_epi32), \
                                                           _mm512_mul_epi32(tv_lo_epi64, \
                                                                            adm_widen_lo(kv_sign_epi32))); \
         tmp_kv_lo_cond2_epi64 = _mm512_srav_epi64(_mm512_add_epi64(tmp_kv_lo_cond2_epi64, \
                                            adm_widen_lo(one_kv_shift_epi32)), \
                                            adm_widen_lo(fifteen_kv_epi32)); \
         __mmask16 mask_kv_lo = _mm512_cmpeq_epi64_mask( ov_lo_epi64, const_0_epi64); \
         __m512i tmp_kv_lo_epi64 = _mm512_mask_blend_epi64(mask_kv_lo, tmp_kv_lo_cond2_epi64, const_32768_epi64); \
         __m512i tmp_kv_hi_cond2_epi64 = _mm512_mul_epi32(                  adm_widen_hi(div_lookup_kv_epi32), \
                                                           _mm512_mul_epi32(tv_hi_epi64, \
                                                                            adm_widen_hi(kv_sign_epi32))); \
         tmp_kv_hi_cond2_epi64 = _mm512_srav_epi64(_mm512_add_epi64(tmp_kv_hi_cond2_epi64, \
                                            adm_widen_hi(one_kv_shift_epi32)), \
                                            adm_widen_hi(fifteen_kv_epi32)); \
         __mmask16 mask_kv_hi = _mm512_cmpeq_epi64_mask( ov_hi_epi64, const_0_epi64); \
         __m512i tmp_kv_hi_epi64 = _mm512_mask_blend_epi64(mask_kv_hi, tmp_kv_hi_cond2_epi64, const_32768_epi64); \
         /* tmp_kd as int64 */ \
         __m512i div_lookup_kd_epi32 = _mm512_i32gather_epi32(_mm512_add_epi32(kd_msb_epi32, const_32768_epi32),adm_div_lookup, 4); \
         __m512i one_kd_shift_epi32 = _mm512_sllv_epi32(const_1_epi32, _mm512_add_epi32(const_14_epi32, kd_shift_epi32)); \
         __m512i fifteen_kd_epi32 = _mm512_add_epi32(const_15_epi32, kd_shift_epi32); \
         __m512i tmp_kd_lo_cond2_epi64 = _mm512_mul_epi32(                  adm_widen_lo(div_lookup_kd_epi32), \
                                                           _mm512_mul_epi32(td_lo_epi64, \
                                                                            adm_widen_lo(kd_sign_epi32))); \
         tmp_kd_lo_cond2_epi64 = _mm512_srav_epi64(_mm512_add_epi64(tmp_kd_lo_cond2_epi64, \
                                            adm_widen_lo(one_kd_shift_epi32)), \
                                            adm_widen_lo(fifteen_kd_epi32)); \
         __mmask16 mask_kd_lo = _mm512_cmpeq_epi64_mask( od_lo_epi64, const_0_epi64); \
         __m512i tmp_kd_lo_epi64 = _mm512_mask_blend_epi64(mask_kd_lo, tmp_kd_lo_cond2_epi64, const_32768_epi64); \
         __m512i tmp_kd_hi_cond2_epi64 = _mm512_mul_epi32(                  adm_widen_hi(div_lookup_kd_epi32), \
                                                           _mm512_mul_epi32(td_hi_epi64, \
                                                                            adm_widen_hi(kd_sign_epi32))); \
         tmp_kd_hi_cond2_epi64 = _mm512_srav_epi64(_mm512_add_epi64(tmp_kd_hi_cond2_epi64, \
                                            adm_widen_hi(one_kd_shift_epi32)), \
                                            adm_widen_hi(fifteen_kd_epi32)); \
         __mmask16 mask_kd_hi = _mm512_cmpeq_epi64_mask( od_hi_epi64, const_0_epi64); \
         __m512i tmp_kd_hi_epi64 = _mm512_mask_blend_epi64(mask_kd_hi, tmp_kd_hi_cond2_epi64, const_32768_epi64); \
\
         /* kh as int64 */ \
         __m512i kh_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask( tmp_kh_lo_epi64, const_32768_epi64), tmp_kh_lo_epi64, const_32768_epi64 ); \
         kh_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask( const_0_epi64, tmp_kh_lo_epi64), kh_lo_epi64, const_0_epi64); \
         __m512i kh_hi_epi64 = _mm512_mask_blend_epi64(_mm512_cmpgt_epi64_mask( tmp_kh_hi_epi64, const_32768_epi64), tmp_kh_hi_epi64, const_32768_epi64); \
         kh_hi_epi64 = _mm512_mask_blend_epi64(_mm512_cmpgt_epi64_mask( const_0_epi64, tmp_kh_hi_epi64), kh_hi_epi64, const_0_epi64); \
         /* kv as int64 */ \
         __m512i kv_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask( tmp_kv_lo_epi64, const_32768_epi64), tmp_kv_lo_epi64, const_32768_epi64); \
         kv_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask( const_0_epi64, tmp_kv_lo_epi64), kv_lo_epi64, const_0_epi64); \
         __m512i kv_hi_epi64 = _mm512_mask_blend_epi64(_mm512_cmpgt_epi64_mask( tmp_kv_hi_epi64, const_32768_epi64), tmp_kv_hi_epi64, const_32768_epi64); \
         kv_hi_epi64 = _mm512_mask_blend_epi64(_mm512_cmpgt_epi64_mask( const_0_epi64, tmp_kv_hi_epi64), kv_hi_epi64, const_0_epi64); \
         /* kd as int64 */ \
         __m512i kd_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask( tmp_kd_lo_epi64, const_32768_epi64), tmp_kd_lo_epi64, const_32768_epi64); \
         kd_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask( const_0_epi64, tmp_kd_lo_epi64), kd_lo_epi64, const_0_epi64); \
         __m512i kd_hi_epi64 = _mm512_mask_blend_epi64(_mm512_cmpgt_epi64_mask( tmp_kd_hi_epi64, const_32768_epi64), tmp_kd_hi_epi64, const_32768_epi64); \
         kd_hi_epi64 = _mm512_mask_blend_epi64(_mm512_cmpgt_epi64_mask( const_0_epi64, tmp_kd_hi_epi64), kd_hi_epi64, const_0_epi64); \
\
         /* rst_h (int32_t) */ \
         __m512i rst_h_lo_epi64 = _mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epi32(kh_lo_epi64, oh_lo_epi64), const_16384_epi64), 15); \
         __m512i rst_h_hi_epi64 = _mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epi32(kh_hi_epi64, oh_hi_epi64), const_16384_epi64), 15); \
         __m512i rst_h_epi32 = adm_narrow(rst_h_lo_epi64, rst_h_hi_epi64); \
         /* rst_v (int32_t) */ \
         __m512i rst_v_lo_epi64 = _mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epi32(kv_lo_epi64, ov_lo_epi64), const_16384_epi64), 15); \
         __m512i rst_v_hi_epi64 = _mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epi32(kv_hi_epi64, ov_hi_epi64), const_16384_epi64), 15); \
         __m512i rst_v_epi32 = adm_narrow(rst_v_lo_epi64, rst_v_hi_epi64); \
         /* rst_d (int32_t) */ \
         __m512i rst_d_lo_epi64 = _mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epi32(kd_lo_epi64, od_lo_epi64), const_16384_epi64), 15); \
         __m512i rst_d_hi_epi64 = _mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epi32(kd_hi_epi64, od_hi_epi64), const_16384_epi64), 15); \
         __m512i rst_d_epi32 = adm_narrow(rst_d_lo_epi64, rst_d_hi_epi64); \
\
\
\
	        __m512d adm_gain_d = _mm512_set1_pd(adm_enhn_gain_limit); \
\
        /* rst_h min/max as int64 */ \
        __m512i rst_h_lo_gain_epi64, rst_h_hi_gain_epi64; \
        if (gain_is_int) { \
            /* an integer gain makes the signed 32 x 32 -> 64 bit product exact */ \
            rst_h_lo_gain_epi64 = _mm512_mul_epi32(rst_h_lo_epi64, gain_epi64); \
            rst_h_hi_gain_epi64 = _mm512_mul_epi32(rst_h_hi_epi64, gain_epi64); \
        } else { \
            __m512d rst_h_lo_gain_pd = _mm512_mul_pd(_mm512_cvtepi64_pd(adm_widen_lo(rst_h_epi32)), adm_gain_d); \
            __m512d rst_h_hi_gain_pd = _mm512_mul_pd(_mm512_cvtepi64_pd(adm_widen_hi(rst_h_epi32)), adm_gain_d); \
            rst_h_lo_gain_epi64 = _mm512_cvttpd_epi64(rst_h_lo_gain_pd); \
            rst_h_hi_gain_epi64 = _mm512_cvttpd_epi64(rst_h_hi_gain_pd); \
        } \
        __m512i rst_h_min_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(th_lo_epi64, rst_h_lo_gain_epi64), th_lo_epi64, rst_h_lo_gain_epi64); \
        __m512i rst_h_min_hi_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(th_hi_epi64, rst_h_hi_gain_epi64), th_hi_epi64, rst_h_hi_gain_epi64); \
        __m512i rst_h_max_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(rst_h_lo_gain_epi64, th_lo_epi64), th_lo_epi64, rst_h_lo_gain_epi64); \
        __m512i rst_h_max_hi_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(rst_h_hi_gain_epi64, th_hi_epi64), th_hi_epi64, rst_h_hi_gain_epi64); \
\
        /* rst_h as int64 to int32 after conditionals */ \
        /* the sign of rst_h_f = (k / 32768) * (o / 64), with k clamped to [0, 32768]: positive where k > 0 and o > 0, \
         * negative where k > 0 and o < 0, zero where k == 0 */ \
        const __mmask8 oh_pos_lo = _mm512_cmpgt_epi64_mask(oh_lo_epi64, const_0_epi64); \
        const __mmask8 oh_pos_hi = _mm512_cmpgt_epi64_mask(oh_hi_epi64, const_0_epi64); \
        const __mmask8 oh_neg_lo = _mm512_cmplt_epi64_mask(oh_lo_epi64, const_0_epi64); \
        const __mmask8 oh_neg_hi = _mm512_cmplt_epi64_mask(oh_hi_epi64, const_0_epi64); \
        const __mmask8 pos_kh_lo = _mm512_cmpgt_epi64_mask(kh_lo_epi64, const_0_epi64); \
        const __mmask8 pos_kh_hi = _mm512_cmpgt_epi64_mask(kh_hi_epi64, const_0_epi64); \
        __mmask8 mask_gt_h_lo = angle_lo_m & pos_kh_lo & oh_pos_lo; \
        __mmask8 mask_gt_h_hi = angle_hi_m & pos_kh_hi & oh_pos_hi; \
        __mmask8 mask_lt_h_lo = angle_lo_m & pos_kh_lo & oh_neg_lo; \
        __mmask8 mask_lt_h_hi = angle_hi_m & pos_kh_hi & oh_neg_hi; \
\
        rst_h_lo_epi64 = _mm512_mask_blend_epi64(mask_gt_h_lo, rst_h_lo_epi64, rst_h_min_lo_epi64); \
        rst_h_hi_epi64 = _mm512_mask_blend_epi64(mask_gt_h_hi, rst_h_hi_epi64, rst_h_min_hi_epi64); \
        rst_h_lo_epi64 = _mm512_mask_blend_epi64(mask_lt_h_lo, rst_h_lo_epi64, rst_h_max_lo_epi64); \
        rst_h_hi_epi64 = _mm512_mask_blend_epi64(mask_lt_h_hi, rst_h_hi_epi64, rst_h_max_hi_epi64); \
\
        rst_h_epi32 = adm_narrow(rst_h_lo_epi64, rst_h_hi_epi64); \
\
        /* rst_v min/max as int64 */ \
        __m512i rst_v_lo_gain_epi64, rst_v_hi_gain_epi64; \
        if (gain_is_int) { \
            /* an integer gain makes the signed 32 x 32 -> 64 bit product exact */ \
            rst_v_lo_gain_epi64 = _mm512_mul_epi32(rst_v_lo_epi64, gain_epi64); \
            rst_v_hi_gain_epi64 = _mm512_mul_epi32(rst_v_hi_epi64, gain_epi64); \
        } else { \
            __m512d rst_v_lo_gain_pd = _mm512_mul_pd(_mm512_cvtepi64_pd(adm_widen_lo(rst_v_epi32)), adm_gain_d); \
            __m512d rst_v_hi_gain_pd = _mm512_mul_pd(_mm512_cvtepi64_pd(adm_widen_hi(rst_v_epi32)), adm_gain_d); \
            rst_v_lo_gain_epi64 = _mm512_cvttpd_epi64(rst_v_lo_gain_pd); \
            rst_v_hi_gain_epi64 = _mm512_cvttpd_epi64(rst_v_hi_gain_pd); \
        } \
        __m512i rst_v_min_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(tv_lo_epi64, rst_v_lo_gain_epi64), tv_lo_epi64, rst_v_lo_gain_epi64); \
        __m512i rst_v_min_hi_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(tv_hi_epi64, rst_v_hi_gain_epi64), tv_hi_epi64, rst_v_hi_gain_epi64); \
        __m512i rst_v_max_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(rst_v_lo_gain_epi64, tv_lo_epi64), tv_lo_epi64, rst_v_lo_gain_epi64); \
        __m512i rst_v_max_hi_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(rst_v_hi_gain_epi64, tv_hi_epi64), tv_hi_epi64, rst_v_hi_gain_epi64); \
\
        /* rst_v as int64 to int32 after conditionals */ \
        /* the sign of rst_v_f = (k / 32768) * (o / 64), with k clamped to [0, 32768]: positive where k > 0 and o > 0, \
         * negative where k > 0 and o < 0, zero where k == 0 */ \
        const __mmask8 ov_pos_lo = _mm512_cmpgt_epi64_mask(ov_lo_epi64, const_0_epi64); \
        const __mmask8 ov_pos_hi = _mm512_cmpgt_epi64_mask(ov_hi_epi64, const_0_epi64); \
        const __mmask8 ov_neg_lo = _mm512_cmplt_epi64_mask(ov_lo_epi64, const_0_epi64); \
        const __mmask8 ov_neg_hi = _mm512_cmplt_epi64_mask(ov_hi_epi64, const_0_epi64); \
        const __mmask8 pos_kv_lo = _mm512_cmpgt_epi64_mask(kv_lo_epi64, const_0_epi64); \
        const __mmask8 pos_kv_hi = _mm512_cmpgt_epi64_mask(kv_hi_epi64, const_0_epi64); \
        __mmask8 mask_gt_v_lo = angle_lo_m & pos_kv_lo & ov_pos_lo; \
        __mmask8 mask_gt_v_hi = angle_hi_m & pos_kv_hi & ov_pos_hi; \
        __mmask8 mask_lt_v_lo = angle_lo_m & pos_kv_lo & ov_neg_lo; \
        __mmask8 mask_lt_v_hi = angle_hi_m & pos_kv_hi & ov_neg_hi; \
\
        rst_v_lo_epi64 = _mm512_mask_blend_epi64(mask_gt_v_lo, rst_v_lo_epi64, rst_v_min_lo_epi64); \
        rst_v_hi_epi64 = _mm512_mask_blend_epi64(mask_gt_v_hi, rst_v_hi_epi64, rst_v_min_hi_epi64); \
        rst_v_lo_epi64 = _mm512_mask_blend_epi64(mask_lt_v_lo, rst_v_lo_epi64, rst_v_max_lo_epi64); \
        rst_v_hi_epi64 = _mm512_mask_blend_epi64(mask_lt_v_hi, rst_v_hi_epi64, rst_v_max_hi_epi64); \
\
        rst_v_epi32 = adm_narrow(rst_v_lo_epi64, rst_v_hi_epi64); \
\
        /* rst_d min/max as int64 */ \
        __m512i rst_d_lo_gain_epi64, rst_d_hi_gain_epi64; \
        if (gain_is_int) { \
            /* an integer gain makes the signed 32 x 32 -> 64 bit product exact */ \
            rst_d_lo_gain_epi64 = _mm512_mul_epi32(rst_d_lo_epi64, gain_epi64); \
            rst_d_hi_gain_epi64 = _mm512_mul_epi32(rst_d_hi_epi64, gain_epi64); \
        } else { \
            __m512d rst_d_lo_gain_pd = _mm512_mul_pd(_mm512_cvtepi64_pd(adm_widen_lo(rst_d_epi32)), adm_gain_d); \
            __m512d rst_d_hi_gain_pd = _mm512_mul_pd(_mm512_cvtepi64_pd(adm_widen_hi(rst_d_epi32)), adm_gain_d); \
            rst_d_lo_gain_epi64 = _mm512_cvttpd_epi64(rst_d_lo_gain_pd); \
            rst_d_hi_gain_epi64 = _mm512_cvttpd_epi64(rst_d_hi_gain_pd); \
        } \
        __m512i rst_d_min_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(td_lo_epi64, rst_d_lo_gain_epi64), td_lo_epi64, rst_d_lo_gain_epi64); \
        __m512i rst_d_min_hi_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(td_hi_epi64, rst_d_hi_gain_epi64), td_hi_epi64, rst_d_hi_gain_epi64); \
        __m512i rst_d_max_lo_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(rst_d_lo_gain_epi64, td_lo_epi64), td_lo_epi64, rst_d_lo_gain_epi64); \
        __m512i rst_d_max_hi_epi64 = _mm512_mask_blend_epi64( _mm512_cmpgt_epi64_mask(rst_d_hi_gain_epi64, td_hi_epi64), td_hi_epi64, rst_d_hi_gain_epi64); \
\
        /* rst_d as int64 to int32 after conditionals */ \
        /* the sign of rst_d_f = (k / 32768) * (o / 64), with k clamped to [0, 32768]: positive where k > 0 and o > 0, \
         * negative where k > 0 and o < 0, zero where k == 0 */ \
        const __mmask8 od_pos_lo = _mm512_cmpgt_epi64_mask(od_lo_epi64, const_0_epi64); \
        const __mmask8 od_pos_hi = _mm512_cmpgt_epi64_mask(od_hi_epi64, const_0_epi64); \
        const __mmask8 od_neg_lo = _mm512_cmplt_epi64_mask(od_lo_epi64, const_0_epi64); \
        const __mmask8 od_neg_hi = _mm512_cmplt_epi64_mask(od_hi_epi64, const_0_epi64); \
        const __mmask8 pos_kd_lo = _mm512_cmpgt_epi64_mask(kd_lo_epi64, const_0_epi64); \
        const __mmask8 pos_kd_hi = _mm512_cmpgt_epi64_mask(kd_hi_epi64, const_0_epi64); \
        __mmask8 mask_gt_d_lo = angle_lo_m & pos_kd_lo & od_pos_lo; \
        __mmask8 mask_gt_d_hi = angle_hi_m & pos_kd_hi & od_pos_hi; \
        __mmask8 mask_lt_d_lo = angle_lo_m & pos_kd_lo & od_neg_lo; \
        __mmask8 mask_lt_d_hi = angle_hi_m & pos_kd_hi & od_neg_hi; \
\
        rst_d_lo_epi64 = _mm512_mask_blend_epi64(mask_gt_d_lo, rst_d_lo_epi64, rst_d_min_lo_epi64); \
        rst_d_hi_epi64 = _mm512_mask_blend_epi64(mask_gt_d_hi, rst_d_hi_epi64, rst_d_min_hi_epi64); \
        rst_d_lo_epi64 = _mm512_mask_blend_epi64(mask_lt_d_lo, rst_d_lo_epi64, rst_d_max_lo_epi64); \
        rst_d_hi_epi64 = _mm512_mask_blend_epi64(mask_lt_d_hi, rst_d_hi_epi64, rst_d_max_hi_epi64); \
\
        rst_d_epi32 = adm_narrow(rst_d_lo_epi64, rst_d_hi_epi64); \
\
        __m512i th_sub_rst_h_epi32 = _mm512_sub_epi32(th_epi32, rst_h_epi32); \
        __m512i tv_sub_rst_v_epi32 = _mm512_sub_epi32(tv_epi32, rst_v_epi32); \
        __m512i td_sub_rst_d_epi32 = _mm512_sub_epi32(td_epi32, rst_d_epi32); \
\
        /* store */ \
        _mm512_mask_storeu_epi32(r_h + j, M, rst_h_epi32); \
        _mm512_mask_storeu_epi32(r_v + j, M, rst_v_epi32); \
        _mm512_mask_storeu_epi32(r_d + j, M, rst_d_epi32); \
        _mm512_mask_storeu_epi32(a_h + j, M, th_sub_rst_h_epi32); \
        _mm512_mask_storeu_epi32(a_v + j, M, tv_sub_rst_v_epi32); \
        _mm512_mask_storeu_epi32(a_d + j, M, td_sub_rst_d_epi32); \
\
}
    const __m512i const_0_epi64 = _mm512_set1_epi64(0);
    const __m512i const_1_epi32 = _mm512_set1_epi32(1);
    const __m512i const_n1_epi32 = _mm512_set1_epi32(-1);
    const __m512i const_14_epi32 = _mm512_set1_epi32(14);
    const __m512i const_15_epi32 = _mm512_set1_epi32(15);
    const __m512i const_16384_epi64 = _mm512_set1_epi64(16384);
    const __m512i const_32768_epi32 = _mm512_set1_epi32(32768);
    const __m512i const_32768_epi64 = _mm512_set1_epi64(32768);
    const bool gain_is_int = adm_enhn_gain_limit == floor(adm_enhn_gain_limit) && fabs(adm_enhn_gain_limit) <= 2147483647.0;
    const __m512i gain_epi64 = _mm512_set1_epi64(gain_is_int ? (int64_t) adm_enhn_gain_limit : 0);

    {
        const __mmask16 full = (__mmask16)0xFFFF;
        int j = left;
        for (; j + 16 <= right; j += 16)
            DEC_BLOCK(full)
        if (j < right) {
            const __mmask16 m = (__mmask16)((1u << (right - j)) - 1);
            DEC_BLOCK(m)
        }
    }
#undef DEC_BLOCK

}

/*
 * lambda = 0 (finest scale), 1, 2, 3 (coarsest scale);
 * theta = 0 (ll), 1 (lh - vertical), 2 (hh - diagonal), 3(hl - horizontal).
 */
static inline __mmask16 adm_cm_tail_mask(int rem)
{
    return rem >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << rem) - 1);
}

static inline __m512i adm_cm_load_i16(const int16_t *ptr, __mmask16 m)
{
    return _mm512_cvtepi16_epi32(_mm256_maskz_loadu_epi16(m, ptr));
}

static inline void adm_cm_row_sum(int32_t *dst, int16_t *const flt[3], int row, int stride, int col0, int n)
{
    for (int p = 0; p < n; p += 16) {
        const __mmask16 m = adm_cm_tail_mask(n - p);
        const size_t off = (size_t)row * stride + col0 + p;
        __m512i sum = _mm512_add_epi32(adm_cm_load_i16(flt[0] + off, m), adm_cm_load_i16(flt[1] + off, m));
        sum = _mm512_add_epi32(sum, adm_cm_load_i16(flt[2] + off, m));
        _mm512_storeu_si512((__m512i *)(dst + p), sum);
    }
}

static inline void adm_cm_centre(int32_t *dst, int16_t *const ang[3], int16_t *const flt[3], int row, int stride,
                                 int col0, int n)
{
    const __m512i one_by_15 = _mm512_set1_epi32(ONE_BY_15);
    const __m512i round = _mm512_set1_epi32(2048);
    for (int p = 0; p < n; p += 16) {
        const __mmask16 m = adm_cm_tail_mask(n - p);
        const size_t off = (size_t)row * stride + col0 + p;
        __m512i acc = _mm512_setzero_si512();
        for (int b = 0; b < 3; b++) {
            __m512i a = adm_cm_load_i16(ang[b] + off, m);
            __m512i f = adm_cm_load_i16(flt[b] + off, m);
            a = _mm512_srai_epi32(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_abs_epi32(a), one_by_15), round), 12);
            acc = _mm512_add_epi32(acc, _mm512_sub_epi32(a, f));
        }
        _mm512_storeu_si512((__m512i *)(dst + p), acc);
    }
}

static inline __m512i adm_cm_csf_val(const int16_t *ptr, __mmask16 m, __m512i rfactor, __m512i add, __m128i shift)
{
    __m512i v = _mm512_mullo_epi32(adm_cm_load_i16(ptr, m), rfactor);
    v = _mm512_sra_epi32(_mm512_add_epi32(v, add), shift);
    return _mm512_srai_epi32(_mm512_slli_epi32(v, 16), 16);
}

static inline __m512i adm_cm_csf_flt(__m512i csf)
{
    __m512i v = _mm512_mullo_epi32(_mm512_abs_epi32(csf), _mm512_set1_epi32(ONE_BY_30));
    v = _mm512_srai_epi32(_mm512_add_epi32(v, _mm512_set1_epi32(2048)), 12);
    return _mm512_srai_epi32(_mm512_slli_epi32(v, 16), 16);
}

static inline void adm_cm_row_sum_csf(int32_t *dst, int16_t *const dec[3], const uint16_t rfactor[3], int row,
                                      int stride, int col0, int n)
{
    static const int32_t add_k[3] = { 16384, 16384, 65535 };
    static const int shift_k[3] = { 15, 15, 17 };
    for (int p = 0; p < n; p += 16) {
        const __mmask16 m = adm_cm_tail_mask(n - p);
        const size_t off = (size_t)row * stride + col0 + p;
        __m512i sum = _mm512_setzero_si512();
        for (int b = 0; b < 3; b++) {
            const __m512i c = adm_cm_csf_val(dec[b] + off, m, _mm512_set1_epi32(rfactor[b]),
                                             _mm512_set1_epi32(add_k[b]), _mm_cvtsi32_si128(shift_k[b]));
            sum = _mm512_add_epi32(sum, adm_cm_csf_flt(c));
        }
        _mm512_storeu_si512((__m512i *)(dst + p), sum);
    }
}

static inline void adm_cm_centre_csf(int32_t *dst, int16_t *const dec[3], const uint16_t rfactor[3], int row,
                                     int stride, int col0, int n)
{
    static const int32_t add_k[3] = { 16384, 16384, 65535 };
    static const int shift_k[3] = { 15, 15, 17 };
    const __m512i one_by_15 = _mm512_set1_epi32(ONE_BY_15);
    const __m512i round = _mm512_set1_epi32(2048);
    for (int p = 0; p < n; p += 16) {
        const __mmask16 m = adm_cm_tail_mask(n - p);
        const size_t off = (size_t)row * stride + col0 + p;
        __m512i acc = _mm512_setzero_si512();
        for (int b = 0; b < 3; b++) {
            const __m512i c = adm_cm_csf_val(dec[b] + off, m, _mm512_set1_epi32(rfactor[b]),
                                             _mm512_set1_epi32(add_k[b]), _mm_cvtsi32_si128(shift_k[b]));
            const __m512i a = _mm512_srai_epi32(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_abs_epi32(c), one_by_15), round), 12);
            acc = _mm512_add_epi32(acc, _mm512_sub_epi32(a, adm_cm_csf_flt(c)));
        }
        _mm512_storeu_si512((__m512i *)(dst + p), acc);
    }
}

static inline void adm_cm_csf_chunk16(__m512i *sum_out, __m512i *cen_out, int16_t *const dec[3],
                                      const uint16_t rfactor[3], size_t off, __mmask16 m)
{
    static const int32_t add_k[3] = { 16384, 16384, 65535 };
    static const int shift_k[3] = { 15, 15, 17 };
    const __m512i kone_by_30 = _mm512_set1_epi32(ONE_BY_30);
    const __m512i round = _mm512_set1_epi32(2048);
    __m512i sum = _mm512_setzero_si512();
    __m512i cen = _mm512_setzero_si512();
    for (int b = 0; b < 3; b++) {
        const __m512i c = adm_cm_csf_val(dec[b] + off, m, _mm512_set1_epi32(rfactor[b]),
                                         _mm512_set1_epi32(add_k[b]), _mm_cvtsi32_si128(shift_k[b]));
        const __m512i m1 = _mm512_abs_epi32(_mm512_madd_epi16(c, kone_by_30));
        const __m512i flt = _mm512_srai_epi32(_mm512_slli_epi32(_mm512_srai_epi32(_mm512_add_epi32(m1, round), 12), 16), 16);
        const __m512i rnd = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(m1, m1), round), 12);
        sum = _mm512_add_epi32(sum, flt);
        cen = _mm512_add_epi32(cen, _mm512_sub_epi32(rnd, flt));
    }
    *sum_out = sum;
    *cen_out = cen;
}

#define ADM_CM_CSF16_MAX 10000
static inline bool adm_cm_csf_chunk32(__m512i sum_out[2], __m512i cen_out[2], int16_t *const dec[3],
                                      const uint16_t rfactor[3], size_t off, __mmask32 m)
{
    __m512i sum = _mm512_setzero_si512();
    __m512i cen = _mm512_setzero_si512();
    __m512i umax = _mm512_setzero_si512();
    for (int b = 0; b < 3; b++) {
        const __m512i x = _mm512_maskz_loadu_epi16(m, dec[b] + off);
        const __m512i r = _mm512_set1_epi16((int16_t) rfactor[b]);
        const int wide = rfactor[b] >= 32768;
        __m512i c;
        if (b < 2) {
            c = _mm512_mulhrs_epi16(x, r);
            if (wide) c = _mm512_add_epi16(c, _mm512_add_epi16(x, x));
        } else {
            __m512i t = _mm512_mulhi_epi16(x, r);
            const __m512i lo = _mm512_mullo_epi16(x, r);
            t = _mm512_mask_sub_epi16(t, _mm512_test_epi16_mask(lo, lo), t, _mm512_set1_epi16(-1));
            if (wide) t = _mm512_add_epi16(t, x);
            c = _mm512_srai_epi16(t, 1);
        }
        const __m512i u = _mm512_abs_epi16(c);
        umax = _mm512_max_epu16(umax, u);
        const __m512i q1 = _mm512_mulhrs_epi16(u, _mm512_set1_epi16(ADM_CSF16_FLT_FRAC));
        const __m512i q2 = _mm512_mulhrs_epi16(u, _mm512_set1_epi16(ADM_CSF16_RND_FRAC));
        sum = _mm512_add_epi16(sum, _mm512_add_epi16(u, q1));
        cen = _mm512_add_epi16(cen, _mm512_sub_epi16(_mm512_add_epi16(u, q2), q1));
    }
    if (_mm512_cmpgt_epu16_mask(umax, _mm512_set1_epi16(ADM_CM_CSF16_MAX)))
        return false;
    sum_out[0] = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(sum));
    sum_out[1] = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(sum, 1));
    cen_out[0] = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(cen));
    cen_out[1] = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(cen, 1));
    return true;
}

static FORCE_INLINE void
adm_cm_row_csf_block(int32_t *sum_dst, int32_t *cen_dst, int16_t *const dec[3], const uint16_t rfactor[3], int row,
                     int stride, int col0, int p, int rem, const int32_t *t_a, const int32_t *t_b, int32_t *t_dst)
{
    const size_t off = (size_t)row * stride + col0 + p;
    const int nv = rem > 16 ? 2 : 1;
    __m512i sum[2], cen[2];
    if (!adm_cm_csf_chunk32(sum, cen, dec, rfactor, off,
                            rem >= 32 ? (__mmask32)0xFFFFFFFFu : (__mmask32)((1u << rem) - 1))) {
        for (int v = 0; v < nv; v++)
            adm_cm_csf_chunk16(&sum[v], &cen[v], dec, rfactor, off + 16 * v, adm_cm_tail_mask(rem - 16 * v));
    }
    for (int v = 0; v < nv; v++) {
        const int q = p + 16 * v;
        _mm512_storeu_si512((__m512i *)(sum_dst + q), sum[v]);
        if (cen_dst)
            _mm512_storeu_si512((__m512i *)(cen_dst + q), cen[v]);
        if (t_dst) {
            const __m512i t = _mm512_add_epi32(_mm512_add_epi32(_mm512_loadu_si512((const __m512i *)(t_a + q)),
                                                                _mm512_loadu_si512((const __m512i *)(t_b + q))), sum[v]);
            _mm512_storeu_si512((__m512i *)(t_dst + q), t);
        }
    }
}

static inline void adm_cm_row_csf(int32_t *sum_dst, int32_t *cen_dst, int16_t *const dec[3],
                                  const uint16_t rfactor[3], int row, int stride, int col0, int n,
                                  const int32_t *t_a, const int32_t *t_b, int32_t *t_dst)
{
    int p = 0;
    for (; p + 32 <= n; p += 32)
        adm_cm_row_csf_block(sum_dst, cen_dst, dec, rfactor, row, stride, col0, p, 32, t_a, t_b, t_dst);
    if (p < n)
        adm_cm_row_csf_block(sum_dst, cen_dst, dec, rfactor, row, stride, col0, p, n - p, t_a, t_b, t_dst);
}

static inline int64_t adm_cm_hsum_ps(__m512 v)
{
    const __m512d d = _mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(v)),
                                    _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)));
    return (int64_t) llround(_mm512_reduce_add_pd(d));
}

static inline int64_t adm_cm_hsum_epi64(__m512i lo, __m512i hi)
{
    lo = _mm512_add_epi64(lo, hi);
    const __m256i r4 = _mm256_add_epi64(_mm512_castsi512_si256(lo), _mm512_extracti64x4_epi64(lo, 1));
    const __m128i r2 = _mm_add_epi64(_mm256_castsi256_si128(r4), _mm256_extracti128_si256(r4, 1));
    return mm_hadd_epi64(r2);
}

static inline void adm_cm_row_csf_edge(int32_t *sum_dst, int32_t *cen_dst, int16_t *const dec[3],
                                       const uint16_t rfactor[3], int row, int stride, int col0, int n,
                                       const int32_t *t_a, const int32_t *t_b, int32_t *t_dst, bool pad)
{
    const int l = pad;
    adm_cm_row_csf(sum_dst + l, cen_dst ? cen_dst + l : NULL, dec, rfactor, row, stride, col0 + l, n - 2 * l,
                   t_a ? t_a + l : NULL, t_b ? t_b + l : NULL, t_dst ? t_dst + l : NULL);
    if (pad) {
        sum_dst[0] = sum_dst[2];
        sum_dst[n - 1] = sum_dst[n - 2];
        if (cen_dst) { cen_dst[0] = cen_dst[2]; cen_dst[n - 1] = cen_dst[n - 2]; }
        if (t_dst) { t_dst[0] = t_dst[2]; t_dst[n - 1] = t_dst[n - 2]; }
    }
}

static FORCE_INLINE void
adm_dwt_decouple_cm_avx512_impl(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2],
        const int n_vd, float num[2], float aim[2], const bool approx)
{
    const int np = 2 * n_vd;
#define CM_BLOCK16(M) { \
                const int col = start_col + q; \
                for (int p = 0; p < np; p++) { \
                    __m512i xh_512 = _mm512_mullo_epi32(adm_cm_load_i16(x_src[p & 1]->band_h + ADM_RING_ROW(i) * src_stride + col, M), _mm512_set1_epi32(i_rfactor[p >> 1][0])); \
                    __m512i xv_512 = _mm512_mullo_epi32(adm_cm_load_i16(x_src[p & 1]->band_v + ADM_RING_ROW(i) * src_stride + col, M), _mm512_set1_epi32(i_rfactor[p >> 1][1])); \
                    __m512i xd_512 = _mm512_mullo_epi32(adm_cm_load_i16(x_src[p & 1]->band_d + ADM_RING_ROW(i) * src_stride + col, M), _mm512_set1_epi32(i_rfactor[p >> 1][2])); \
\
                    __m512i thr_512 = _mm512_add_epi32(_mm512_loadu_si512((const __m512i *)(t_row[p] + q)), \
                                                       _mm512_loadu_si512((const __m512i *)(t_row[p] + q + 1))); \
                    thr_512 = _mm512_add_epi32(thr_512, _mm512_loadu_si512((const __m512i *)(t_row[p] + q + 2))); \
                    thr_512 = _mm512_add_epi32(thr_512, _mm512_loadu_si512((const __m512i *)(cen_cur[p] + q + 1))); \
                    thr_512 = _mm512_maskz_mov_epi32(M, thr_512); \
\
                    int32_t xh_sq, xv_sq, xd_sq; \
                    int64_t val; \
                    if (approx) { \
                        ADM_CM_ACCUM_APPROX_avx512(xh_512, thr_512, shift_xhsub, sc_h, facc[p][0]); \
                        ADM_CM_ACCUM_APPROX_avx512(xv_512, thr_512, shift_xvsub, sc_v, facc[p][1]); \
                        ADM_CM_ACCUM_APPROX_avx512(xd_512, thr_512, shift_xdsub, sc_d, facc[p][2]); \
                    } else { \
                        ADM_CM_ACCUM_ROUND_avx512(xh_512, thr_512, shift_xhsub, xh_sq, add_shift_xhsq, shift_xhsq, val, \
                                        add_shift_xhcub, shift_xhcub, acc_lo[p][0], acc_hi[p][0]); \
                        ADM_CM_ACCUM_ROUND_avx512(xv_512, thr_512, shift_xvsub, xv_sq, add_shift_xvsq, shift_xvsq, val, \
                                        add_shift_xvcub, shift_xvcub, acc_lo[p][1], acc_hi[p][1]); \
                        ADM_CM_ACCUM_ROUND_avx512(xd_512, thr_512, shift_xdsub, xd_sq, add_shift_xdsq, shift_xdsq, val, \
                                        add_shift_xdcub, shift_xdcub, acc_lo[p][2], acc_hi[p][2]); \
                    } \
                    (void) xh_sq; (void) xv_sq; (void) xd_sq; (void) val; \
                } \
\
}
    const uint16_t *const i_rfactor[2] = { csf[0]->i_rfactor, csf[n_vd - 1]->i_rfactor };

    const int32_t shift_xhsq = 29;
    const int32_t shift_xvsq = 29;
    const int32_t shift_xdsq = 30;
    const int32_t add_shift_xhsq = 268435456;
    const int32_t add_shift_xvsq = 268435456;
    const int32_t add_shift_xdsq = 536870912;

    const uint32_t shift_xhcub = (uint32_t)ceil(log2(w) - 4);
    const uint32_t add_shift_xhcub = (uint32_t)pow(2, (shift_xhcub - 1));
    const uint32_t shift_xvcub = (uint32_t)ceil(log2(w) - 4);
    const uint32_t add_shift_xvcub = (uint32_t)pow(2, (shift_xvcub - 1));
    const uint32_t shift_xdcub = (uint32_t)ceil(log2(w) - 3);
    const uint32_t add_shift_xdcub = (uint32_t)pow(2, (shift_xdcub - 1));

    const uint32_t shift_inner_accum = (uint32_t)ceil(log2(h));
    const uint32_t add_shift_inner_accum = (uint32_t)pow(2, (shift_inner_accum - 1));

    const int32_t shift_xhsub = 10;
    const int32_t shift_xvsub = 10;
    const int32_t shift_xdsub = 12;

    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left;
    const int bottom = h - top;

    const bool edge_c = left <= 0, edge_r = top <= 0;
    const int start_col = edge_c ? 0 : left;
    const int end_col = edge_c ? w : right;
    const int start_row = edge_r ? 0 : top;
    const int end_row = edge_r ? h : bottom;

    const adm_dwt_band_t *const x_src[2] = { &buf->decouple_r, &buf->decouple_a };
    const adm_dwt_band_t *const csf_src[2] = { &buf->decouple_a, &buf->decouple_r };
    int16_t *const csf_dec[2][3] = {
        { csf_src[0]->band_h, csf_src[0]->band_v, csf_src[0]->band_d },
        { csf_src[1]->band_h, csf_src[1]->band_v, csf_src[1]->band_d },
    };

    int64_t accum[4][3] = { { 0 } };

    const int n_out = end_col - start_col;
    const int n_t = n_out + 2;
    const int n_tp = (n_t + 32) & ~15;
    int dec_left, dec_right;
    adm_decouple_cols(w, &dec_left, &dec_right);
    const int pipe_c0 = buf->dwt_col0 > 0 ? buf->dwt_col0 : 0;
    const int pipe_c1 = buf->dwt_col1 < w ? buf->dwt_col1 : w;
    int pipe_in0 = 0, pipe_in1 = 0;
        dwt2_tap_range(buf->pipe_w, pipe_c0, pipe_c1, &pipe_in0, &pipe_in1);
#define DEC_ROW(r) do { \
            adm_pipe_dwt_row(buf, (r), src_stride, pipe_in0, pipe_in1); \
        adm_decouple_avx512_row(buf, ADM_RING_ROW(r), ADM_RING_ROW(r), dec_left, dec_right, src_stride, buf->enhn_gain_limit, buf->div_lookup); \
        if ((r) >= top && (r) < bottom) { \
            uint64_t ds[3]; \
            adm_csf_den_scale_avx512_row(&buf->ref_dwt2, ADM_RING_ROW(r), left, right, src_stride, ds); \
            const uint64_t den_add = buf->den_shift_accum ? (uint64_t)1 << (buf->den_shift_accum - 1) : 0; \
            for (int dk = 0; dk < 3; dk++) \
                buf->den_accum[dk] += (ds[dk] + den_add) >> buf->den_shift_accum; \
        } \
    } while (0)
    const int pipe_r0 = buf->dwt_row0 > 0 ? buf->dwt_row0 : 0;
    const int pipe_r1 = buf->dwt_row1 < h ? buf->dwt_row1 : h;
        for (int r = pipe_r0; r < start_row - 1; r++)
            adm_pipe_dwt_row(buf, r, src_stride, pipe_in0, pipe_in1);
    if (n_out > 0 && end_row > start_row) {
            if (!edge_r)
                DEC_ROW(start_row - 1);
            DEC_ROW(start_row);
        int32_t *row_sum[4][3], *t_row[4], *cen_cur[4], *cen_next[4];
        for (int p = 0; p < np; p++) {
            int32_t *base = buf->cm_scratch + (size_t)p * 6 * n_tp;
            row_sum[p][0] = base; row_sum[p][1] = base + n_tp; row_sum[p][2] = base + 2 * n_tp;
            t_row[p] = base + 3 * n_tp; cen_cur[p] = base + 4 * n_tp; cen_next[p] = base + 5 * n_tp;
            if (!edge_r)
                adm_cm_row_csf_edge(row_sum[p][0], NULL, csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(start_row - 1), src_stride, start_col - 1, n_t,
                           NULL, NULL, NULL, edge_c);
            adm_cm_row_csf_edge(row_sum[p][1], cen_cur[p], csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(start_row), src_stride, start_col - 1, n_t,
                           NULL, NULL, NULL, edge_c);
        }

        for (int i = start_row; i < end_row; ++i) {
            const bool last = edge_r && i == h - 1;
            if (!last)
                DEC_ROW(i + 1);
            __m512i acc_lo[4][3], acc_hi[4][3];
            __m512 facc[4][3];
            const __m512 sc_h = _mm512_set1_ps(ldexpf(1.0f, -(int)(29 + shift_xhcub)));
            const __m512 sc_v = _mm512_set1_ps(ldexpf(1.0f, -(int)(29 + shift_xvcub)));
            const __m512 sc_d = _mm512_set1_ps(ldexpf(1.0f, -(int)(30 + shift_xdcub)));
            for (int p = 0; p < np; p++) {
                for (int k = 0; k < 3; k++)
                    { acc_lo[p][k] = acc_hi[p][k] = _mm512_setzero_si512(); facc[p][k] = _mm512_setzero_ps(); }
                if (last || (edge_r && i == 0)) {
                    if (last) {
                        memcpy(row_sum[p][2], row_sum[p][1], n_t * sizeof(int32_t));
                    } else {
                        adm_cm_row_csf_edge(row_sum[p][2], cen_next[p], csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(i + 1), src_stride, start_col - 1, n_t, NULL, NULL, NULL, edge_c);
                        memcpy(row_sum[p][0], row_sum[p][2], n_t * sizeof(int32_t));
                    }
                    for (int q = 0; q < n_t; q++)
                        t_row[p][q] = row_sum[p][0][q] + row_sum[p][1][q] + row_sum[p][2][q];
                } else {
                    adm_cm_row_csf_edge(row_sum[p][2], cen_next[p], csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(i + 1), src_stride, start_col - 1, n_t,
                               row_sum[p][0], row_sum[p][1], t_row[p], edge_c);
                }
            }

            {
                const __mmask16 full = (__mmask16)0xFFFF;
                int q = 0;
                for (; q + 16 <= n_out; q += 16)
                    CM_BLOCK16(full)
                if (q < n_out) {
                    const __mmask16 m = adm_cm_tail_mask(n_out - q);
                    CM_BLOCK16(m)
                }
            }
#undef CM_BLOCK16

            for (int p = 0; p < np; p++) {
                for (int k = 0; k < 3; k++)
                    accum[p][k] += ((approx ? adm_cm_hsum_ps(facc[p][k]) : adm_cm_hsum_epi64(acc_lo[p][k], acc_hi[p][k])) +
                                    add_shift_inner_accum) >> shift_inner_accum;

                int32_t *oldest = row_sum[p][0];
                row_sum[p][0] = row_sum[p][1];
                row_sum[p][1] = row_sum[p][2];
                row_sum[p][2] = oldest;
                int32_t *done = cen_cur[p];
                cen_cur[p] = cen_next[p];
                cen_next[p] = done;
            }
        }
    }

        for (int r = end_row + 1; r < pipe_r1; r++)
            adm_pipe_dwt_row(buf, r, src_stride, pipe_in0, pipe_in1);
#undef DEC_ROW

    float score[4];
    for (int p = 0; p < np; p++) {
        const double noise_weight = (p & 1) ? 0.0 : csf[p >> 1]->noise_weight;
        float f_accum_h = (float)((float)accum[p][0] / pow(2, (52 - shift_xhcub - shift_inner_accum)));
        float f_accum_v = (float)(accum[p][1] / pow(2, (52 - shift_xvcub - shift_inner_accum)));
        float f_accum_d = (float)(accum[p][2] / pow(2, (57 - shift_xdcub - shift_inner_accum)));

        float num_scale_h = powf(f_accum_h, 1.0f / 3.0f) + powf((bottom - top) *
                            (right - left) * noise_weight, 1.0f / 3.0f);
        float num_scale_v = powf(f_accum_v, 1.0f / 3.0f) + powf((bottom - top) *
                            (right - left) * noise_weight, 1.0f / 3.0f);
        float num_scale_d = powf(f_accum_d, 1.0f / 3.0f) + powf((bottom - top) *
                            (right - left) * noise_weight, 1.0f / 3.0f);
        score[p] = num_scale_h + num_scale_v + num_scale_d;
    }
    for (int v = 0; v < n_vd; v++) {
        num[v] = score[2 * v];
        aim[v] = score[2 * v + 1];
    }
}

void adm_dwt_decouple_cm_avx512(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    if (n_vd == 2)
        adm_dwt_decouple_cm_avx512_impl(buf, w, h, src_stride, csf, 2, num, aim, false);
    else
        adm_dwt_decouple_cm_avx512_impl(buf, w, h, src_stride, csf, 1, num, aim, false);
}

void adm_dwt_decouple_cm_approx_avx512(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    if (n_vd == 2)
        adm_dwt_decouple_cm_avx512_impl(buf, w, h, src_stride, csf, 2, num, aim, true);
    else
        adm_dwt_decouple_cm_avx512_impl(buf, w, h, src_stride, csf, 1, num, aim, true);
}

static inline __mmask8 i4_adm_cm_tail_mask(int rem)
{
    return rem >= 8 ? (__mmask8)0xFF : (__mmask8)((1u << rem) - 1);
}

static inline void i4_adm_cm_row_sum(int32_t *dst, int32_t *const flt[3], int row, int stride, int col0, int n)
{
    for (int p = 0; p < n; p += 16) {
        const __mmask16 m = adm_cm_tail_mask(n - p);
        const size_t off = (size_t)row * stride + col0 + p;
        __m512i sum = _mm512_add_epi32(_mm512_maskz_loadu_epi32(m, flt[0] + off), _mm512_maskz_loadu_epi32(m, flt[1] + off));
        sum = _mm512_add_epi32(sum, _mm512_maskz_loadu_epi32(m, flt[2] + off));
        _mm512_storeu_si512((__m512i *)(dst + p), sum);
    }
}

static inline void i4_adm_cm_centre(int32_t *dst, int32_t *const ang[3], int32_t *const flt[3], int row, int stride,
                                    int col0, int n, int32_t add_bef_shift, uint32_t shift)
{
    const __m512i one_by_15 = _mm512_set1_epi64(I4_ONE_BY_15);
    const __m512i round = _mm512_set1_epi64(add_bef_shift);
    const __m128i cnt = _mm_cvtsi32_si128((int)shift);
    for (int p = 0; p < n; p += 8) {
        const __mmask8 m = i4_adm_cm_tail_mask(n - p);
        const size_t off = (size_t)row * stride + col0 + p;
        __m256i acc = _mm256_setzero_si256();
        for (int b = 0; b < 3; b++) {
            __m512i a = _mm512_cvtepi32_epi64(_mm256_maskz_loadu_epi32(m, ang[b] + off));
            const __m256i f = _mm256_maskz_loadu_epi32(m, flt[b] + off);
            a = _mm512_sra_epi64(_mm512_add_epi64(_mm512_mul_epi32(_mm512_abs_epi64(a), one_by_15), round), cnt);
            acc = _mm256_add_epi32(acc, _mm256_sub_epi32(_mm512_cvtepi64_epi32(a), f));
        }
        _mm256_storeu_si256((__m256i *)(dst + p), acc);
    }
}

typedef struct {
    __m512i rf[3], fix_one_by_30, one_by_15, add_d, add_f;
    const int32_t *dec[3];
} I4CsfRow;

static FORCE_INLINE void
i4_adm_cm_row_csf_block(const I4CsfRow *k, int32_t *sum_dst, int32_t *cen_dst, int p, __mmask8 m, const bool want_cen)
{
    __m256i sum = _mm256_setzero_si256();
    __m256i cen = _mm256_setzero_si256();
    for (int b = 0; b < 3; b++) {
        const __m512i src = _mm512_cvtepi32_epi64(_mm256_maskz_loadu_epi32(m, k->dec[b] + p));
        const __m512i v = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(src, k->rf[b]), k->add_d), 28);
        const __m512i a = _mm512_cvtepu32_epi64(_mm256_abs_epi32(_mm512_cvtepi64_epi32(v)));
        const __m256i flt = _mm512_cvtepi64_epi32(_mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epu32(a, k->fix_one_by_30), k->add_f), 32));
        sum = _mm256_add_epi32(sum, flt);
        if (want_cen) {
            const __m256i rnd = _mm512_cvtepi64_epi32(_mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epu32(a, k->one_by_15), k->add_f), 32));
            cen = _mm256_add_epi32(cen, _mm256_sub_epi32(rnd, flt));
        }
    }
    _mm256_storeu_si256((__m256i *)(sum_dst + p), sum);
    if (want_cen)
        _mm256_storeu_si256((__m256i *)(cen_dst + p), cen);
}

static FORCE_INLINE void
i4_adm_cm_row_csf_run(const I4CsfRow *k, int32_t *sum_dst, int32_t *cen_dst, int n, const bool want_cen)
{
    int p = 0;
    for (; p + 8 <= n; p += 8)
        i4_adm_cm_row_csf_block(k, sum_dst, cen_dst, p, (__mmask8)0xFF, want_cen);
    if (p < n)
        i4_adm_cm_row_csf_block(k, sum_dst, cen_dst, p, i4_adm_cm_tail_mask(n - p), want_cen);
}

static inline void i4_adm_cm_row_csf(int32_t *sum_dst, int32_t *cen_dst, int32_t *const dec[3],
                                     const uint32_t rfactor[3], int32_t add_dst, int32_t add_flt, int row,
                                     int stride, int col0, int n)
{
    const size_t off = (size_t)row * stride + col0;
    const I4CsfRow k = {
        .rf = { _mm512_set1_epi64(rfactor[0]), _mm512_set1_epi64(rfactor[1]), _mm512_set1_epi64(rfactor[2]) },
        .fix_one_by_30 = _mm512_set1_epi64(143165577),
        .one_by_15 = _mm512_set1_epi64(I4_ONE_BY_15),
        .add_d = _mm512_set1_epi64(add_dst),
        .add_f = _mm512_set1_epi64(add_flt),
        .dec = { dec[0] + off, dec[1] + off, dec[2] + off },
    };
    if (cen_dst)
        i4_adm_cm_row_csf_run(&k, sum_dst, cen_dst, n, true);
    else
        i4_adm_cm_row_csf_run(&k, sum_dst, cen_dst, n, false);
}

static inline void i4_adm_cm_row_csf_edge(int32_t *sum_dst, int32_t *cen_dst, int32_t *const dec[3],
                                          const uint32_t rfactor[3], int32_t add_dst, int32_t add_flt, int row,
                                          int stride, int col0, int n, bool pad)
{
    const int l = pad;
    i4_adm_cm_row_csf(sum_dst + l, cen_dst ? cen_dst + l : NULL, dec, rfactor, add_dst, add_flt, row, stride,
                      col0 + l, n - 2 * l);
    if (pad) {
        sum_dst[0] = sum_dst[2];
        sum_dst[n - 1] = sum_dst[n - 2];
        if (cen_dst) { cen_dst[0] = cen_dst[2]; cen_dst[n - 1] = cen_dst[n - 2]; }
    }
}

static FORCE_INLINE void
i4_adm_dwt_decouple_cm_avx512_impl(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2],
        const int n_vd, float num[2], float aim[2], const bool approx)
{
    const int np = 2 * n_vd;
#define CM_BLOCK8(M) { \
                const int col = start_col + q; \
                for (int p = 0; p < np; p++) { \
                    __m512i xh_512 = _mm512_cvtepi32_epi64(_mm256_maskz_loadu_epi32(M, x_src[p & 1]->band_h + ADM_RING_ROW(i) * src_stride + col)); \
                    __m512i xv_512 = _mm512_cvtepi32_epi64(_mm256_maskz_loadu_epi32(M, x_src[p & 1]->band_v + ADM_RING_ROW(i) * src_stride + col)); \
                    __m512i xd_512 = _mm512_cvtepi32_epi64(_mm256_maskz_loadu_epi32(M, x_src[p & 1]->band_d + ADM_RING_ROW(i) * src_stride + col)); \
\
                    xh_512 = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(xh_512, rfactor_v[p >> 1][0]), add_shift), shift_dst[scale - 1]); \
                    xv_512 = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(xv_512, rfactor_v[p >> 1][1]), add_shift), shift_dst[scale - 1]); \
                    xd_512 = _mm512_srai_epi64(_mm512_add_epi64(_mm512_mul_epi32(xd_512, rfactor_v[p >> 1][2]), add_shift), shift_dst[scale - 1]); \
\
                    __m256i thr_256 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(t_row[p] + q)), \
                                                       _mm256_loadu_si256((const __m256i *)(t_row[p] + q + 1))); \
                    thr_256 = _mm256_add_epi32(thr_256, _mm256_loadu_si256((const __m256i *)(t_row[p] + q + 2))); \
                    thr_256 = _mm256_add_epi32(thr_256, _mm256_loadu_si256((const __m256i *)(cen_cur[p] + q + 1))); \
                    const __m512i thr_512 = _mm512_cvtepi32_epi64(_mm256_maskz_mov_epi32(M, thr_256)); \
\
                    if (approx) { \
                        I4_ADM_CM_ACCUM_APPROX_avx512(xh_512, thr_512, shift_sub, sc_cub, dacc[p][0]); \
                        I4_ADM_CM_ACCUM_APPROX_avx512(xv_512, thr_512, shift_sub, sc_cub, dacc[p][1]); \
                        I4_ADM_CM_ACCUM_APPROX_avx512(xd_512, thr_512, shift_sub, sc_cub, dacc[p][2]); \
                    } else { \
                        I4_ADM_CM_ACCUM_ROUND_avx512(xh_512, thr_512, shift_sub, xh_sq, add_shift_sq, shift_sq, val, \
                                              add_shift_cub, shift_cub, acc[p][0]); \
                        I4_ADM_CM_ACCUM_ROUND_avx512(xv_512, thr_512, shift_sub, xv_sq, add_shift_sq, shift_sq, val, \
                                              add_shift_cub, shift_cub, acc[p][1]); \
                        I4_ADM_CM_ACCUM_ROUND_avx512(xd_512, thr_512, shift_sub, xd_sq, add_shift_sq, shift_sq, val, \
                                              add_shift_cub, shift_cub, acc[p][2]); \
                    } \
                } \
\
}
    const uint32_t *const rfactor[2] = { csf[0]->rfactor, csf[n_vd - 1]->rfactor };

    const uint32_t shift_dst[3] = { 28, 28, 28 };
    const uint32_t shift_flt[3] = { 32, 32, 32 };
    int32_t add_bef_shift_dst[3], add_bef_shift_flt[3];
    for (unsigned idx = 0; idx < 3; ++idx) {
        add_bef_shift_dst[idx] = (1u << (shift_dst[idx] - 1));
        add_bef_shift_flt[idx] = (1u << (shift_flt[idx] - 1));
    }

    const uint32_t shift_cub = (uint32_t)ceil(log2(w));
    const uint32_t add_shift_cub = (uint32_t)pow(2, (shift_cub - 1));

    const uint32_t shift_inner_accum = (uint32_t)ceil(log2(h));
    const uint32_t add_shift_inner_accum = (uint32_t)pow(2, (shift_inner_accum - 1));

    float final_shift[3] = { pow(2,(45 - shift_cub - shift_inner_accum)),
                             pow(2,(39 - shift_cub - shift_inner_accum)),
                             pow(2,(36 - shift_cub - shift_inner_accum)) };

    const int32_t shift_sq = 30;
    const int32_t add_shift_sq = 536870912; //2^29
    const int32_t shift_sub = 0;

    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left;
    const int bottom = h - top;

    const bool edge_c = left <= 0, edge_r = top <= 0;
    const int start_col = edge_c ? 0 : left;
    const int end_col = edge_c ? w : right;
    const int start_row = edge_r ? 0 : top;
    const int end_row = edge_r ? h : bottom;

    const i4_adm_dwt_band_t *const x_src[2] = { &buf->i4_decouple_r, &buf->i4_decouple_a };
    const i4_adm_dwt_band_t *const csf_src[2] = { &buf->i4_decouple_a, &buf->i4_decouple_r };
    int32_t *const csf_dec[2][3] = {
        { csf_src[0]->band_h, csf_src[0]->band_v, csf_src[0]->band_d },
        { csf_src[1]->band_h, csf_src[1]->band_v, csf_src[1]->band_d },
    };

    int64_t accum[4][3] = { { 0 } };

    const int n_out = end_col - start_col;
    const int n_t = n_out + 2;
    const int n_tp = (n_t + 32) & ~15;
    int dec_left, dec_right;
    adm_decouple_cols(w, &dec_left, &dec_right);
    const int pipe_c0 = buf->dwt_col0 > 0 ? buf->dwt_col0 : 0;
    const int pipe_c1 = buf->dwt_col1 < w ? buf->dwt_col1 : w;
    int pipe_in0 = 0, pipe_in1 = 0;
        dwt2_tap_range(buf->pipe_w, pipe_c0, pipe_c1, &pipe_in0, &pipe_in1);
#define DEC_ROW(r) do { \
            adm_pipe_dwt_row_s123(buf, scale, (r), src_stride, pipe_in0, pipe_in1); \
        adm_decouple_s123_avx512_row(buf, ADM_RING_ROW(r), ADM_RING_ROW(r), dec_left, dec_right, src_stride, buf->enhn_gain_limit, buf->div_lookup); \
        if ((r) >= top && (r) < bottom) { \
            uint64_t ds[3]; \
            adm_csf_den_s123_avx512_row(&buf->i4_ref_dwt2, scale, ADM_RING_ROW(r), left, right, src_stride, buf->den_shift_cub, ds); \
            const uint64_t den_add = buf->den_shift_accum ? (uint64_t)1 << (buf->den_shift_accum - 1) : 0; \
            for (int dk = 0; dk < 3; dk++) \
                buf->den_accum[dk] += (ds[dk] + den_add) >> buf->den_shift_accum; \
        } \
    } while (0)
    const int pipe_r0 = buf->dwt_row0 > 0 ? buf->dwt_row0 : 0;
    const int pipe_r1 = buf->dwt_row1 < h ? buf->dwt_row1 : h;
        for (int r = pipe_r0; r < start_row - 1; r++)
            adm_pipe_dwt_row_s123(buf, scale, r, src_stride, pipe_in0, pipe_in1);
    if (n_out > 0 && end_row > start_row) {
            if (!edge_r)
                DEC_ROW(start_row - 1);
            DEC_ROW(start_row);
        int32_t *row_sum[4][3], *t_row[4], *cen_cur[4], *cen_next[4];
        for (int p = 0; p < np; p++) {
            int32_t *base = buf->cm_scratch + (size_t)p * 6 * n_tp;
            row_sum[p][0] = base; row_sum[p][1] = base + n_tp; row_sum[p][2] = base + 2 * n_tp;
            t_row[p] = base + 3 * n_tp; cen_cur[p] = base + 4 * n_tp; cen_next[p] = base + 5 * n_tp;
            if (!edge_r)
                i4_adm_cm_row_csf_edge(row_sum[p][0], NULL, csf_dec[p & 1], rfactor[p >> 1], add_bef_shift_dst[scale - 1],
                              add_bef_shift_flt[scale - 1], ADM_RING_ROW(start_row - 1), src_stride, start_col - 1, n_t, edge_c);
            i4_adm_cm_row_csf_edge(row_sum[p][1], cen_cur[p], csf_dec[p & 1], rfactor[p >> 1], add_bef_shift_dst[scale - 1],
                              add_bef_shift_flt[scale - 1], ADM_RING_ROW(start_row), src_stride, start_col - 1, n_t, edge_c);
        }

        __m512i rfactor_v[2][3];
        for (int vd = 0; vd < 2; vd++)
            for (int k = 0; k < 3; k++)
                rfactor_v[vd][k] = _mm512_set1_epi64(rfactor[vd][k]);
        const __m512i add_shift = _mm512_set1_epi64(add_bef_shift_dst[scale - 1]);

        for (int i = start_row; i < end_row; ++i) {
            const bool last = edge_r && i == h - 1;
            if (!last)
                DEC_ROW(i + 1);
            __m512i acc[4][3];
            __m512d dacc[4][3];
            const __m512d sc_cub = _mm512_set1_pd(ldexp(1.0, -(int)(30 + shift_cub)));
            for (int p = 0; p < np; p++) {
                for (int k = 0; k < 3; k++)
                    { acc[p][k] = _mm512_setzero_si512(); dacc[p][k] = _mm512_setzero_pd(); }
                if (last) {
                    memcpy(row_sum[p][2], row_sum[p][1], n_t * sizeof(int32_t));
                } else {
                    i4_adm_cm_row_csf_edge(row_sum[p][2], cen_next[p], csf_dec[p & 1], rfactor[p >> 1], add_bef_shift_dst[scale - 1],
                                  add_bef_shift_flt[scale - 1], ADM_RING_ROW(i + 1), src_stride, start_col - 1, n_t, edge_c);
                    if (edge_r && i == 0)
                        memcpy(row_sum[p][0], row_sum[p][2], n_t * sizeof(int32_t));
                }
                for (int q = 0; q < n_t; q += 16) {
                    __m512i t = _mm512_add_epi32(_mm512_loadu_si512((const __m512i *)(row_sum[p][0] + q)),
                                                 _mm512_loadu_si512((const __m512i *)(row_sum[p][1] + q)));
                    t = _mm512_add_epi32(t, _mm512_loadu_si512((const __m512i *)(row_sum[p][2] + q)));
                    _mm512_storeu_si512((__m512i *)(t_row[p] + q), t);
                }
            }

            {
                const __mmask8 full = (__mmask8)0xFF;
                int q = 0;
                for (; q + 8 <= n_out; q += 8)
                    CM_BLOCK8(full)
                if (q < n_out) {
                    const __mmask8 m = i4_adm_cm_tail_mask(n_out - q);
                    CM_BLOCK8(m)
                }
            }
#undef CM_BLOCK8

            for (int p = 0; p < np; p++) {
                for (int k = 0; k < 3; k++)
                    accum[p][k] += ((approx ? (int64_t) llround(_mm512_reduce_add_pd(dacc[p][k]))
                                             : adm_cm_hsum_epi64(acc[p][k], _mm512_setzero_si512())) +
                                    add_shift_inner_accum) >> shift_inner_accum;

                int32_t *oldest = row_sum[p][0];
                row_sum[p][0] = row_sum[p][1];
                row_sum[p][1] = row_sum[p][2];
                row_sum[p][2] = oldest;
                int32_t *done = cen_cur[p];
                cen_cur[p] = cen_next[p];
                cen_next[p] = done;
            }
        }
    }

        for (int r = end_row + 1; r < pipe_r1; r++)
            adm_pipe_dwt_row_s123(buf, scale, r, src_stride, pipe_in0, pipe_in1);
#undef DEC_ROW

    float score[4];
    for (int p = 0; p < np; p++) {
        const double noise_weight = (p & 1) ? 0.0 : csf[p >> 1]->noise_weight;
        float f_accum_h = (float)(accum[p][0] / final_shift[scale - 1]);
        float f_accum_v = (float)(accum[p][1] / final_shift[scale - 1]);
        float f_accum_d = (float)(accum[p][2] / final_shift[scale - 1]);

        float num_scale_h = powf(f_accum_h, 1.0f / 3.0f) + powf((bottom - top) * (right - left) * noise_weight, 1.0f / 3.0f);
        float num_scale_v = powf(f_accum_v, 1.0f / 3.0f) + powf((bottom - top) * (right - left) * noise_weight, 1.0f / 3.0f);
        float num_scale_d = powf(f_accum_d, 1.0f / 3.0f) + powf((bottom - top) * (right - left) * noise_weight, 1.0f / 3.0f);
        score[p] = num_scale_h + num_scale_v + num_scale_d;
    }
    for (int v = 0; v < n_vd; v++) {
        num[v] = score[2 * v];
        aim[v] = score[2 * v + 1];
    }
}

void i4_adm_dwt_decouple_cm_avx512(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    if (n_vd == 2)
        i4_adm_dwt_decouple_cm_avx512_impl(buf, w, h, src_stride, scale, csf, 2, num, aim, false);
    else
        i4_adm_dwt_decouple_cm_avx512_impl(buf, w, h, src_stride, scale, csf, 1, num, aim, false);
}

void i4_adm_dwt_decouple_cm_approx_avx512(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    if (n_vd == 2)
        i4_adm_dwt_decouple_cm_avx512_impl(buf, w, h, src_stride, scale, csf, 2, num, aim, true);
    else
        i4_adm_dwt_decouple_cm_avx512_impl(buf, w, h, src_stride, scale, csf, 1, num, aim, true);
}

void adm_dwt2_s123_combined_avx512_row(const int32_t *i4_ref_scale, const int32_t *i4_curr_dis,
                                   AdmBuffer *buf, int w, int h, int ref_stride,
                                   int dis_stride, int dst_stride, int scale, int i, int hvd_row,
    int col_in0, int col_in1)
{
(void) h;
const i4_adm_dwt_band_t *i4_ref_dwt2 = &buf->i4_ref_dwt2;
const i4_adm_dwt_band_t *i4_dis_dwt2 = &buf->i4_dis_dwt2;
int **ind_y = buf->ind_y;
int **ind_x = buf->ind_x;

const int16_t *filter_lo = dwt2_db2_coeffs_lo;
const int16_t *filter_hi = dwt2_db2_coeffs_hi;

const int32_t add_bef_shift_round_HP[3] = { 16384, 32768, 16384 };
const int16_t shift_VerticalPass[3] = { 0, 16, 16 };
const int16_t shift_HorizontalPass[3] = { 15, 16, 15 };

int32_t *tmplo_ref = buf->tmp_ref;
int32_t *tmphi_ref = tmplo_ref + w;
int32_t *tmplo_dis = tmphi_ref + w;
int32_t *tmphi_dis = tmplo_dis + w;
int32_t s10, s11, s12, s13;

int64_t accum_ref;

int shift_VP =  shift_VerticalPass[scale - 1];
int shift_HP =  shift_HorizontalPass[scale - 1];
int add_bef_shift_HP = add_bef_shift_round_HP[scale - 1];

#define DWT_VBLOCK(M, P16) \
            for (int pic = 0; pic < 2; pic++) { \
                const __m512i r0 = _mm512_maskz_loadu_epi32(M, rows[pic][0] + j); \
                const __m512i r1 = _mm512_maskz_loadu_epi32(M, rows[pic][1] + j); \
                const __m512i r2 = _mm512_maskz_loadu_epi32(M, rows[pic][2] + j); \
                const __m512i r3 = _mm512_maskz_loadu_epi32(M, rows[pic][3] + j); \
                /* the 16 bit halves of two rows in one dword each: row 0 low, row 1 high; 0xE4 selects a where the \
                 * mask is set and b elsewhere. The high halves xh are the high 16 bits of the rows: those of row 1 are \
                 * already in place, and those of row 0 are shifted down, the bits above them being masked off. */ \
                const __m512i h01 = _mm512_ternarylogic_epi32(_mm512_srli_epi32(r0, 16), r1, mask16, 0xE4); \
                const __m512i h23 = _mm512_ternarylogic_epi32(_mm512_srli_epi32(r2, 16), r3, mask16, 0xE4); \
                const __m512i l01 = _mm512_xor_si512(_mm512_ternarylogic_epi32(r0, _mm512_slli_epi32(r1, 16), mask16, 0xE4), bias); \
                const __m512i l23 = _mm512_xor_si512(_mm512_ternarylogic_epi32(r2, _mm512_slli_epi32(r3, 16), mask16, 0xE4), bias); \
\
                const __m512i sh_lo = _mm512_add_epi32(_mm512_madd_epi16(h01, f01_lo_v), _mm512_madd_epi16(h23, f23_lo_v)); \
                const __m512i sh_hi = _mm512_add_epi32(_mm512_madd_epi16(h01, f01_hi_v), _mm512_madd_epi16(h23, f23_hi_v)); \
                const __m512i sl_lo = _mm512_add_epi32(_mm512_madd_epi16(l01, f01_lo_v), _mm512_madd_epi16(l23, f23_lo_v)); \
                const __m512i sl_hi = _mm512_add_epi32(_mm512_madd_epi16(l01, f01_hi_v), _mm512_madd_epi16(l23, f23_hi_v)); \
\
                __m512i res_lo, res_hi; \
                if (P16) { \
                    res_lo = _mm512_add_epi32(_mm512_add_epi32(sh_lo, c_lo_hi), \
                                              _mm512_srai_epi32(_mm512_add_epi32(sl_lo, round_l), 16)); \
                    res_hi = _mm512_add_epi32(sh_hi, _mm512_srai_epi32(_mm512_add_epi32(sl_hi, round_l), 16)); \
                } else { \
                    res_lo = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(sh_lo, 16), sl_lo), c_lo); \
                    res_hi = _mm512_add_epi32(_mm512_slli_epi32(sh_hi, 16), sl_hi); \
                } \
                _mm512_mask_storeu_epi32(tmp_lo[pic] + j, M, res_lo); \
                _mm512_mask_storeu_epi32(tmp_hi[pic] + j, M, res_hi); \
            }
    {
        const __m512i f01_lo_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_lo[1] << 16) | (uint16_t)filter_lo[0]));
        const __m512i f23_lo_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_lo[3] << 16) | (uint16_t)filter_lo[2]));
        const __m512i f01_hi_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_hi[1] << 16) | (uint16_t)filter_hi[0]));
        const __m512i f23_hi_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_hi[3] << 16) | (uint16_t)filter_hi[2]));
        const __m512i mask16 = _mm512_set1_epi32(0xFFFF);
        const __m512i bias = _mm512_set1_epi32((int32_t)0x80008000u);
        const __m512i round_l = _mm512_set1_epi32(32768);
        const __m512i c_lo = _mm512_set1_epi32((int32_t)((uint32_t)dwt2_db2_coeffs_lo_sum << 15));
        const __m512i c_lo_hi = _mm512_set1_epi32(dwt2_db2_coeffs_lo_sum >> 1);
        const int vp16 = shift_VP == 16;
        const int32_t *const src_planes[2] = { i4_ref_scale, i4_curr_dis };
        const int src_strides[2] = { ref_stride, dis_stride };
        int32_t *const tmp_lo[2] = { tmplo_ref, tmplo_dis };
        int32_t *const tmp_hi[2] = { tmphi_ref, tmphi_dis };
        const int32_t *rows[2][4];
        for (int pic = 0; pic < 2; pic++)
            for (int k = 0; k < 4; k++)
                rows[pic][k] = src_planes[pic] + (size_t)ind_y[k][i] * src_strides[pic];
        const __mmask16 full = (__mmask16)0xFFFF;
#define DWT_VLOOP(P16) \
        { \
            int j = col_in0; \
            for (; j + 16 <= col_in1; j += 16) { \
                DWT_VBLOCK(full, P16) \
            } \
            if (j < col_in1) { \
                const __mmask16 m = (__mmask16)((1u << (col_in1 - j)) - 1); \
                DWT_VBLOCK(m, P16) \
            } \
        }
        if (vp16)
            DWT_VLOOP(1)
        else
            DWT_VLOOP(0)
#undef DWT_VLOOP
#undef DWT_VBLOCK
    }

    // j == 0
    {
        int j = 0;
        int j0 = ind_x[0][j];
        int j1 = ind_x[1][j];
        int j2 = ind_x[2][j];
        int j3 = ind_x[3][j];

        s10 = tmplo_ref[j0];
        s11 = tmplo_ref[j1];
        s12 = tmplo_ref[j2];
        s13 = tmplo_ref[j3];

        accum_ref = 0;
        accum_ref += (int64_t)filter_lo[0] * s10;
        accum_ref += (int64_t)filter_lo[1] * s11;
        accum_ref += (int64_t)filter_lo[2] * s12;
        accum_ref += (int64_t)filter_lo[3] * s13;
        i4_ref_dwt2->band_a[i * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        accum_ref = 0;
        accum_ref += (int64_t)filter_hi[0] * s10;
        accum_ref += (int64_t)filter_hi[1] * s11;
        accum_ref += (int64_t)filter_hi[2] * s12;
        accum_ref += (int64_t)filter_hi[3] * s13;
        i4_ref_dwt2->band_v[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        s10 = tmphi_ref[j0];
        s11 = tmphi_ref[j1];
        s12 = tmphi_ref[j2];
        s13 = tmphi_ref[j3];

        accum_ref = 0;
        accum_ref += (int64_t)filter_lo[0] * s10;
        accum_ref += (int64_t)filter_lo[1] * s11;
        accum_ref += (int64_t)filter_lo[2] * s12;
        accum_ref += (int64_t)filter_lo[3] * s13;
        i4_ref_dwt2->band_h[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        accum_ref = 0;
        accum_ref += (int64_t)filter_hi[0] * s10;
        accum_ref += (int64_t)filter_hi[1] * s11;
        accum_ref += (int64_t)filter_hi[2] * s12;
        accum_ref += (int64_t)filter_hi[3] * s13;
        i4_ref_dwt2->band_d[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        s10 = tmplo_dis[j0];
        s11 = tmplo_dis[j1];
        s12 = tmplo_dis[j2];
        s13 = tmplo_dis[j3];

        accum_ref = 0;
        accum_ref += (int64_t)filter_lo[0] * s10;
        accum_ref += (int64_t)filter_lo[1] * s11;
        accum_ref += (int64_t)filter_lo[2] * s12;
        accum_ref += (int64_t)filter_lo[3] * s13;
        i4_dis_dwt2->band_a[i * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        accum_ref = 0;
        accum_ref += (int64_t)filter_hi[0] * s10;
        accum_ref += (int64_t)filter_hi[1] * s11;
        accum_ref += (int64_t)filter_hi[2] * s12;
        accum_ref += (int64_t)filter_hi[3] * s13;
        i4_dis_dwt2->band_v[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        s10 = tmphi_dis[j0];
        s11 = tmphi_dis[j1];
        s12 = tmphi_dis[j2];
        s13 = tmphi_dis[j3];

        accum_ref = 0;
        accum_ref += (int64_t)filter_lo[0] * s10;
        accum_ref += (int64_t)filter_lo[1] * s11;
        accum_ref += (int64_t)filter_lo[2] * s12;
        accum_ref += (int64_t)filter_lo[3] * s13;
        i4_dis_dwt2->band_h[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        accum_ref = 0;
        accum_ref += (int64_t)filter_hi[0] * s10;
        accum_ref += (int64_t)filter_hi[1] * s11;
        accum_ref += (int64_t)filter_hi[2] * s12;
        accum_ref += (int64_t)filter_hi[3] * s13;
        i4_dis_dwt2->band_d[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);
    }

#define DWT_HBLOCK(OM, LA0, LA1, LB0, LB1, P16) \
            for (int t = 0; t < 4; t++) { \
                const int32_t *src = tmps[t] + 2 * jh - 1; \
                const __m512i a0 = _mm512_maskz_loadu_epi32(LA0, src); \
                const __m512i a1 = _mm512_maskz_loadu_epi32(LA1, src + 16); \
                const __m512i b0 = _mm512_maskz_loadu_epi32(LB0, src + 2); \
                const __m512i b1 = _mm512_maskz_loadu_epi32(LB1, src + 18); \
                const __m512i h01 = _mm512_permutex2var_epi16(a0, idx_h, a1); \
                const __m512i h23 = _mm512_permutex2var_epi16(b0, idx_h, b1); \
                const __m512i l01 = _mm512_xor_si512(_mm512_permutex2var_epi16(a0, idx_l, a1), bias); \
                const __m512i l23 = _mm512_xor_si512(_mm512_permutex2var_epi16(b0, idx_l, b1), bias); \
\
                const __m512i sh_lo = _mm512_add_epi32(_mm512_madd_epi16(h01, f01_lo_v), _mm512_madd_epi16(h23, f23_lo_v)); \
                const __m512i sh_hi = _mm512_add_epi32(_mm512_madd_epi16(h01, f01_hi_v), _mm512_madd_epi16(h23, f23_hi_v)); \
                const __m512i sl_lo = _mm512_add_epi32(_mm512_madd_epi16(l01, f01_lo_v), _mm512_madd_epi16(l23, f23_lo_v)); \
                const __m512i sl_hi = _mm512_add_epi32(_mm512_madd_epi16(l01, f01_hi_v), _mm512_madd_epi16(l23, f23_hi_v)); \
\
                __m512i res_lo, res_hi; \
                if (P16) { \
                    res_lo = _mm512_add_epi32(_mm512_add_epi32(sh_lo, c_lo), \
                                              _mm512_srai_epi32(_mm512_add_epi32(sl_lo, round_l), 16)); \
                    res_hi = _mm512_add_epi32(sh_hi, _mm512_srai_epi32(_mm512_add_epi32(sl_hi, round_l), 16)); \
                } else { \
                    res_lo = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(sh_lo, 1), c_lo), \
                                              _mm512_srai_epi32(_mm512_add_epi32(sl_lo, round_l), 15)); \
                    res_hi = _mm512_add_epi32(_mm512_slli_epi32(sh_hi, 1), \
                                              _mm512_srai_epi32(_mm512_add_epi32(sl_hi, round_l), 15)); \
                } \
                _mm512_mask_storeu_epi32(out_lo[t] + jh, OM, res_lo); \
                _mm512_mask_storeu_epi32(out_hi[t] + jh, OM, res_hi); \
            }
    int jh = 1;
    int j_tail = 1;
    {
        const __m512i f01_lo_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_lo[1] << 16) | (uint16_t)filter_lo[0]));
        const __m512i f23_lo_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_lo[3] << 16) | (uint16_t)filter_lo[2]));
        const __m512i f01_hi_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_hi[1] << 16) | (uint16_t)filter_hi[0]));
        const __m512i f23_hi_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_hi[3] << 16) | (uint16_t)filter_hi[2]));
        const __m512i bias = _mm512_set1_epi32((int32_t)0x80008000u);
        const __m512i idx_h = _mm512_set_epi16(63,61,59,57,55,53,51,49,47,45,43,41,39,37,35,33,
                                               31,29,27,25,23,21,19,17,15,13,11,9,7,5,3,1);
        const __m512i idx_l = _mm512_set_epi16(62,60,58,56,54,52,50,48,46,44,42,40,38,36,34,32,
                                               30,28,26,24,22,20,18,16,14,12,10,8,6,4,2,0);
        const int hp16 = shift_HP == 16;
        const __m512i round_l = _mm512_set1_epi32(hp16 ? 32768 : 16384);
        const __m512i c_lo = _mm512_set1_epi32(hp16 ? dwt2_db2_coeffs_lo_sum >> 1 : dwt2_db2_coeffs_lo_sum);
        const int32_t *const tmps[4] = { tmplo_ref, tmphi_ref, tmplo_dis, tmphi_dis };
        int32_t *const out_lo[4] = { i4_ref_dwt2->band_a + i * dst_stride, i4_ref_dwt2->band_h + hvd_row * dst_stride,
                                     i4_dis_dwt2->band_a + i * dst_stride, i4_dis_dwt2->band_h + hvd_row * dst_stride };
        int32_t *const out_hi[4] = { i4_ref_dwt2->band_v + hvd_row * dst_stride, i4_ref_dwt2->band_d + hvd_row * dst_stride,
                                     i4_dis_dwt2->band_v + hvd_row * dst_stride, i4_dis_dwt2->band_d + hvd_row * dst_stride };
        const int jlim = (w + 1) / 2 - 2 > 1 ? (w + 1) / 2 - 2 : 1;
        j_tail = jlim;
        const __mmask16 full = (__mmask16)0xFFFF;
#define DWT_HLOOP(P16) \
        { \
            for (; jh + 16 <= jlim; jh += 16) \
                DWT_HBLOCK(full, full, full, full, full, P16) \
            if (jh < jlim) { \
                /* the last block holds fewer than 16 outputs; the taps of the outputs that are kept are all inside \
                 * the row, the loads of the others are masked off */ \
                const int rem = jlim - jh; \
                const __mmask16 om = (__mmask16)((1u << rem) - 1); \
                const int avail = w - (2 * jh - 1); \
                const __mmask16 la0 = DWT_LMASK(avail), la1 = DWT_LMASK(avail - 16); \
                const __mmask16 lb0 = DWT_LMASK(avail - 2), lb1 = DWT_LMASK(avail - 18); \
                DWT_HBLOCK(om, la0, la1, lb0, lb1, P16) \
            } \
        }
#define DWT_LMASK(n) ((n) >= 16 ? (__mmask16)0xFFFF : (n) <= 0 ? (__mmask16)0 : (__mmask16)((1u << (n)) - 1))
        if (hp16)
            DWT_HLOOP(1)
        else
            DWT_HLOOP(0)
#undef DWT_LMASK
#undef DWT_HLOOP
#undef DWT_HBLOCK
    }

    for (int j = j_tail; j < (w + 1) / 2; ++j)
    {
        int j0 = ind_x[0][j];
        int j1 = ind_x[1][j];
        int j2 = ind_x[2][j];
        int j3 = ind_x[3][j];

        s10 = tmplo_ref[j0];
        s11 = tmplo_ref[j1];
        s12 = tmplo_ref[j2];
        s13 = tmplo_ref[j3];

        accum_ref = 0;
        accum_ref += (int64_t)filter_lo[0] * s10;
        accum_ref += (int64_t)filter_lo[1] * s11;
        accum_ref += (int64_t)filter_lo[2] * s12;
        accum_ref += (int64_t)filter_lo[3] * s13;
        i4_ref_dwt2->band_a[i * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        accum_ref = 0;
        accum_ref += (int64_t)filter_hi[0] * s10;
        accum_ref += (int64_t)filter_hi[1] * s11;
        accum_ref += (int64_t)filter_hi[2] * s12;
        accum_ref += (int64_t)filter_hi[3] * s13;
        i4_ref_dwt2->band_v[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        s10 = tmphi_ref[j0];
        s11 = tmphi_ref[j1];
        s12 = tmphi_ref[j2];
        s13 = tmphi_ref[j3];

        accum_ref = 0;
        accum_ref += (int64_t)filter_lo[0] * s10;
        accum_ref += (int64_t)filter_lo[1] * s11;
        accum_ref += (int64_t)filter_lo[2] * s12;
        accum_ref += (int64_t)filter_lo[3] * s13;
        i4_ref_dwt2->band_h[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        accum_ref = 0;
        accum_ref += (int64_t)filter_hi[0] * s10;
        accum_ref += (int64_t)filter_hi[1] * s11;
        accum_ref += (int64_t)filter_hi[2] * s12;
        accum_ref += (int64_t)filter_hi[3] * s13;
        i4_ref_dwt2->band_d[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        s10 = tmplo_dis[j0];
        s11 = tmplo_dis[j1];
        s12 = tmplo_dis[j2];
        s13 = tmplo_dis[j3];

        accum_ref = 0;
        accum_ref += (int64_t)filter_lo[0] * s10;
        accum_ref += (int64_t)filter_lo[1] * s11;
        accum_ref += (int64_t)filter_lo[2] * s12;
        accum_ref += (int64_t)filter_lo[3] * s13;
        i4_dis_dwt2->band_a[i * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        accum_ref = 0;
        accum_ref += (int64_t)filter_hi[0] * s10;
        accum_ref += (int64_t)filter_hi[1] * s11;
        accum_ref += (int64_t)filter_hi[2] * s12;
        accum_ref += (int64_t)filter_hi[3] * s13;
        i4_dis_dwt2->band_v[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        s10 = tmphi_dis[j0];
        s11 = tmphi_dis[j1];
        s12 = tmphi_dis[j2];
        s13 = tmphi_dis[j3];

        accum_ref = 0;
        accum_ref += (int64_t)filter_lo[0] * s10;
        accum_ref += (int64_t)filter_lo[1] * s11;
        accum_ref += (int64_t)filter_lo[2] * s12;
        accum_ref += (int64_t)filter_lo[3] * s13;
        i4_dis_dwt2->band_h[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);

        accum_ref = 0;
        accum_ref += (int64_t)filter_hi[0] * s10;
        accum_ref += (int64_t)filter_hi[1] * s11;
        accum_ref += (int64_t)filter_hi[2] * s12;
        accum_ref += (int64_t)filter_hi[3] * s13;
        i4_dis_dwt2->band_d[hvd_row * dst_stride + j] = (int32_t)((accum_ref + add_bef_shift_HP) >> shift_HP);
    }

}

static inline __mmask32 dwt2_16_avail_mask(int avail)
{
    if (avail >= 32) return 0xFFFFFFFFu;
    if (avail <= 0) return 0;
    return (__mmask32)((1u << avail) - 1);
}

static inline void dwt2_16_hp_masked_store(int16_t *dst, __mmask32 store_mask,
                                           __m512i s0, __m512i s2,
                                           __m512i s0_32, __m512i s2_32,
                                           __m512i f01, __m512i f23,
                                           int32_t add_shift_HP, int16_t shift_HP)
{
    __m512i lo = _mm512_add_epi32(_mm512_madd_epi16(s0, f01), _mm512_madd_epi16(s2, f23));
    __m512i hi = _mm512_add_epi32(_mm512_madd_epi16(s0_32, f01), _mm512_madd_epi16(s2_32, f23));
    lo = _mm512_srai_epi32(_mm512_add_epi32(lo, _mm512_set1_epi32(add_shift_HP)), shift_HP);
    hi = _mm512_srai_epi32(_mm512_add_epi32(hi, _mm512_set1_epi32(add_shift_HP)), shift_HP);
    __m512i out = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(lo)),
                                     _mm512_cvtepi32_epi16(hi), 1);
    _mm512_mask_storeu_epi16(dst, store_mask, out);
}

static inline void dwt2_16_hp_masked_store32(int32_t *dst, __mmask32 store_mask,
                                             __m512i s0, __m512i s2,
                                             __m512i s0_32, __m512i s2_32,
                                             __m512i f01, __m512i f23,
                                             int32_t add_shift_HP, int16_t shift_HP)
{
    __m512i lo = _mm512_add_epi32(_mm512_madd_epi16(s0, f01), _mm512_madd_epi16(s2, f23));
    __m512i hi = _mm512_add_epi32(_mm512_madd_epi16(s0_32, f01), _mm512_madd_epi16(s2_32, f23));
    lo = _mm512_srai_epi32(_mm512_add_epi32(lo, _mm512_set1_epi32(add_shift_HP)), shift_HP);
    hi = _mm512_srai_epi32(_mm512_add_epi32(hi, _mm512_set1_epi32(add_shift_HP)), shift_HP);
    _mm512_mask_storeu_epi32(dst, (__mmask16)store_mask, lo);
    _mm512_mask_storeu_epi32(dst + 16, (__mmask16)(store_mask >> 16), hi);
}

void adm_dwt2_16_avx512_row(const void *src_void, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h,
                            int src_stride, int dst_stride, int i, int hvd_row,
                            int col_in0, int col_in1)
{
    const uint16_t *src = src_void;
    const int16_t *filter_lo = dwt2_db2_coeffs_lo;
    const int16_t *filter_hi = dwt2_db2_coeffs_hi;

    const int16_t shift_VP = buf->bpc;
    const int16_t shift_HP = 16;
    const int32_t add_shift_VP = 1 << (buf->bpc - 1);
    const int32_t add_shift_HP = 32768;

    int **ind_y = buf->ind_y;
    int **ind_x = buf->ind_x;

    int16_t *tmplo = (int16_t *)buf->tmp_ref;
    int16_t *tmphi = tmplo + w;
    int32_t accum;
    int32_t *const dst_a32_row = dst->band_a32 + i * dst_stride;
    int16_t *const dst_v_row = dst->band_v + hvd_row * dst_stride;
    int16_t *const dst_h_row = dst->band_h + hvd_row * dst_stride;
    int16_t *const dst_d_row = dst->band_d + hvd_row * dst_stride;

    __m512i f01_lo = _mm512_set1_epi32(filter_lo[0] + (uint32_t)(filter_lo[1] * 65536) /* + (1 << 16) */);
    __m512i f23_lo = _mm512_set1_epi32(filter_lo[2] + (uint32_t)(filter_lo[3] * 65536) /* + (1 << 16) */);
    __m512i f01_hi = _mm512_set1_epi32(filter_hi[0] + (uint32_t)(filter_hi[1] * 65536) + (1 << 16));
    __m512i f23_hi = _mm512_set1_epi32(filter_hi[2] + (uint32_t)(filter_hi[3] * 65536) /*+ (1 << 16)*/);

    const __m512i f01_lo_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_lo[1] << 16) | (uint16_t)filter_lo[0]));
    const __m512i f23_lo_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_lo[3] << 16) | (uint16_t)filter_lo[2]));
    const __m512i f01_hi_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_hi[1] << 16) | (uint16_t)filter_hi[0]));
    const __m512i f23_hi_v = _mm512_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_hi[3] << 16) | (uint16_t)filter_hi[2]));

    __m512i accum0, accum0_lo, accum0_hi;
    //__m512i norm_lo = _mm512_set1_epi32((int32_t)dwt2_db2_coeffs_lo_sum * add_shift_VP);
    //__m512i norm_hi = _mm512_set1_epi32((int32_t)dwt2_db2_coeffs_hi_sum * add_shift_VP);

    //int w_mod32 = (w  - (w  % 32));
    const int w_half = (w + 1) / 2;
    /* columns 1 .. w_half - 3 read contiguous taps; only the last two mirror */
    const int j_vec_end = w_half - 2 > 1 ? w_half - 2 : 1;

            /* Vertical pass. */
	    /*
        for (int j = 0; j < w_mod32; j+=32) {
            accum0_lo = _mm512_setzero_si512();
            accum0_hi = _mm512_setzero_si512();

            __m512i u_s0_512 = _mm512_loadu_si512((__m512i*)(src + (ind_y[0][i] * src_stride + j)));
            __m512i u_s1_512 = _mm512_loadu_si512((__m512i*)(src + (ind_y[1][i] * src_stride + j)));
            __m512i u_s2_512 = _mm512_loadu_si512((__m512i*)(src + (ind_y[2][i] * src_stride + j)));
            __m512i u_s3_512 = _mm512_loadu_si512((__m512i*)(src + (ind_y[3][i] * src_stride + j)));

            __m512i s0_s1_lo = _mm512_unpacklo_epi16(u_s0_512, u_s1_512);
            __m512i s0_s1_hi = _mm512_unpackhi_epi16(u_s0_512, u_s1_512);
            __m512i s2_s3_lo = _mm512_unpacklo_epi16(u_s2_512, u_s3_512);
            __m512i s2_s3_hi = _mm512_unpackhi_epi16(u_s2_512, u_s3_512);

            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s0_s1_lo, f01_lo));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s0_s1_hi, f01_lo));
            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s2_s3_lo, f23_lo));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s2_s3_hi, f23_lo));

            accum0_lo = _mm512_sub_epi32(accum0_lo, norm_lo);
            accum0_hi = _mm512_sub_epi32(accum0_hi, norm_lo);
            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_set1_epi32(add_shift_VP));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_set1_epi32(add_shift_VP));
            accum0_lo = _mm512_srai_epi32(accum0_lo, shift_VP);
            accum0_hi = _mm512_srai_epi32(accum0_hi, shift_VP);

            accum0 = _mm512_packs_epi32(accum0_lo, accum0_hi);

            _mm512_storeu_si512((__m512i*)(tmplo + j), accum0);

            accum0_lo = _mm512_setzero_si512();
            accum0_hi = _mm512_setzero_si512();

            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s0_s1_lo, f01_hi));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s0_s1_hi, f01_hi));
            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s2_s3_lo, f23_hi));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s2_s3_hi, f23_hi));

            accum0_lo = _mm512_sub_epi32(accum0_lo, norm_hi);
            accum0_hi = _mm512_sub_epi32(accum0_hi, norm_hi);
            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_set1_epi32(add_shift_VP));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_set1_epi32(add_shift_VP));
            accum0_lo = _mm512_srai_epi32(accum0_lo, shift_VP);
            accum0_hi = _mm512_srai_epi32(accum0_hi, shift_VP);

            accum0 = _mm512_packs_epi32(accum0_lo, accum0_hi);

            _mm512_storeu_si512((__m512i*)(tmphi + j), accum0);
        }
	*/

#define DWT16_VBLOCK(M, B16) { \
                _mm_prefetch((const char *)(pf2 + j), _MM_HINT_T0); \
                _mm_prefetch((const char *)(pf3 + j), _MM_HINT_T0); \
                __m512i r0 = _mm512_maskz_loadu_epi16(M, row0 + j); \
                __m512i r1 = _mm512_maskz_loadu_epi16(M, row1 + j); \
                __m512i r2 = _mm512_maskz_loadu_epi16(M, row2 + j); \
                __m512i r3 = _mm512_maskz_loadu_epi16(M, row3 + j); \
                if (B16) { \
                    r0 = _mm512_xor_si512(r0, bias); r1 = _mm512_xor_si512(r1, bias); \
                    r2 = _mm512_xor_si512(r2, bias); r3 = _mm512_xor_si512(r3, bias); \
                } \
                const __m512i p01_lo = _mm512_unpacklo_epi16(r0, r1), p01_hi = _mm512_unpackhi_epi16(r0, r1); \
                const __m512i p23_lo = _mm512_unpacklo_epi16(r2, r3), p23_hi = _mm512_unpackhi_epi16(r2, r3); \
\
                __m512i lo_l = _mm512_add_epi32(_mm512_madd_epi16(p01_lo, f01_lo_v), _mm512_madd_epi16(p23_lo, f23_lo_v)); \
                __m512i lo_h = _mm512_add_epi32(_mm512_madd_epi16(p01_hi, f01_lo_v), _mm512_madd_epi16(p23_hi, f23_lo_v)); \
                lo_l = _mm512_sra_epi32(_mm512_add_epi32(lo_l, add_vp_lo), shift_vp); \
                lo_h = _mm512_sra_epi32(_mm512_add_epi32(lo_h, add_vp_lo), shift_vp); \
                _mm512_mask_storeu_epi16(tmplo + j, M, _mm512_packs_epi32(lo_l, lo_h)); \
\
                __m512i hi_l = _mm512_add_epi32(_mm512_madd_epi16(p01_lo, f01_hi_v), _mm512_madd_epi16(p23_lo, f23_hi_v)); \
                __m512i hi_h = _mm512_add_epi32(_mm512_madd_epi16(p01_hi, f01_hi_v), _mm512_madd_epi16(p23_hi, f23_hi_v)); \
                hi_l = _mm512_sra_epi32(_mm512_add_epi32(hi_l, add_vp_hi), shift_vp); \
                hi_h = _mm512_sra_epi32(_mm512_add_epi32(hi_h, add_vp_hi), shift_vp); \
                _mm512_mask_storeu_epi16(tmphi + j, M, _mm512_packs_epi32(hi_l, hi_h)); \
\
}
        {
            const uint16_t *row0 = src + (size_t)ind_y[0][i] * src_stride;
            const uint16_t *row1 = src + (size_t)ind_y[1][i] * src_stride;
            const uint16_t *row2 = src + (size_t)ind_y[2][i] * src_stride;
            const uint16_t *row3 = src + (size_t)ind_y[3][i] * src_stride;
            const int bias16 = buf->bpc == 16;
            const __m512i bias = _mm512_set1_epi16((int16_t)0x8000);
            const int64_t lo_corr = (int64_t)dwt2_db2_coeffs_lo_sum * ((bias16 ? 32768 : 0) - add_shift_VP);
            const __m512i add_vp_lo = _mm512_set1_epi32((int32_t)(uint32_t)(int64_t)(add_shift_VP + lo_corr));
            const __m512i add_vp_hi = _mm512_set1_epi32(add_shift_VP);
            const __m128i shift_vp = _mm_cvtsi32_si128(shift_VP);
            const int pf = i + 1 < (h + 1) / 2;
            const uint16_t *pf2 = pf ? src + (size_t)ind_y[2][i + 1] * src_stride : row2;
            const uint16_t *pf3 = pf ? src + (size_t)ind_y[3][i + 1] * src_stride : row3;
            const __mmask32 vfull = (__mmask32)0xFFFFFFFFu;
#define DWT16_VLOOP(B16) \
            { \
                int j = col_in0; \
                for (; j + 32 <= col_in1; j += 32) \
                    DWT16_VBLOCK(vfull, B16) \
                if (j < col_in1) { \
                    const __mmask32 m = dwt2_16_avail_mask(col_in1 - j); \
                    DWT16_VBLOCK(m, B16) \
                } \
            }
            if (bias16)
                DWT16_VLOOP(1)
            else
                DWT16_VLOOP(0)
#undef DWT16_VLOOP
#undef DWT16_VBLOCK

        }

        /* Horizontal pass (lo and hi). */
        for (int j = 0; j < 1; ++j) {
            int j0 = ind_x[0][j];
            int j1 = ind_x[1][j];
            int j2 = ind_x[2][j];
            int j3 = ind_x[3][j];

            int16_t s0 = tmplo[j0];
            int16_t s1 = tmplo[j1];
            int16_t s2 = tmplo[j2];
            int16_t s3 = tmplo[j3];

            accum = 0;
            accum += (int32_t)filter_lo[0] * s0;
            accum += (int32_t)filter_lo[1] * s1;
            accum += (int32_t)filter_lo[2] * s2;
            accum += (int32_t)filter_lo[3] * s3;
            adm_dwt_ll_store(dst, i, dst_stride, j, (accum + add_shift_HP) >> shift_HP);

            accum = 0;
            accum += (int32_t)filter_hi[0] * s0;
            accum += (int32_t)filter_hi[1] * s1;
            accum += (int32_t)filter_hi[2] * s2;
            accum += (int32_t)filter_hi[3] * s3;
            dst->band_v[hvd_row * dst_stride + j] = (accum + add_shift_HP) >> shift_HP;

            s0 = tmphi[j0];
            s1 = tmphi[j1];
            s2 = tmphi[j2];
            s3 = tmphi[j3];

            accum = 0;
            accum += (int32_t)filter_lo[0] * s0;
            accum += (int32_t)filter_lo[1] * s1;
            accum += (int32_t)filter_lo[2] * s2;
            accum += (int32_t)filter_lo[3] * s3;
            dst->band_h[hvd_row * dst_stride + j] = (accum + add_shift_HP) >> shift_HP;

            accum = 0;
            accum += (int32_t)filter_hi[0] * s0;
            accum += (int32_t)filter_hi[1] * s1;
            accum += (int32_t)filter_hi[2] * s2;
            accum += (int32_t)filter_hi[3] * s3;
            dst->band_d[hvd_row * dst_stride + j] = (accum + add_shift_HP) >> shift_HP;
        }

        int j = 1;
        for (; j + 32 <= j_vec_end; j += 32) {
            int j0 = ind_x[0][j];
            int j2 = ind_x[2][j];
            int j16 = ind_x[0][j + 16];
            int j18 = ind_x[2][j + 16];

            __m512i s0 = _mm512_loadu_si512((__m512i*)(tmplo + j0));
            __m512i s2 = _mm512_loadu_si512((__m512i*)(tmplo + j2));
            __m512i s0_32 = _mm512_loadu_si512((__m512i*)(tmplo + j16));
            __m512i s2_32 = _mm512_loadu_si512((__m512i*)(tmplo + j18));

            accum0_lo = _mm512_setzero_si512();
            accum0_hi = _mm512_setzero_si512();

            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s0, f01_lo));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s0_32, f01_lo));
            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s2, f23_lo));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s2_32, f23_lo));

            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_set1_epi32(add_shift_HP));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_set1_epi32(add_shift_HP));
            accum0_lo = _mm512_srai_epi32(accum0_lo, shift_HP);
            accum0_hi = _mm512_srai_epi32(accum0_hi, shift_HP);

            _mm512_storeu_si512((__m512i*)(dst_a32_row + j), accum0_lo);
            _mm512_storeu_si512((__m512i*)(dst_a32_row + j + 16), accum0_hi);

            accum0_lo = _mm512_setzero_si512();
            accum0_hi = _mm512_setzero_si512();

            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s0, f01_hi));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s0_32, f01_hi));
            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s2, f23_hi));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s2_32, f23_hi));

            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_set1_epi32(add_shift_HP));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_set1_epi32(add_shift_HP));
            accum0_lo = _mm512_srai_epi32(accum0_lo, shift_HP);
            accum0_hi = _mm512_srai_epi32(accum0_hi, shift_HP);
            accum0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(accum0_lo)), _mm512_cvtepi32_epi16(accum0_hi), 1);
            _mm512_storeu_si512((__m512i*)(dst_v_row + j), accum0);

            s0 = _mm512_loadu_si512((__m512i*)(tmphi + j0));
            s2 = _mm512_loadu_si512((__m512i*)(tmphi + j2));
            s0_32 = _mm512_loadu_si512((__m512i*)(tmphi + j16)); // PV
            s2_32 = _mm512_loadu_si512((__m512i*)(tmphi + j18));

            accum0_lo = _mm512_setzero_si512();
            accum0_hi = _mm512_setzero_si512();

            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s0, f01_lo));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s0_32, f01_lo));
            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s2, f23_lo));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s2_32, f23_lo));

            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_set1_epi32(add_shift_HP));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_set1_epi32(add_shift_HP));
            accum0_lo = _mm512_srai_epi32(accum0_lo, shift_HP);
            accum0_hi = _mm512_srai_epi32(accum0_hi, shift_HP);
            accum0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(accum0_lo)), _mm512_cvtepi32_epi16(accum0_hi), 1);
            _mm512_storeu_si512((__m512i*)(dst_h_row + j), accum0);

            accum0_lo = _mm512_setzero_si512();
            accum0_hi = _mm512_setzero_si512();

            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s0, f01_hi));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s0_32, f01_hi));
            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_madd_epi16(s2, f23_hi));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_madd_epi16(s2_32, f23_hi));

            accum0_lo = _mm512_add_epi32(accum0_lo, _mm512_set1_epi32(add_shift_HP));
            accum0_hi = _mm512_add_epi32(accum0_hi, _mm512_set1_epi32(add_shift_HP));
            accum0_lo = _mm512_srai_epi32(accum0_lo, shift_HP);
            accum0_hi = _mm512_srai_epi32(accum0_hi, shift_HP);
            accum0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(accum0_lo)), _mm512_cvtepi32_epi16(accum0_hi), 1);
            _mm512_storeu_si512((__m512i*)(dst_d_row + j), accum0);
        }

        if (j < j_vec_end) {
            const int rem = j_vec_end - j;
            const __mmask32 store_mask = dwt2_16_avail_mask(rem);
            const int o0 = 2 * j - 1, o2 = 2 * j + 1;
            const int o16 = 2 * (j + 16) - 1, o18 = 2 * (j + 16) + 1;
            const __m512i f01_lo_m = f01_lo, f23_lo_m = f23_lo;
            const __m512i f01_hi_m = f01_hi, f23_hi_m = f23_hi;

            const int16_t *const tmps[2] = { tmplo, tmphi };
            __m512i vs0[2], vs2[2], vs0_32[2], vs2_32[2];
            for (int t = 0; t < 2; t++) {
                vs0[t]    = _mm512_maskz_loadu_epi16(dwt2_16_avail_mask(w - o0),  tmps[t] + o0);
                vs2[t]    = _mm512_maskz_loadu_epi16(dwt2_16_avail_mask(w - o2),  tmps[t] + o2);
                vs0_32[t] = _mm512_maskz_loadu_epi16(dwt2_16_avail_mask(w - o16), tmps[t] + o16);
                vs2_32[t] = _mm512_maskz_loadu_epi16(dwt2_16_avail_mask(w - o18), tmps[t] + o18);
            }

            dwt2_16_hp_masked_store32(dst_a32_row + j, store_mask,
                                      vs0[0], vs2[0], vs0_32[0], vs2_32[0],
                                      f01_lo_m, f23_lo_m, add_shift_HP, shift_HP);
            dwt2_16_hp_masked_store(dst_v_row + j, store_mask,
                                    vs0[0], vs2[0], vs0_32[0], vs2_32[0],
                                    f01_hi_m, f23_hi_m, add_shift_HP, shift_HP);
            dwt2_16_hp_masked_store(dst_h_row + j, store_mask,
                                    vs0[1], vs2[1], vs0_32[1], vs2_32[1],
                                    f01_lo_m, f23_lo_m, add_shift_HP, shift_HP);
            dwt2_16_hp_masked_store(dst_d_row + j, store_mask,
                                    vs0[1], vs2[1], vs0_32[1], vs2_32[1],
                                    f01_hi_m, f23_hi_m, add_shift_HP, shift_HP);
            j = j_vec_end;
        }

        for (; j < w_half; ++j) {
            int j0 = ind_x[0][j];
            int j1 = ind_x[1][j];
            int j2 = ind_x[2][j];
            int j3 = ind_x[3][j];

            int16_t s0 = tmplo[j0];
            int16_t s1 = tmplo[j1];
            int16_t s2 = tmplo[j2];
            int16_t s3 = tmplo[j3];

            accum = 0;
            accum += (int32_t)filter_lo[0] * s0;
            accum += (int32_t)filter_lo[1] * s1;
            accum += (int32_t)filter_lo[2] * s2;
            accum += (int32_t)filter_lo[3] * s3;
            adm_dwt_ll_store(dst, i, dst_stride, j, (accum + add_shift_HP) >> shift_HP);

            accum = 0;
            accum += (int32_t)filter_hi[0] * s0;
            accum += (int32_t)filter_hi[1] * s1;
            accum += (int32_t)filter_hi[2] * s2;
            accum += (int32_t)filter_hi[3] * s3;
            dst->band_v[hvd_row * dst_stride + j] = (accum + add_shift_HP) >> shift_HP;

            s0 = tmphi[j0];
            s1 = tmphi[j1];
            s2 = tmphi[j2];
            s3 = tmphi[j3];

            accum = 0;
            accum += (int32_t)filter_lo[0] * s0;
            accum += (int32_t)filter_lo[1] * s1;
            accum += (int32_t)filter_lo[2] * s2;
            accum += (int32_t)filter_lo[3] * s3;
            dst->band_h[hvd_row * dst_stride + j] = (accum + add_shift_HP) >> shift_HP;

            accum = 0;
            accum += (int32_t)filter_hi[0] * s0;
            accum += (int32_t)filter_hi[1] * s1;
            accum += (int32_t)filter_hi[2] * s2;
            accum += (int32_t)filter_hi[3] * s3;
            dst->band_d[hvd_row * dst_stride + j] = (accum + add_shift_HP) >> shift_HP;
        }

}

void adm_dwt2_8_avx512_row(const void *src_void, const adm_dwt_band_t *dst,
                     AdmBuffer *buf, int w, int h, int src_stride,
                     int dst_stride, int i, int hvd_row,
        int col_in0, int col_in1)
{
    const uint8_t *src = src_void;
    const int16_t *filter_lo = dwt2_db2_coeffs_lo;
    const int16_t *filter_hi = dwt2_db2_coeffs_hi;

    const int16_t shift_HP = 16;
    const int32_t add_shift_HP = 32768;
    int **ind_y = buf->ind_y;
    int **ind_x = buf->ind_x;

    int16_t *tmplo = (int16_t *)buf->tmp_ref;
    int16_t *tmphi = tmplo + w;
    int32_t accum;
    int32_t *const dst_a32_row = dst->band_a32 + i * dst_stride;
    int16_t *const dst_v_row = dst->band_v + hvd_row * dst_stride;
    int16_t *const dst_h_row = dst->band_h + hvd_row * dst_stride;
    int16_t *const dst_d_row = dst->band_d + hvd_row * dst_stride;

    const __m512i vp_lo_const = _mm512_set1_epi32(128 - 5931776);
    __m512i fl0 =
        _mm512_broadcastd_epi32(_mm_loadu_si128((__m128i *)filter_lo));
    __m512i fl1 =
        _mm512_broadcastd_epi32(_mm_loadu_si128((__m128i *)(filter_lo + 2)));
    __m512i fh0 =
        _mm512_broadcastd_epi32(_mm_loadu_si128((__m128i *)filter_hi));
    __m512i fh1 =
        _mm512_broadcastd_epi32(_mm_loadu_si128((__m128i *)(filter_hi + 2)));
    __m512i add_shift_VP_vex = _mm512_set1_epi32(128);
    __m512i add_shift_HP_vex = _mm512_set1_epi32(32768);
    const __m512i hp_idx = _mm512_set_epi16(
        63,61,59,57,55,53,51,49,47,45,43,41,39,37,35,33,
        31,29,27,25,23,21,19,17,15,13,11,9,7,5,3,1);

    const int hw = (w + 1) / 2;
    const int j_vec_end = hw - 2 > 1 ? hw - 2 : 1;

#define DWT8_VBLOCK(M) { \
        _mm_prefetch((const char *)(pf2 + j), _MM_HINT_T0); \
        _mm_prefetch((const char *)(pf3 + j), _MM_HINT_T0); \
        __m512i accum_mu2_lo, accum_mu2_hi, accum_mu1_lo, accum_mu1_hi; \
        accum_mu2_lo = accum_mu2_hi = accum_mu1_lo = accum_mu1_hi = \
            _mm512_setzero_si512(); \
        __m512i s0, s1, s2, s3; \
\
        s0 = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8( \
            M, src + (ind_y[0][i] * src_stride) + j)); \
        s1 = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8( \
            M, src + (ind_y[1][i] * src_stride) + j)); \
        s2 = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8( \
            M, src + (ind_y[2][i] * src_stride) + j)); \
        s3 = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8( \
            M, src + (ind_y[3][i] * src_stride) + j)); \
\
        __m512i s0lo = _mm512_unpacklo_epi16(s0, s1); \
        __m512i s0hi = _mm512_unpackhi_epi16(s0, s1); \
\
        accum_mu2_lo = \
            _mm512_add_epi32(accum_mu2_lo, _mm512_madd_epi16(s0lo, fl0)); \
        accum_mu2_hi = \
            _mm512_add_epi32(accum_mu2_hi, _mm512_madd_epi16(s0hi, fl0)); \
\
        __m512i s1lo = _mm512_unpacklo_epi16(s2, s3); \
        __m512i s1hi = _mm512_unpackhi_epi16(s2, s3); \
\
        accum_mu2_lo = \
            _mm512_add_epi32(accum_mu2_lo, _mm512_madd_epi16(s1lo, fl1)); \
        accum_mu2_hi = \
            _mm512_add_epi32(accum_mu2_hi, _mm512_madd_epi16(s1hi, fl1)); \
\
        /* the lo-sum offset and the rounding constant are folded together, \
         * and the result fits int16 so an arithmetic shift plus a signed \
         * saturating pack replaces the blend and the unsigned pack */ \
        accum_mu2_lo = _mm512_add_epi32(accum_mu2_lo, vp_lo_const); \
        accum_mu2_hi = _mm512_add_epi32(accum_mu2_hi, vp_lo_const); \
        accum_mu2_lo = _mm512_srai_epi32(accum_mu2_lo, 0x08); \
        accum_mu2_hi = _mm512_srai_epi32(accum_mu2_hi, 0x08); \
        accum_mu2_hi = _mm512_packs_epi32(accum_mu2_lo, accum_mu2_hi); \
\
        _mm512_mask_storeu_epi16(tmplo + j, M, accum_mu2_hi); \
\
        accum_mu1_lo = \
            _mm512_add_epi32(accum_mu1_lo, _mm512_madd_epi16(s0lo, fh0)); \
        accum_mu1_hi = \
            _mm512_add_epi32(accum_mu1_hi, _mm512_madd_epi16(s0hi, fh0)); \
        accum_mu1_lo = \
            _mm512_add_epi32(accum_mu1_lo, _mm512_madd_epi16(s1lo, fh1)); \
        accum_mu1_hi = \
            _mm512_add_epi32(accum_mu1_hi, _mm512_madd_epi16(s1hi, fh1)); \
\
        accum_mu1_lo = _mm512_add_epi32(accum_mu1_lo, add_shift_VP_vex); \
        accum_mu1_hi = _mm512_add_epi32(accum_mu1_hi, add_shift_VP_vex); \
        accum_mu1_lo = _mm512_srai_epi32(accum_mu1_lo, 0x08); \
        accum_mu1_hi = _mm512_srai_epi32(accum_mu1_hi, 0x08); \
        accum_mu1_hi = _mm512_packs_epi32(accum_mu1_lo, accum_mu1_hi); \
        _mm512_mask_storeu_epi16(tmphi + j, M, accum_mu1_hi); \
\
}
#define DWT8_HBLOCK(M) { \
        { \
            __m512i accum_mu2_lo, accum_mu2_hi, accum_mu1_lo, accum_mu1_hi; \
            accum_mu2_lo = accum_mu2_hi = accum_mu1_lo = accum_mu1_hi = \
                _mm512_setzero_si512(); \
\
            __m512i s00, s22, s33, s44; \
\
            s00 = _mm512_loadu_si512((__m512i *)(tmplo + ind_x[0][j])); \
            s22 = _mm512_loadu_si512((__m512i *)(tmplo + ind_x[2][j])); \
            s33 = _mm512_loadu_si512((__m512i *)(tmplo + 32 + ind_x[0][j])); \
            s44 = _mm512_loadu_si512((__m512i *)(tmplo + 32 + ind_x[2][j])); \
\
            accum_mu2_lo = \
                _mm512_add_epi32(accum_mu2_lo, _mm512_madd_epi16(s00, fl0)); \
            accum_mu2_hi = \
                _mm512_add_epi32(accum_mu2_hi, _mm512_madd_epi16(s33, fl0)); \
            accum_mu2_lo = \
                _mm512_add_epi32(accum_mu2_lo, _mm512_madd_epi16(s22, fl1)); \
            accum_mu2_hi = \
                _mm512_add_epi32(accum_mu2_hi, _mm512_madd_epi16(s44, fl1)); \
\
            accum_mu2_lo = _mm512_add_epi32(accum_mu2_lo, add_shift_HP_vex); \
            accum_mu2_hi = _mm512_add_epi32(accum_mu2_hi, add_shift_HP_vex); \
            accum_mu2_hi = _mm512_permutex2var_epi16(accum_mu2_lo, hp_idx, accum_mu2_hi); \
            _mm512_mask_storeu_epi32(dst_a32_row + j, (__mmask16)(M), \
                                     _mm512_cvtepi16_epi32(_mm512_castsi512_si256(accum_mu2_hi))); \
            _mm512_mask_storeu_epi32(dst_a32_row + j + 16, (__mmask16)((M) >> 16), \
                                     _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(accum_mu2_hi, 1))); \
\
            accum_mu1_lo = \
                _mm512_add_epi32(accum_mu1_lo, _mm512_madd_epi16(s00, fh0)); \
            accum_mu1_hi = \
                _mm512_add_epi32(accum_mu1_hi, _mm512_madd_epi16(s33, fh0)); \
            accum_mu1_lo = \
                _mm512_add_epi32(accum_mu1_lo, _mm512_madd_epi16(s22, fh1)); \
            accum_mu1_hi = \
                _mm512_add_epi32(accum_mu1_hi, _mm512_madd_epi16(s44, fh1)); \
\
            accum_mu1_lo = _mm512_add_epi32(accum_mu1_lo, add_shift_HP_vex); \
            accum_mu1_hi = _mm512_add_epi32(accum_mu1_hi, add_shift_HP_vex); \
            accum_mu1_hi = _mm512_permutex2var_epi16(accum_mu1_lo, hp_idx, accum_mu1_hi); \
            _mm512_mask_storeu_epi16(dst_v_row + j, M, accum_mu1_hi); \
        } \
\
        { \
            __m512i accum_mu2_lo, accum_mu2_hi, accum_mu1_lo, accum_mu1_hi; \
            accum_mu2_lo = accum_mu2_hi = accum_mu1_lo = accum_mu1_hi = \
                _mm512_setzero_si512(); \
\
            __m512i s00, s22, s33, s44; \
\
            __m512i add_shift_HP_vex = _mm512_set1_epi32(32768); \
\
            s00 = _mm512_loadu_si512((__m512i *)(tmphi + ind_x[0][j])); \
            s22 = _mm512_loadu_si512((__m512i *)(tmphi + ind_x[2][j])); \
            s33 = _mm512_loadu_si512((__m512i *)(tmphi + 32 + ind_x[0][j])); \
            s44 = _mm512_loadu_si512((__m512i *)(tmphi + 32 + ind_x[2][j])); \
\
            accum_mu2_lo = \
                _mm512_add_epi32(accum_mu2_lo, _mm512_madd_epi16(s00, fl0)); \
            accum_mu2_hi = \
                _mm512_add_epi32(accum_mu2_hi, _mm512_madd_epi16(s33, fl0)); \
            accum_mu2_lo = \
                _mm512_add_epi32(accum_mu2_lo, _mm512_madd_epi16(s22, fl1)); \
            accum_mu2_hi = \
                _mm512_add_epi32(accum_mu2_hi, _mm512_madd_epi16(s44, fl1)); \
\
            accum_mu2_lo = _mm512_add_epi32(accum_mu2_lo, add_shift_HP_vex); \
            accum_mu2_hi = _mm512_add_epi32(accum_mu2_hi, add_shift_HP_vex); \
            accum_mu2_hi = _mm512_permutex2var_epi16(accum_mu2_lo, hp_idx, accum_mu2_hi); \
            _mm512_mask_storeu_epi16(dst_h_row + j, M, accum_mu2_hi); \
\
            accum_mu1_lo = \
                _mm512_add_epi32(accum_mu1_lo, _mm512_madd_epi16(s00, fh0)); \
            accum_mu1_hi = \
                _mm512_add_epi32(accum_mu1_hi, _mm512_madd_epi16(s33, fh0)); \
            accum_mu1_lo = \
                _mm512_add_epi32(accum_mu1_lo, _mm512_madd_epi16(s22, fh1)); \
            accum_mu1_hi = \
                _mm512_add_epi32(accum_mu1_hi, _mm512_madd_epi16(s44, fh1)); \
\
            accum_mu1_lo = _mm512_add_epi32(accum_mu1_lo, add_shift_HP_vex); \
            accum_mu1_hi = _mm512_add_epi32(accum_mu1_hi, add_shift_HP_vex); \
            accum_mu1_hi = _mm512_permutex2var_epi16(accum_mu1_lo, hp_idx, accum_mu1_hi); \
            _mm512_mask_storeu_epi16(dst_d_row + j, M, accum_mu1_hi); \
        } \
\
}
    /* Vertical pass. */
    const int pf = i + 1 < (h + 1) / 2;
    const uint8_t *pf2 = pf ? src + (size_t)ind_y[2][i + 1] * src_stride : src;
    const uint8_t *pf3 = pf ? src + (size_t)ind_y[3][i + 1] * src_stride : src;
    {
        const __mmask32 vfull = (__mmask32)0xFFFFFFFFu;
        int j = col_in0;
        for (; j + 32 <= col_in1; j += 32)
            DWT8_VBLOCK(vfull)
        if (j < col_in1) {
            const __mmask32 vm = (__mmask32)((1u << (col_in1 - j)) - 1);
            DWT8_VBLOCK(vm)
        }
    }
#undef DWT8_VBLOCK

    int j0 = ind_x[0][0];
    int j1 = ind_x[1][0];
    int j2 = ind_x[2][0];
    int j3 = ind_x[3][0];

    int16_t s0 = tmplo[j0];
    int16_t s1 = tmplo[j1];
    int16_t s2 = tmplo[j2];
    int16_t s3 = tmplo[j3];

    accum = 0;
    accum += (int32_t)filter_lo[0] * s0;
    accum += (int32_t)filter_lo[1] * s1;
    accum += (int32_t)filter_lo[2] * s2;
    accum += (int32_t)filter_lo[3] * s3;
    adm_dwt_ll_store(dst, i, dst_stride, 0, (accum + add_shift_HP) >> shift_HP);

    accum = 0;
    accum += (int32_t)filter_hi[0] * s0;
    accum += (int32_t)filter_hi[1] * s1;
    accum += (int32_t)filter_hi[2] * s2;
    accum += (int32_t)filter_hi[3] * s3;
    dst->band_v[hvd_row * dst_stride] = (accum + add_shift_HP) >> shift_HP;

    s0 = tmphi[j0];
    s1 = tmphi[j1];
    s2 = tmphi[j2];
    s3 = tmphi[j3];

    accum = 0;
    accum += (int32_t)filter_lo[0] * s0;
    accum += (int32_t)filter_lo[1] * s1;
    accum += (int32_t)filter_lo[2] * s2;
    accum += (int32_t)filter_lo[3] * s3;
    dst->band_h[hvd_row * dst_stride] = (accum + add_shift_HP) >> shift_HP;

    accum = 0;
    accum += (int32_t)filter_hi[0] * s0;
    accum += (int32_t)filter_hi[1] * s1;
    accum += (int32_t)filter_hi[2] * s2;
    accum += (int32_t)filter_hi[3] * s3;
    dst->band_d[hvd_row * dst_stride] = (accum + add_shift_HP) >> shift_HP;

    {
        const __mmask32 hfull = (__mmask32)0xFFFFFFFFu;
        int j = 1;
        for (; j + 32 <= j_vec_end; j += 32)
            DWT8_HBLOCK(hfull)
        if (j < j_vec_end) {
            const __mmask32 hm = (__mmask32)((1u << (j_vec_end - j)) - 1);
            DWT8_HBLOCK(hm)
        }
    }
#undef DWT8_HBLOCK

    for (int j = j_vec_end; j < hw; ++j) {
        int j0 = ind_x[0][j];
        int j1 = ind_x[1][j];
        int j2 = ind_x[2][j];
        int j3 = ind_x[3][j];

        int16_t s0 = tmplo[j0];
        int16_t s1 = tmplo[j1];
        int16_t s2 = tmplo[j2];
        int16_t s3 = tmplo[j3];

        accum = 0;
        accum += (int32_t)filter_lo[0] * s0;
        accum += (int32_t)filter_lo[1] * s1;
        accum += (int32_t)filter_lo[2] * s2;
        accum += (int32_t)filter_lo[3] * s3;

        adm_dwt_ll_store(dst, i, dst_stride, j, (accum + add_shift_HP) >> shift_HP);

        accum = 0;
        accum += (int32_t)filter_hi[0] * s0;
        accum += (int32_t)filter_hi[1] * s1;
        accum += (int32_t)filter_hi[2] * s2;
        accum += (int32_t)filter_hi[3] * s3;

        dst->band_v[hvd_row * dst_stride + j] = (accum + add_shift_HP) >> shift_HP;

        s0 = tmphi[j0];
        s1 = tmphi[j1];
        s2 = tmphi[j2];
        s3 = tmphi[j3];

        accum = 0;
        accum += (int32_t)filter_lo[0] * s0;
        accum += (int32_t)filter_lo[1] * s1;
        accum += (int32_t)filter_lo[2] * s2;
        accum += (int32_t)filter_lo[3] * s3;
        dst->band_h[hvd_row * dst_stride + j] = (accum + add_shift_HP) >> shift_HP;

        accum = 0;
        accum += (int32_t)filter_hi[0] * s0;
        accum += (int32_t)filter_hi[1] * s1;
        accum += (int32_t)filter_hi[2] * s2;
        accum += (int32_t)filter_hi[3] * s3;
        dst->band_d[hvd_row * dst_stride + j] = (accum + add_shift_HP) >> shift_HP;
    }

}

void adm_csf_den_scale_avx512_row(const adm_dwt_band_t *src, int row, int left, int right, int src_stride, uint64_t out[3])
{
    const int16_t *src_h = src->band_h + row * src_stride;
    const int16_t *src_v = src->band_v + row * src_stride;
    const int16_t *src_d = src->band_d + row * src_stride;
    int right_mod_16 = right - ((right - left) % 16);

    uint64_t accum_inner_h = 0;
    uint64_t accum_inner_v = 0;
    uint64_t accum_inner_d = 0;
    __m512i accum_inner_h_lo, accum_inner_h_hi, accum_inner_v_lo, accum_inner_v_hi, accum_inner_d_lo, accum_inner_d_hi;
    accum_inner_h_lo = accum_inner_h_hi = accum_inner_v_lo = accum_inner_v_hi = accum_inner_d_lo = accum_inner_d_hi = _mm512_setzero_si512();

    for (int j = left; j < right_mod_16; j += 16) {
        __m512i h = _mm512_cvtepu16_epi32(_mm256_abs_epi16(_mm256_loadu_si256((__m256i*)(src_h + j))));
        __m512i v = _mm512_cvtepu16_epi32(_mm256_abs_epi16(_mm256_loadu_si256((__m256i*)(src_v + j))));
        __m512i d = _mm512_cvtepu16_epi32(_mm256_abs_epi16(_mm256_loadu_si256((__m256i*)(src_d + j))));

        __m512i h_sq = _mm512_mullo_epi32(h, h);
        __m512i h_cu_lo = _mm512_mul_epu32(h_sq, h);
        __m512i h_cu_hi = _mm512_mul_epu32(_mm512_srli_epi64(h_sq, 32), _mm512_srli_epi64(h, 32));
        accum_inner_h_lo = _mm512_add_epi64(accum_inner_h_lo, h_cu_lo);
        accum_inner_h_hi = _mm512_add_epi64(accum_inner_h_hi, h_cu_hi);

        __m512i v_sq = _mm512_mullo_epi32(v, v);
        __m512i v_cu_lo = _mm512_mul_epu32(v_sq, v);
        __m512i v_cu_hi = _mm512_mul_epu32(_mm512_srli_epi64(v_sq, 32), _mm512_srli_epi64(v, 32));
        accum_inner_v_lo = _mm512_add_epi64(accum_inner_v_lo, v_cu_lo);
        accum_inner_v_hi = _mm512_add_epi64(accum_inner_v_hi, v_cu_hi);

        __m512i d_sq = _mm512_mullo_epi32(d, d);
        __m512i d_cu_lo = _mm512_mul_epu32(d_sq, d);
        __m512i d_cu_hi = _mm512_mul_epu32(_mm512_srli_epi64(d_sq, 32), _mm512_srli_epi64(d, 32));
        accum_inner_d_lo = _mm512_add_epi64(accum_inner_d_lo, d_cu_lo);
        accum_inner_d_hi = _mm512_add_epi64(accum_inner_d_hi, d_cu_hi);
    }

    accum_inner_h_lo = _mm512_add_epi64(accum_inner_h_lo, accum_inner_h_hi);
    __m256i h_r4 = _mm256_add_epi64(_mm512_castsi512_si256(accum_inner_h_lo), _mm512_extracti64x4_epi64(accum_inner_h_lo, 1));
    __m128i h_r2 = _mm_add_epi64(_mm256_castsi256_si128(h_r4), _mm256_extracti64x2_epi64(h_r4, 1));
    uint64_t h_r1 = mm_hadd_epi64(h_r2);

    accum_inner_v_lo = _mm512_add_epi64(accum_inner_v_lo, accum_inner_v_hi);
    __m256i v_r4 = _mm256_add_epi64(_mm512_castsi512_si256(accum_inner_v_lo), _mm512_extracti64x4_epi64(accum_inner_v_lo, 1));
    __m128i v_r2 = _mm_add_epi64(_mm256_castsi256_si128(v_r4), _mm256_extracti64x2_epi64(v_r4, 1));
    uint64_t v_r1 = mm_hadd_epi64(v_r2);

    accum_inner_d_lo = _mm512_add_epi64(accum_inner_d_lo, accum_inner_d_hi);
    __m256i d_r4 = _mm256_add_epi64(_mm512_castsi512_si256(accum_inner_d_lo), _mm512_extracti64x4_epi64(accum_inner_d_lo, 1));
    __m128i d_r2 = _mm_add_epi64(_mm256_castsi256_si128(d_r4), _mm256_extracti64x2_epi64(d_r4, 1));
    uint64_t d_r1 = mm_hadd_epi64(d_r2);

    for (int j = right_mod_16; j < right; ++j) {
        uint16_t h = (uint16_t)abs(src_h[j]);
        uint16_t v = (uint16_t)abs(src_v[j]);
        uint16_t d = (uint16_t)abs(src_d[j]);

        uint64_t val = ((uint64_t)h * h) * h;
        accum_inner_h += val;
        val = ((uint64_t)v * v) * v;
        accum_inner_v += val;
        val = ((uint64_t)d * d) * d;
        accum_inner_d += val;
    }

    out[0] = accum_inner_h + h_r1;
    out[1] = accum_inner_v + v_r1;
    out[2] = accum_inner_d + d_r1;
}

void adm_csf_den_s123_avx512_row(const i4_adm_dwt_band_t *src, int scale, int row, int left, int right, int src_stride,
        uint32_t shift_cub, uint64_t out[3])
{
    const int32_t *src_h = src->band_h + row * src_stride;
    const int32_t *src_v = src->band_v + row * src_stride;
    const int32_t *src_d = src->band_d + row * src_stride;
    const uint32_t add_shift_cub = 1u << (shift_cub - 1);
    const uint32_t shift_sq[3] = { 31, 30, 31 };
    const uint32_t add_shift_sq[3] =
        { 1u << shift_sq[0], 1u << shift_sq[1], 1u << shift_sq[2] };
    int right_mod_8 = right - ((right - left) % 8);

    uint64_t accum_inner_h = 0;
    uint64_t accum_inner_v = 0;
    uint64_t accum_inner_d = 0;
    __m512i accum_inner_h_512, accum_inner_v_512, accum_inner_d_512;
    accum_inner_h_512 = accum_inner_v_512 = accum_inner_d_512 = _mm512_setzero_si512();
    for (int j = left; j < right_mod_8; j+=8)
    {
        __m512i h = _mm512_cvtepu32_epi64(_mm256_abs_epi32(_mm256_loadu_si256((__m256i*)(src_h + j))));
        __m512i v = _mm512_cvtepu32_epi64(_mm256_abs_epi32(_mm256_loadu_si256((__m256i*)(src_v + j))));
        __m512i d = _mm512_cvtepu32_epi64(_mm256_abs_epi32(_mm256_loadu_si256((__m256i*)(src_d + j))));

        __m512i h_sq = _mm512_add_epi64(_mm512_mul_epu32(h, h), _mm512_set1_epi64(add_shift_sq[scale - 1]));
        h_sq = _mm512_srli_epi64(h_sq, shift_sq[scale - 1]);
        __m512i h_cu = _mm512_add_epi64(_mm512_mullo_epi64(h_sq, h), _mm512_set1_epi64(add_shift_cub));
        h_cu = _mm512_srli_epi64(h_cu, shift_cub);
        accum_inner_h_512 = _mm512_add_epi64(accum_inner_h_512, h_cu);

        __m512i v_sq = _mm512_add_epi64(_mm512_mul_epu32(v, v), _mm512_set1_epi64(add_shift_sq[scale - 1]));
        v_sq = _mm512_srli_epi64(v_sq, shift_sq[scale - 1]);
        __m512i v_cu = _mm512_add_epi64(_mm512_mullo_epi64(v_sq, v), _mm512_set1_epi64(add_shift_cub));
        v_cu = _mm512_srli_epi64(v_cu, shift_cub);
        accum_inner_v_512 = _mm512_add_epi64(accum_inner_v_512, v_cu);

        __m512i d_sq = _mm512_add_epi64(_mm512_mul_epu32(d, d), _mm512_set1_epi64(add_shift_sq[scale - 1]));
        d_sq = _mm512_srli_epi64(d_sq, shift_sq[scale - 1]);
        __m512i d_cu = _mm512_add_epi64(_mm512_mullo_epi64(d_sq, d), _mm512_set1_epi64(add_shift_cub));
        d_cu = _mm512_srli_epi64(d_cu, shift_cub);
        accum_inner_d_512 = _mm512_add_epi64(accum_inner_d_512, d_cu);
    }
    __m256i h_r4 = _mm256_add_epi64(_mm512_castsi512_si256(accum_inner_h_512), _mm512_extracti64x4_epi64(accum_inner_h_512, 1));
    __m128i h_r2 = _mm_add_epi64(_mm256_castsi256_si128(h_r4), _mm256_extracti64x2_epi64(h_r4, 1));
    uint64_t h_r1 = mm_hadd_epi64(h_r2);

    __m256i d_r4 = _mm256_add_epi64(_mm512_castsi512_si256(accum_inner_d_512), _mm512_extracti64x4_epi64(accum_inner_d_512, 1));
    __m128i d_r2 = _mm_add_epi64(_mm256_castsi256_si128(d_r4), _mm256_extracti64x2_epi64(d_r4, 1));
    uint64_t d_r1 = mm_hadd_epi64(d_r2);

    __m256i v_r4 = _mm256_add_epi64(_mm512_castsi512_si256(accum_inner_v_512), _mm512_extracti64x4_epi64(accum_inner_v_512, 1));
    __m128i v_r2 = _mm_add_epi64(_mm256_castsi256_si128(v_r4), _mm256_extracti64x2_epi64(v_r4, 1));
    uint64_t v_r1 = mm_hadd_epi64(v_r2);

    for (int j = right_mod_8; j < right; ++j)
    {
        uint32_t h = (uint32_t)abs(src_h[j]);
        uint32_t v = (uint32_t)abs(src_v[j]);
        uint32_t d = (uint32_t)abs(src_d[j]);

        uint64_t val = ((((((uint64_t)h * h) + add_shift_sq[scale - 1]) >>
            shift_sq[scale - 1]) * h) + add_shift_cub) >> shift_cub;

        accum_inner_h += val;

        val = ((((((uint64_t)v * v) + add_shift_sq[scale - 1]) >>
            shift_sq[scale - 1]) * v) + add_shift_cub) >> shift_cub;
        accum_inner_v += val;

        val = ((((((uint64_t)d * d) + add_shift_sq[scale - 1]) >>
            shift_sq[scale - 1]) * d) + add_shift_cub) >> shift_cub;
        accum_inner_d += val;

    }

    out[0] = accum_inner_h + h_r1;
    out[1] = accum_inner_v + v_r1;
    out[2] = accum_inner_d + d_r1;
}
