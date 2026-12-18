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
#include "feature/x86/adm_avx2.h"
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

// i = 1,..,h-2, j = 1,..,w-2: indices y: i-1,i,i+1, x: j-1,j,j+1

// i = 1,..,h-2, j = 0: indices y: i-1,i,i+1, x: 1,0,1

// i = 1,..,h-2, j = w-1: indices y: i-1,i,i+1, x: w-2,w-1,w-1

// i = 0, j = 0: indices y: 1,0,1, x: 1,0,1  for Fixed-point

// i = 0, j = w-1: indices y: 1,0,1, x: w-2, w-1, w-1

// i = 0, j = 1, ..., w-2: indices y: 1,0,1, x: j-1,j,j+1

// i = h-1, j = 0: indices y: h-2,h-1,h-1, x: 1,0,1

// i = h-1, j = w-1: indices y: h-2,h-1,h-1, x: w-2, w-1, w-1

// i = h-1, j = 1, ..., w-2: indices y: h-2,h-1,h-1, x: j-1,j,j+1

// i = 1,..,h-2, j = 0: indices y: i-1,i,i+1, x: 1,0,1

// i = 1,..,h-2, j = w-1: indices y: i-1,i,i+1, x: w-2,w-1,w-1

#define ADM_CM_ACCUM_ROUND_avx256(x, thr, shift_xsub, x_sq, add_shift_xsq, shift_xsq, val, \
                           add_shift_xcub, shift_xcub, accum_inner_lo, accum_inner_hi) \
{ \
    x = _mm256_sub_epi32(_mm256_abs_epi32(x), _mm256_slli_epi32(thr, shift_xsub)); \
    x = _mm256_max_epi32(x, _mm256_setzero_si256()); \
    __m256i x_sq_lo = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(x, x), _mm256_set1_epi64x(add_shift_xsq)), shift_xsq); \
    __m256i x_sq_hi = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(x, 32)), _mm256_set1_epi64x(add_shift_xsq)), shift_xsq); \
    x_sq_lo = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(x_sq_lo, x), _mm256_set1_epi64x(add_shift_xcub)), shift_xcub); \
    x_sq_hi = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(x_sq_hi, _mm256_srli_epi64(x, 32)), _mm256_set1_epi64x(add_shift_xcub)), shift_xcub); \
    accum_inner_lo = _mm256_add_epi64(accum_inner_lo, x_sq_lo); \
    accum_inner_hi = _mm256_add_epi64(accum_inner_hi, x_sq_hi); \
}

#define I4_ADM_CM_ACCUM_ROUND_avx256(x, thr, shift_xsub, x_sq, add_shift_xsq, shift_xsq, val, \
                           add_shift_xcub, shift_xcub, accum_inner) \
{ \
    __m256i mask_x_ltz = _mm256_cmpgt_epi64(_mm256_setzero_si256(), x); \
    __m256i x_us = _mm256_and_si256(_mm256_mul_epi32(x, _mm256_set1_epi32(-1)), mask_x_ltz); \
    x = _mm256_andnot_si256(mask_x_ltz, x); \
    x = _mm256_or_si256(x, x_us); \
    x = _mm256_sub_epi64(x, _mm256_srli_epi64(thr, shift_xsub)); \
    x = _mm256_and_si256(x, _mm256_cmpgt_epi64(x, _mm256_setzero_si256())); \
    __m256i x_sq = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(x, x), _mm256_set1_epi64x(add_shift_xsq)), shift_xsq); \
    x_sq = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(x_sq, x), _mm256_set1_epi64x(add_shift_xcub)), shift_xcub); \
    accum_inner = _mm256_add_epi64(accum_inner, x_sq); \
}

#define calc_angle(ot_dp, o_mag_sq, t_mag_sq, angle_flag) \
{ \
angle_flag = ((((float)ot_dp / 4096.0) >= 0.0f) && \
                (((float)ot_dp / 4096.0) * ((float)ot_dp / 4096.0) >= \
                    cos_1deg_sq * ((float)o_mag_sq / 4096.0) * ((float)t_mag_sq / 4096.0))); \
} \

void adm_decouple_avx2_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                         double adm_enhn_gain_limit, int32_t* adm_div_lookup)
{
    const float cos_1deg_sq = ADM_COS_1DEG_SQ;

    const adm_dwt_band_t *ref = &buf->ref_dwt2;
    const adm_dwt_band_t *dis = &buf->dis_dwt2;
    const adm_dwt_band_t *r = &buf->decouple_r;
    const adm_dwt_band_t *a = &buf->decouple_a;

    int64_t ot_dp, o_mag_sq, t_mag_sq;
    const int right_end = right - left >= 8 ? right : left;
    const bool gain_is_int = adm_enhn_gain_limit == floor(adm_enhn_gain_limit) && fabs(adm_enhn_gain_limit) <= 65535.0;
    const __m256i gain_i = _mm256_set1_epi32(gain_is_int ? (int32_t) adm_enhn_gain_limit : 0);

    for (int jv = left; jv < right_end; jv += 8) {
            const int j = jv + 8 <= right ? jv : right - 8;
            __m256i oh = _mm256_cvtepi16_epi32(_mm_loadu_si128((__m128i*)(ref->band_h + src_row * stride + j)));
            __m256i ov = _mm256_cvtepi16_epi32(_mm_loadu_si128((__m128i*)(ref->band_v + src_row * stride + j)));
            __m256i od = _mm256_cvtepi16_epi32(_mm_loadu_si128((__m128i*)(ref->band_d + src_row * stride + j)));
            __m256i th = _mm256_cvtepi16_epi32(_mm_loadu_si128((__m128i*)(dis->band_h + src_row * stride + j)));
            __m256i tv = _mm256_cvtepi16_epi32(_mm_loadu_si128((__m128i*)(dis->band_v + src_row * stride + j)));
            __m256i td = _mm256_cvtepi16_epi32(_mm_loadu_si128((__m128i*)(dis->band_d + src_row * stride + j)));

            __m256i oh_ov = _mm256_or_si256(_mm256_and_si256(oh, _mm256_set1_epi32(0xFFFF)), _mm256_slli_epi32(ov, 16));
            __m256i th_tv = _mm256_or_si256(_mm256_and_si256(th, _mm256_set1_epi32(0xFFFF)), _mm256_slli_epi32(tv, 16));

            __m256i o_mag_sq_256 = _mm256_madd_epi16(oh_ov, oh_ov);
            __m256i ot_dp_256 = _mm256_madd_epi16(oh_ov, th_tv);
            __m256i t_mag_sq_256 = _mm256_madd_epi16(th_tv, th_tv);

            int angle_flag_r[8];
            calc_angle(_mm256_extract_epi32(ot_dp_256, 0), _mm256_extract_epi32(o_mag_sq_256, 0), _mm256_extract_epi32(t_mag_sq_256, 0), angle_flag_r[0]);
            calc_angle(_mm256_extract_epi32(ot_dp_256, 1), _mm256_extract_epi32(o_mag_sq_256, 1), _mm256_extract_epi32(t_mag_sq_256, 1), angle_flag_r[1]);
            calc_angle(_mm256_extract_epi32(ot_dp_256, 2), _mm256_extract_epi32(o_mag_sq_256, 2), _mm256_extract_epi32(t_mag_sq_256, 2), angle_flag_r[2]);
            calc_angle(_mm256_extract_epi32(ot_dp_256, 3), _mm256_extract_epi32(o_mag_sq_256, 3), _mm256_extract_epi32(t_mag_sq_256, 3), angle_flag_r[3]);
            calc_angle(_mm256_extract_epi32(ot_dp_256, 4), _mm256_extract_epi32(o_mag_sq_256, 4), _mm256_extract_epi32(t_mag_sq_256, 4), angle_flag_r[4]);
            calc_angle(_mm256_extract_epi32(ot_dp_256, 5), _mm256_extract_epi32(o_mag_sq_256, 5), _mm256_extract_epi32(t_mag_sq_256, 5), angle_flag_r[5]);
            calc_angle(_mm256_extract_epi32(ot_dp_256, 6), _mm256_extract_epi32(o_mag_sq_256, 6), _mm256_extract_epi32(t_mag_sq_256, 6), angle_flag_r[6]);
            calc_angle(_mm256_extract_epi32(ot_dp_256, 7), _mm256_extract_epi32(o_mag_sq_256, 7), _mm256_extract_epi32(t_mag_sq_256, 7), angle_flag_r[7]);

            __m256i angle_flag = _mm256_mullo_epi32(_mm256_setr_epi32(angle_flag_r[0], angle_flag_r[1], angle_flag_r[2], angle_flag_r[3], angle_flag_r[4], angle_flag_r[5], angle_flag_r[6], angle_flag_r[7]), _mm256_set1_epi32(-1));

            __m256i const_32768_32b = _mm256_set1_epi32(32768);

            __m256i oh_div = _mm256_i32gather_epi32(adm_div_lookup, _mm256_add_epi32(oh, const_32768_32b), 4);
            __m256i ov_div = _mm256_i32gather_epi32(adm_div_lookup, _mm256_add_epi32(ov, const_32768_32b), 4);
            __m256i od_div = _mm256_i32gather_epi32(adm_div_lookup, _mm256_add_epi32(od, const_32768_32b), 4);

            const __m256i mask_lo16 = _mm256_set1_epi32(0xFFFF);
            const __m256i const_16384_32b = _mm256_set1_epi32(16384);
#define ADM_DIV_PROD(div, t) \
            _mm256_add_epi32(_mm256_slli_epi32(_mm256_mullo_epi32(_mm256_srai_epi32(div, 16), t), 1), \
                             _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_and_si256(div, mask_lo16), t), const_16384_32b), 15))
            __m256i tmp_kh = ADM_DIV_PROD(oh_div, th);
            __m256i tmp_kv = ADM_DIV_PROD(ov_div, tv);
            __m256i tmp_kd = ADM_DIV_PROD(od_div, td);
#undef ADM_DIV_PROD

            __m256i eqz_oh = _mm256_cmpeq_epi32(oh, _mm256_setzero_si256());
            __m256i eqz_ov = _mm256_cmpeq_epi32(ov, _mm256_setzero_si256());
            __m256i eqz_od = _mm256_cmpeq_epi32(od, _mm256_setzero_si256());

            tmp_kh = _mm256_andnot_si256(eqz_oh, tmp_kh);
            tmp_kh = _mm256_or_si256(tmp_kh, _mm256_and_si256(const_32768_32b, eqz_oh));

            tmp_kv = _mm256_andnot_si256(eqz_ov, tmp_kv);
            tmp_kv = _mm256_or_si256(tmp_kv, _mm256_and_si256(const_32768_32b, eqz_ov));

            tmp_kd = _mm256_andnot_si256(eqz_od, tmp_kd);
            tmp_kd = _mm256_or_si256(tmp_kd, _mm256_and_si256(const_32768_32b, eqz_od));

            tmp_kh = _mm256_max_epi32(tmp_kh, _mm256_setzero_si256());
            tmp_kh = _mm256_min_epi32(tmp_kh, const_32768_32b);
            tmp_kv = _mm256_max_epi32(tmp_kv, _mm256_setzero_si256());
            tmp_kv = _mm256_min_epi32(tmp_kv, const_32768_32b);
            tmp_kd = _mm256_max_epi32(tmp_kd, _mm256_setzero_si256());
            tmp_kd = _mm256_min_epi32(tmp_kd, const_32768_32b);

            __m256i rst_h = _mm256_mullo_epi32(tmp_kh, oh);
            __m256i rst_v = _mm256_mullo_epi32(tmp_kv, ov);
            __m256i rst_d = _mm256_mullo_epi32(tmp_kd, od);

            rst_h = _mm256_add_epi32(rst_h, const_16384_32b);
            rst_v = _mm256_add_epi32(rst_v, const_16384_32b);
            rst_d = _mm256_add_epi32(rst_d, const_16384_32b);

            rst_h = _mm256_srai_epi32(rst_h, 15);
            rst_v = _mm256_srai_epi32(rst_v, 15);
            rst_d = _mm256_srai_epi32(rst_d, 15);

            const __m256i zero_i = _mm256_setzero_si256();
            const __m256i pos_kh = _mm256_cmpgt_epi32(tmp_kh, zero_i);
            const __m256i pos_kv = _mm256_cmpgt_epi32(tmp_kv, zero_i);
            const __m256i pos_kd = _mm256_cmpgt_epi32(tmp_kd, zero_i);
            __m256i gt0_rst_h_f = _mm256_and_si256(pos_kh, _mm256_cmpgt_epi32(oh, zero_i));
            __m256i lt0_rst_h_f = _mm256_and_si256(pos_kh, _mm256_cmpgt_epi32(zero_i, oh));
            __m256i gt0_rst_v_f = _mm256_and_si256(pos_kv, _mm256_cmpgt_epi32(ov, zero_i));
            __m256i lt0_rst_v_f = _mm256_and_si256(pos_kv, _mm256_cmpgt_epi32(zero_i, ov));
            __m256i gt0_rst_d_f = _mm256_and_si256(pos_kd, _mm256_cmpgt_epi32(od, zero_i));
            __m256i lt0_rst_d_f = _mm256_and_si256(pos_kd, _mm256_cmpgt_epi32(zero_i, od));

            __m256i mask_min_max_h = _mm256_or_si256(gt0_rst_h_f, lt0_rst_h_f);
            __m256i mask_min_max_v = _mm256_or_si256(gt0_rst_v_f, lt0_rst_v_f);
            __m256i mask_min_max_d = _mm256_or_si256(gt0_rst_d_f, lt0_rst_d_f);

            __m256i mask_rst_h = _mm256_and_si256(mask_min_max_h, angle_flag);
            __m256i mask_rst_v = _mm256_and_si256(mask_min_max_v, angle_flag);
            __m256i mask_rst_d = _mm256_and_si256(mask_min_max_d, angle_flag);

            __m256i rst_h_gain, rst_v_gain, rst_d_gain;
            if (gain_is_int) {
                rst_h_gain = _mm256_mullo_epi32(rst_h, gain_i);
                rst_v_gain = _mm256_mullo_epi32(rst_v, gain_i);
                rst_d_gain = _mm256_mullo_epi32(rst_d, gain_i);
            } else {
                __m256d adm_gain_d = _mm256_set1_pd(adm_enhn_gain_limit);
                __m256d rst_h_gainlo_d = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extractf128_si256(rst_h, 0)), adm_gain_d);
                __m256d rst_h_gainhi_d = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extractf128_si256(rst_h, 1)), adm_gain_d);
                rst_h_gain = _mm256_insertf128_si256(_mm256_castsi128_si256(_mm256_cvttpd_epi32(rst_h_gainlo_d)), _mm256_cvttpd_epi32(rst_h_gainhi_d),1);
                __m256d rst_v_gainlo_d = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extractf128_si256(rst_v, 0)), adm_gain_d);
                __m256d rst_v_gainhi_d = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extractf128_si256(rst_v, 1)), adm_gain_d);
                rst_v_gain = _mm256_insertf128_si256(_mm256_castsi128_si256(_mm256_cvttpd_epi32(rst_v_gainlo_d)), _mm256_cvttpd_epi32(rst_v_gainhi_d),1);
                __m256d rst_d_gainlo_d = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extractf128_si256(rst_d, 0)), adm_gain_d);
                __m256d rst_d_gainhi_d = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extractf128_si256(rst_d, 1)), adm_gain_d);
                rst_d_gain = _mm256_insertf128_si256(_mm256_castsi128_si256(_mm256_cvttpd_epi32(rst_d_gainlo_d)), _mm256_cvttpd_epi32(rst_d_gainhi_d),1);
            }

            __m256i h_min = _mm256_min_epi32(rst_h_gain, th);
            __m256i v_min = _mm256_min_epi32(rst_v_gain, tv);
            __m256i d_min = _mm256_min_epi32(rst_d_gain, td);

            __m256i h_max = _mm256_max_epi32(rst_h_gain, th);
            __m256i v_max = _mm256_max_epi32(rst_v_gain, tv);
            __m256i d_max = _mm256_max_epi32(rst_d_gain, td);

            h_min = _mm256_and_si256(h_min, gt0_rst_h_f);
            h_max = _mm256_and_si256(h_max, lt0_rst_h_f);
            v_min = _mm256_and_si256(v_min, gt0_rst_v_f);
            v_max = _mm256_and_si256(v_max, lt0_rst_v_f);
            d_min = _mm256_and_si256(d_min, gt0_rst_d_f);
            d_max = _mm256_and_si256(d_max, lt0_rst_d_f);

            __m256i h_min_max = _mm256_and_si256(_mm256_or_si256(h_min, h_max), mask_rst_h);
            __m256i v_min_max = _mm256_and_si256(_mm256_or_si256(v_min, v_max), mask_rst_v);
            __m256i d_min_max = _mm256_and_si256(_mm256_or_si256(d_min, d_max), mask_rst_d);

            rst_h = _mm256_andnot_si256(mask_rst_h, rst_h);
            rst_v = _mm256_andnot_si256(mask_rst_v, rst_v);
            rst_d = _mm256_andnot_si256(mask_rst_d, rst_d);

            rst_h = _mm256_or_si256(h_min_max, rst_h);
            rst_v = _mm256_or_si256(v_min_max, rst_v);
            rst_d = _mm256_or_si256(d_min_max, rst_d);

            th = _mm256_sub_epi32(th, rst_h);
            tv = _mm256_sub_epi32(tv, rst_v);
            td = _mm256_sub_epi32(td, rst_d);

            rst_h = _mm256_packs_epi32(rst_h, _mm256_permute4x64_epi64(rst_h, 0x0E));
            rst_v = _mm256_packs_epi32(rst_v, _mm256_permute4x64_epi64(rst_v, 0x0E));
            rst_d = _mm256_packs_epi32(rst_d, _mm256_permute4x64_epi64(rst_d, 0x0E));
            th = _mm256_packs_epi32(th, _mm256_permute4x64_epi64(th, 0x0E));
            tv = _mm256_packs_epi32(tv, _mm256_permute4x64_epi64(tv, 0x0E));
            td = _mm256_packs_epi32(td, _mm256_permute4x64_epi64(td, 0x0E));

            _mm_storeu_si128((__m128i*)(r->band_h + dst_row * stride + j), _mm256_castsi256_si128(rst_h));
            _mm_storeu_si128((__m128i*)(r->band_v + dst_row * stride + j), _mm256_castsi256_si128(rst_v));
            _mm_storeu_si128((__m128i*)(r->band_d + dst_row * stride + j), _mm256_castsi256_si128(rst_d));
            _mm_storeu_si128((__m128i*)(a->band_h + dst_row * stride + j), _mm256_castsi256_si128(th));
            _mm_storeu_si128((__m128i*)(a->band_v + dst_row * stride + j), _mm256_castsi256_si128(tv));
            _mm_storeu_si128((__m128i*)(a->band_d + dst_row * stride + j), _mm256_castsi256_si128(td));
    }

    for (int j = right_end; j < right; j++)
    {
        int16_t oh = ref->band_h[src_row * stride + j];
        int16_t ov = ref->band_v[src_row * stride + j];
        int16_t od = ref->band_d[src_row * stride + j];
        int16_t th = dis->band_h[src_row * stride + j];
        int16_t tv = dis->band_v[src_row * stride + j];
        int16_t td = dis->band_d[src_row * stride + j];
        int16_t rst_h, rst_v, rst_d;

        /* Determine if angle between (oh,ov) and (th,tv) is less than 1 degree.
        * Given that u is the angle (oh,ov) and v is the angle (th,tv), this can
        * be done by testing the inequvality.
        *
        * { (u.v.) >= 0 } AND { (u.v)^2 >= cos(1deg)^2 * ||u||^2 * ||v||^2 }
        *
        * Proof:
        *
        * cos(theta) = (u.v) / (||u|| * ||v||)
        *
        * IF u.v >= 0 THEN
        *   cos(theta)^2 = (u.v)^2 / (||u||^2 * ||v||^2)
        *   (u.v)^2 = cos(theta)^2 * ||u||^2 * ||v||^2
        *
        *   IF |theta| < 1deg THEN
        *     (u.v)^2 >= cos(1deg)^2 * ||u||^2 * ||v||^2
        *   END
        * ELSE
        *   |theta| > 90deg
        * END
        */
        ot_dp = (int64_t)oh * th + (int64_t)ov * tv;
        o_mag_sq = (int64_t)oh * oh + (int64_t)ov * ov;
        t_mag_sq = (int64_t)th * th + (int64_t)tv * tv;

        /**
         * angle_flag is calculated in floating-point by converting fixed-point variables back to
         * floating-point
         */

        int angle_flag = (((float)ot_dp / 4096.0) >= 0.0f) &&
            (((float)ot_dp / 4096.0) * ((float)ot_dp / 4096.0) >=
                cos_1deg_sq * ((float)o_mag_sq / 4096.0) * ((float)t_mag_sq / 4096.0));

        /**
         * Division th/oh is carried using lookup table and converted to multiplication
         */

        int32_t tmp_kh = (oh == 0) ?
            32768 : (((int64_t)adm_div_lookup[oh + 32768] * th) + 16384) >> 15;
        int32_t tmp_kv = (ov == 0) ?
            32768 : (((int64_t)adm_div_lookup[ov + 32768] * tv) + 16384) >> 15;
        int32_t tmp_kd = (od == 0) ?
            32768 : (((int64_t)adm_div_lookup[od + 32768] * td) + 16384) >> 15;

        int32_t kh = tmp_kh < 0 ? 0 : (tmp_kh > 32768 ? 32768 : tmp_kh);
        int32_t kv = tmp_kv < 0 ? 0 : (tmp_kv > 32768 ? 32768 : tmp_kv);
        int32_t kd = tmp_kd < 0 ? 0 : (tmp_kd > 32768 ? 32768 : tmp_kd);

        /**
         * kh,kv,kd are in Q15 type and oh,ov,od are in Q16 type hence shifted by
         * 15 to make result Q16
         */
        rst_h = ((kh * oh) + 16384) >> 15;
        rst_v = ((kv * ov) + 16384) >> 15;
        rst_d = ((kd * od) + 16384) >> 15;

        const float rst_h_f = ((float)kh / 32768) * ((float)oh / 64);
        const float rst_v_f = ((float)kv / 32768) * ((float)ov / 64);
        const float rst_d_f = ((float)kd / 32768) * ((float)od / 64);

        if (angle_flag && (rst_h_f > 0.)) rst_h = MIN((rst_h * adm_enhn_gain_limit), th);
        if (angle_flag && (rst_h_f < 0.)) rst_h = MAX((rst_h * adm_enhn_gain_limit), th);

        if (angle_flag && (rst_v_f > 0.)) rst_v = MIN(rst_v * adm_enhn_gain_limit, tv);
        if (angle_flag && (rst_v_f < 0.)) rst_v = MAX(rst_v * adm_enhn_gain_limit, tv);

        if (angle_flag && (rst_d_f > 0.)) rst_d = MIN(rst_d * adm_enhn_gain_limit, td);
        if (angle_flag && (rst_d_f < 0.)) rst_d = MAX(rst_d * adm_enhn_gain_limit, td);

        r->band_h[dst_row * stride + j] = rst_h;
        r->band_v[dst_row * stride + j] = rst_v;
        r->band_d[dst_row * stride + j] = rst_d;

        a->band_h[dst_row * stride + j] = th - rst_h;
        a->band_v[dst_row * stride + j] = tv - rst_v;
        a->band_d[dst_row * stride + j] = td - rst_d;
    }

}

static inline int32_t adm_dwt2_tap4(const int16_t *f, int32_t a, int32_t b, int32_t c, int32_t d)
{
    return (int32_t)f[0] * a + (int32_t)f[1] * b + (int32_t)f[2] * c + (int32_t)f[3] * d;
}

static inline __m256i adm_dwt2_8_vfilter(__m256i s0lo, __m256i s0hi, __m256i s1lo, __m256i s1hi,
                                         __m256i f0, __m256i f1, __m256i sum_const)
{
    const __m256i add_shift_VP = _mm256_set1_epi32(128);
    __m256i lo = _mm256_add_epi32(_mm256_madd_epi16(s0lo, f0), _mm256_madd_epi16(s1lo, f1));
    __m256i hi = _mm256_add_epi32(_mm256_madd_epi16(s0hi, f0), _mm256_madd_epi16(s1hi, f1));
    lo = _mm256_srli_epi32(_mm256_add_epi32(_mm256_sub_epi32(lo, sum_const), add_shift_VP), 8);
    hi = _mm256_srli_epi32(_mm256_add_epi32(_mm256_sub_epi32(hi, sum_const), add_shift_VP), 8);
    lo = _mm256_blend_epi16(lo, _mm256_setzero_si256(), 0xAA);
    hi = _mm256_blend_epi16(hi, _mm256_setzero_si256(), 0xAA);
    return _mm256_packus_epi32(lo, hi);
}

static inline __m256i adm_dwt2_8_hfilter(__m256i s00, __m256i s22, __m256i s33, __m256i s44,
                                         __m256i f0, __m256i f1)
{
    const __m256i add_shift_HP = _mm256_set1_epi32(32768);
    __m256i lo = _mm256_add_epi32(_mm256_madd_epi16(s00, f0), _mm256_madd_epi16(s22, f1));
    __m256i hi = _mm256_add_epi32(_mm256_madd_epi16(s33, f0), _mm256_madd_epi16(s44, f1));
    lo = _mm256_srli_epi32(_mm256_add_epi32(lo, add_shift_HP), 16);
    hi = _mm256_srli_epi32(_mm256_add_epi32(hi, add_shift_HP), 16);
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(lo, hi), 0xD8);
}

static inline void adm_dwt2_8_hcol(const adm_dwt_band_t *dst, int i, int hvd_row, int dst_stride, int j,
                                   const int16_t *tmplo, const int16_t *tmphi, int *const *ind_x)
{
    const int16_t *filter_lo = dwt2_db2_coeffs_lo;
    const int16_t *filter_hi = dwt2_db2_coeffs_hi;
    const int32_t add_shift_HP = 32768;
    const int j0 = ind_x[0][j], j1 = ind_x[1][j], j2 = ind_x[2][j], j3 = ind_x[3][j];

    int32_t s0 = tmplo[j0], s1 = tmplo[j1], s2 = tmplo[j2], s3 = tmplo[j3];
    adm_dwt_ll_store(dst, i, dst_stride, j, (adm_dwt2_tap4(filter_lo, s0, s1, s2, s3) + add_shift_HP) >> 16);
    dst->band_v[hvd_row * dst_stride + j] = (adm_dwt2_tap4(filter_hi, s0, s1, s2, s3) + add_shift_HP) >> 16;

    s0 = tmphi[j0]; s1 = tmphi[j1]; s2 = tmphi[j2]; s3 = tmphi[j3];
    dst->band_h[hvd_row * dst_stride + j] = (adm_dwt2_tap4(filter_lo, s0, s1, s2, s3) + add_shift_HP) >> 16;
    dst->band_d[hvd_row * dst_stride + j] = (adm_dwt2_tap4(filter_hi, s0, s1, s2, s3) + add_shift_HP) >> 16;
}

void adm_dwt2_8_avx2_row(const void *src_void, const adm_dwt_band_t *dst,
                     AdmBuffer *buf, int w, int h, int src_stride,
                     int dst_stride, int i, int hvd_row,
        int col_in0, int col_in1)
{
    const uint8_t *src = src_void;
    const int16_t *filter_lo = dwt2_db2_coeffs_lo;
    const int16_t *filter_hi = dwt2_db2_coeffs_hi;

    const int16_t shift_VP = 8;
    const int32_t add_shift_VP = 128;
    int **ind_y = buf->ind_y;
    int **ind_x = buf->ind_x;

    int16_t *tmplo = (int16_t *)buf->tmp_ref;
    int16_t *tmphi = tmplo + w;

    const __m256i lo_sum_const = _mm256_set1_epi32(dwt2_db2_coeffs_lo_sum * 128);
    const __m256i hi_sum_const = _mm256_set1_epi32(dwt2_db2_coeffs_hi_sum * 128);
    const __m256i fl0 = _mm256_broadcastd_epi32(_mm_loadu_si128((__m128i *)filter_lo));
    const __m256i fl1 = _mm256_broadcastd_epi32(_mm_loadu_si128((__m128i *)(filter_lo + 2)));
    const __m256i fh0 = _mm256_broadcastd_epi32(_mm_loadu_si128((__m128i *)filter_hi));
    const __m256i fh1 = _mm256_broadcastd_epi32(_mm_loadu_si128((__m128i *)(filter_hi + 2)));

    const int j_vp_end = col_in1 - col_in0 >= 16 ? col_in1 : col_in0;

    const int pf = i + 1 < (h + 1) / 2;
    const uint8_t *pf2 = pf ? src + (size_t)ind_y[2][i + 1] * src_stride : src;
    const uint8_t *pf3 = pf ? src + (size_t)ind_y[3][i + 1] * src_stride : src;
    for (int jv = col_in0; jv < j_vp_end; jv = jv + 16) {
        const int j = jv + 16 <= col_in1 ? jv : col_in1 - 16;
        _mm_prefetch((const char *)(pf2 + j), _MM_HINT_T0);
        _mm_prefetch((const char *)(pf3 + j), _MM_HINT_T0);

        const __m256i s0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
            (__m128i *)(src + (ind_y[0][i] * src_stride) + j)));
        const __m256i s1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
            (__m128i *)(src + (ind_y[1][i] * src_stride) + j)));
        const __m256i s2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
            (__m128i *)(src + (ind_y[2][i] * src_stride) + j)));
        const __m256i s3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
            (__m128i *)(src + (ind_y[3][i] * src_stride) + j)));

        const __m256i s0lo = _mm256_unpacklo_epi16(s0, s1);
        const __m256i s0hi = _mm256_unpackhi_epi16(s0, s1);
        const __m256i s1lo = _mm256_unpacklo_epi16(s2, s3);
        const __m256i s1hi = _mm256_unpackhi_epi16(s2, s3);

        _mm256_storeu_si256((__m256i *)(tmplo + j),
                            adm_dwt2_8_vfilter(s0lo, s0hi, s1lo, s1hi, fl0, fl1, lo_sum_const));
        _mm256_storeu_si256((__m256i *)(tmphi + j),
                            adm_dwt2_8_vfilter(s0lo, s0hi, s1lo, s1hi, fh0, fh1, hi_sum_const));
    }

    for (int j = j_vp_end; j < col_in1; ++j) {
        const uint16_t u_s0 = src[ind_y[0][i] * src_stride + j];
        const uint16_t u_s1 = src[ind_y[1][i] * src_stride + j];
        const uint16_t u_s2 = src[ind_y[2][i] * src_stride + j];
        const uint16_t u_s3 = src[ind_y[3][i] * src_stride + j];

        int32_t accum = adm_dwt2_tap4(filter_lo, u_s0, u_s1, u_s2, u_s3);
        accum -= (int32_t)dwt2_db2_coeffs_lo_sum * add_shift_VP;
        tmplo[j] = (accum + add_shift_VP) >> shift_VP;

        accum = adm_dwt2_tap4(filter_hi, u_s0, u_s1, u_s2, u_s3);
        accum -= (int32_t)dwt2_db2_coeffs_hi_sum * add_shift_VP;
        tmphi[j] = (accum + add_shift_VP) >> shift_VP;
    }

    const int w_half = (w + 1) / 2;
    const int j_vec_end = w_half - 2 > 1 ? w_half - 2 : 1;
    int j_done = 1;
    for (int jh = 1; jh < j_vec_end; jh = jh + 16) {
        const int j = jh + 16 <= j_vec_end ? jh : j_vec_end - 16;
        if (j < 1)
            break;
        j_done = j + 16;

        const __m256i lo0 = _mm256_loadu_si256((__m256i *)(tmplo + ind_x[0][j]));
        const __m256i lo2 = _mm256_loadu_si256((__m256i *)(tmplo + ind_x[2][j]));
        const __m256i lo3 = _mm256_loadu_si256((__m256i *)(tmplo + 16 + ind_x[0][j]));
        const __m256i lo4 = _mm256_loadu_si256((__m256i *)(tmplo + 16 + ind_x[2][j]));

        const __m256i a = adm_dwt2_8_hfilter(lo0, lo2, lo3, lo4, fl0, fl1);
        _mm256_storeu_si256((__m256i *)(dst->band_a32 + i * dst_stride + j),
                            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
        _mm256_storeu_si256((__m256i *)(dst->band_a32 + i * dst_stride + j + 8),
                            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a, 1)));
        _mm256_storeu_si256((__m256i *)(dst->band_v + hvd_row * dst_stride + j),
                            adm_dwt2_8_hfilter(lo0, lo2, lo3, lo4, fh0, fh1));

        const __m256i hi0 = _mm256_loadu_si256((__m256i *)(tmphi + ind_x[0][j]));
        const __m256i hi2 = _mm256_loadu_si256((__m256i *)(tmphi + ind_x[2][j]));
        const __m256i hi3 = _mm256_loadu_si256((__m256i *)(tmphi + 16 + ind_x[0][j]));
        const __m256i hi4 = _mm256_loadu_si256((__m256i *)(tmphi + 16 + ind_x[2][j]));

        _mm256_storeu_si256((__m256i *)(dst->band_h + hvd_row * dst_stride + j),
                            adm_dwt2_8_hfilter(hi0, hi2, hi3, hi4, fl0, fl1));
        _mm256_storeu_si256((__m256i *)(dst->band_d + hvd_row * dst_stride + j),
                            adm_dwt2_8_hfilter(hi0, hi2, hi3, hi4, fh0, fh1));
    }

    adm_dwt2_8_hcol(dst, i, hvd_row, dst_stride, 0, tmplo, tmphi, ind_x);
    for (int j = j_done; j < w_half; ++j)
        adm_dwt2_8_hcol(dst, i, hvd_row, dst_stride, j, tmplo, tmphi, ind_x);
}

static inline __m256i blend(__m256i a, __m256i b, __m256i mask)
{
    return _mm256_or_si256(_mm256_and_si256(mask, a), _mm256_andnot_si256(mask, b));
}

static inline __m256i sra_epi64(__m256i a, __m256i mask)
{
    __m256i rl_shift = _mm256_srlv_epi64(a, mask); // logical shift
    __m256i signmask = _mm256_cmpgt_epi64(_mm256_setzero_si256(), a);
    __m256i newmask = _mm256_sub_epi64(_mm256_set1_epi64x(64), mask);
    signmask = _mm256_sllv_epi64(signmask, newmask);
    return _mm256_or_si256(rl_shift, signmask);
}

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

// No lzcnt in avx2
void adm_decouple_s123_avx2_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                              double adm_enhn_gain_limit, int32_t* adm_div_lookup)
{
    const float cos_1deg_sq = ADM_COS_1DEG_SQ;

    const i4_adm_dwt_band_t *ref = &buf->i4_ref_dwt2;
    const i4_adm_dwt_band_t *dis = &buf->i4_dis_dwt2;
    const i4_adm_dwt_band_t *r = &buf->i4_decouple_r;
    const i4_adm_dwt_band_t *a = &buf->i4_decouple_a;
    
    const int right_end = right - left >= 8 ? right : left;
    int64_t ot_dp, o_mag_sq, t_mag_sq;

    const __m256i const_0_epi64 = _mm256_set1_epi64x(0);
    const __m256i const_1_epi32 = _mm256_set1_epi32(1);
    const __m256i const_14_epi32 = _mm256_set1_epi32(14);
    const __m256i const_15_epi32 = _mm256_set1_epi32(15);
    const __m256i const_16384_epi64 = _mm256_set1_epi64x(16384);
    const __m256i const_32768_epi32 = _mm256_set1_epi32(32768);
    const __m256i const_32768_epi64 = _mm256_set1_epi64x(32768);
    const bool gain_is_int = adm_enhn_gain_limit == floor(adm_enhn_gain_limit) && fabs(adm_enhn_gain_limit) <= 2147483647.0;
    const __m256i gain_epi64 = _mm256_set1_epi64x(gain_is_int ? (int64_t) adm_enhn_gain_limit : 0);

    for (int jv = left; jv < right_end; jv += 8)
    {
        const int j = jv + 8 <= right ? jv : right - 8;
        // oh, ov, od, th, tv, td as int32 * 8 elements
        __m256i oh_epi32 = _mm256_loadu_si256((__m256i*)(ref->band_h + src_row * stride + j));
        __m256i ov_epi32 = _mm256_loadu_si256((__m256i*)(ref->band_v + src_row * stride + j));
        __m256i od_epi32 = _mm256_loadu_si256((__m256i*)(ref->band_d + src_row * stride + j));
        __m256i th_epi32 = _mm256_loadu_si256((__m256i*)(dis->band_h + src_row * stride + j));
        __m256i tv_epi32 = _mm256_loadu_si256((__m256i*)(dis->band_v + src_row * stride + j));
        __m256i td_epi32 = _mm256_loadu_si256((__m256i*)(dis->band_d + src_row * stride + j));

			// oh, ov, od, th, tv, td as int64
        __m256i oh_lo_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(oh_epi32,0));
        __m256i oh_hi_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(oh_epi32,1));
        __m256i ov_lo_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(ov_epi32,0));
        __m256i ov_hi_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(ov_epi32,1));
        __m256i od_lo_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(od_epi32,0));
        __m256i od_hi_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(od_epi32,1));
        __m256i th_lo_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(th_epi32,0));
        __m256i th_hi_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(th_epi32,1));
        __m256i tv_lo_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(tv_epi32,0));
        __m256i tv_hi_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(tv_epi32,1));
        __m256i td_lo_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(td_epi32,0));
        __m256i td_hi_epi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(td_epi32,1));

        // ot_dp, o_mag_sq, t_mag_sq as int64
        __m256i ot_dp_lo_epi64 = _mm256_add_epi64(_mm256_mul_epi32(oh_lo_epi64, th_lo_epi64),
                                                  _mm256_mul_epi32(ov_lo_epi64, tv_lo_epi64));
        __m256i ot_dp_hi_epi64 = _mm256_add_epi64(_mm256_mul_epi32(oh_hi_epi64, th_hi_epi64),
                                                  _mm256_mul_epi32(ov_hi_epi64, tv_hi_epi64));
        __m256i o_mag_sq_lo_epi64 = _mm256_add_epi64(_mm256_mul_epi32(oh_lo_epi64, oh_lo_epi64),
                                                  _mm256_mul_epi32(ov_lo_epi64, ov_lo_epi64));
        __m256i o_mag_sq_hi_epi64 = _mm256_add_epi64(_mm256_mul_epi32(oh_hi_epi64, oh_hi_epi64),
                                                  _mm256_mul_epi32(ov_hi_epi64, ov_hi_epi64));
        __m256i t_mag_sq_lo_epi64 = _mm256_add_epi64(_mm256_mul_epi32(th_lo_epi64, th_lo_epi64),
                                                  _mm256_mul_epi32(tv_lo_epi64, tv_lo_epi64));
        __m256i t_mag_sq_hi_epi64 = _mm256_add_epi64(_mm256_mul_epi32(th_hi_epi64, th_hi_epi64),
                                                  _mm256_mul_epi32(tv_hi_epi64, tv_hi_epi64));

        // angle_flag as int64
        int64_t angle_flag[8];
        calc_angle(extract_epi64(ot_dp_lo_epi64, 0), extract_epi64(o_mag_sq_lo_epi64, 0), extract_epi64(t_mag_sq_lo_epi64, 0), angle_flag[0]);
        calc_angle(extract_epi64(ot_dp_lo_epi64, 1), extract_epi64(o_mag_sq_lo_epi64, 1), extract_epi64(t_mag_sq_lo_epi64, 1), angle_flag[1]);
        calc_angle(extract_epi64(ot_dp_lo_epi64, 2), extract_epi64(o_mag_sq_lo_epi64, 2), extract_epi64(t_mag_sq_lo_epi64, 2), angle_flag[2]);
        calc_angle(extract_epi64(ot_dp_lo_epi64, 3), extract_epi64(o_mag_sq_lo_epi64, 3), extract_epi64(t_mag_sq_lo_epi64, 3), angle_flag[3]);
        calc_angle(extract_epi64(ot_dp_hi_epi64, 0), extract_epi64(o_mag_sq_hi_epi64, 0), extract_epi64(t_mag_sq_hi_epi64, 0), angle_flag[4]);
        calc_angle(extract_epi64(ot_dp_hi_epi64, 1), extract_epi64(o_mag_sq_hi_epi64, 1), extract_epi64(t_mag_sq_hi_epi64, 1), angle_flag[5]);
        calc_angle(extract_epi64(ot_dp_hi_epi64, 2), extract_epi64(o_mag_sq_hi_epi64, 2), extract_epi64(t_mag_sq_hi_epi64, 2), angle_flag[6]);
        calc_angle(extract_epi64(ot_dp_hi_epi64, 3), extract_epi64(o_mag_sq_hi_epi64, 3), extract_epi64(t_mag_sq_hi_epi64, 3), angle_flag[7]);
        __m256i angle_flag_lo_epi64 = _mm256_loadu_si256((__m256i*) (&angle_flag[0]));
        __m256i angle_flag_hi_epi64 = _mm256_loadu_si256((__m256i*) (&angle_flag[4]));
        const __m256i angle_set_lo = _mm256_xor_si256(_mm256_cmpeq_epi64(angle_flag_lo_epi64, const_0_epi64), _mm256_set1_epi64x(-1));
        const __m256i angle_set_hi = _mm256_xor_si256(_mm256_cmpeq_epi64(angle_flag_hi_epi64, const_0_epi64), _mm256_set1_epi64x(-1));

        __m256i abs_oh_epi32 = _mm256_abs_epi32(oh_epi32);
        __m256i abs_ov_epi32 = _mm256_abs_epi32(ov_epi32);
        __m256i abs_od_epi32 = _mm256_abs_epi32(od_epi32);

        // cmpgt_epi32 returns -1 : 0 if a > b. We really want -1 : 1 to match c code, so we include an or_si256.
        __m256i kh_sign_epi32 = _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_setzero_si256(), oh_epi32), const_1_epi32);
        __m256i kv_sign_epi32 = _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_setzero_si256(), ov_epi32), const_1_epi32);
        __m256i kd_sign_epi32 = _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_setzero_si256(), od_epi32), const_1_epi32);

        // get_best15_from32 uses builtin_clz, which has not SIMD equivalent. We convert to scalar for the clz
        uint16_t tmp_kh_msb[8], tmp_kv_msb[8], tmp_kd_msb[8];
        int32_t tmp_kh_shift[8], tmp_kv_shift[8], tmp_kd_shift[8];

        tmp_kh_msb[0] = get_best15_from32(_mm256_extract_epi32(abs_oh_epi32, 0), &tmp_kh_shift[0]);
        tmp_kh_msb[1] = get_best15_from32(_mm256_extract_epi32(abs_oh_epi32, 1), &tmp_kh_shift[1]);
        tmp_kh_msb[2] = get_best15_from32(_mm256_extract_epi32(abs_oh_epi32, 2), &tmp_kh_shift[2]);
        tmp_kh_msb[3] = get_best15_from32(_mm256_extract_epi32(abs_oh_epi32, 3), &tmp_kh_shift[3]);
        tmp_kh_msb[4] = get_best15_from32(_mm256_extract_epi32(abs_oh_epi32, 4), &tmp_kh_shift[4]);
        tmp_kh_msb[5] = get_best15_from32(_mm256_extract_epi32(abs_oh_epi32, 5), &tmp_kh_shift[5]);
        tmp_kh_msb[6] = get_best15_from32(_mm256_extract_epi32(abs_oh_epi32, 6), &tmp_kh_shift[6]);
        tmp_kh_msb[7] = get_best15_from32(_mm256_extract_epi32(abs_oh_epi32, 7), &tmp_kh_shift[7]);

        // convert from scalar back to vector
        __m256i kh_shift_epi32 = _mm256_setr_epi32(tmp_kh_shift[0], tmp_kh_shift[1], tmp_kh_shift[2], tmp_kh_shift[3], tmp_kh_shift[4], tmp_kh_shift[5], tmp_kh_shift[6], tmp_kh_shift[7]);
        __m256i tmp_kh_msb_epi32 = _mm256_setr_epi32(tmp_kh_msb[0], tmp_kh_msb[1], tmp_kh_msb[2], tmp_kh_msb[3], tmp_kh_msb[4], tmp_kh_msb[5], tmp_kh_msb[6], tmp_kh_msb[7]);

        __m256i mask_kh_msb_epi32 = _mm256_cmpgt_epi32(const_32768_epi32, abs_oh_epi32);
        // Where abs_oh < 32768, scalar uses oh directly (signed); the AVX-512
        // path here blends abs_oh_epi32. AVX2 previously blended const_32768,
        // producing small float-feature drift visible on 10-bit content.
        __m256i kh_msb_epi32 = blend(abs_oh_epi32, tmp_kh_msb_epi32, mask_kh_msb_epi32);
        kh_shift_epi32 = blend(_mm256_setzero_si256(), kh_shift_epi32, mask_kh_msb_epi32);

        tmp_kv_msb[0] = get_best15_from32(_mm256_extract_epi32(abs_ov_epi32, 0), &tmp_kv_shift[0]);
        tmp_kv_msb[1] = get_best15_from32(_mm256_extract_epi32(abs_ov_epi32, 1), &tmp_kv_shift[1]);
        tmp_kv_msb[2] = get_best15_from32(_mm256_extract_epi32(abs_ov_epi32, 2), &tmp_kv_shift[2]);
        tmp_kv_msb[3] = get_best15_from32(_mm256_extract_epi32(abs_ov_epi32, 3), &tmp_kv_shift[3]);
        tmp_kv_msb[4] = get_best15_from32(_mm256_extract_epi32(abs_ov_epi32, 4), &tmp_kv_shift[4]);
        tmp_kv_msb[5] = get_best15_from32(_mm256_extract_epi32(abs_ov_epi32, 5), &tmp_kv_shift[5]);
        tmp_kv_msb[6] = get_best15_from32(_mm256_extract_epi32(abs_ov_epi32, 6), &tmp_kv_shift[6]);
        tmp_kv_msb[7] = get_best15_from32(_mm256_extract_epi32(abs_ov_epi32, 7), &tmp_kv_shift[7]);

        __m256i kv_shift_epi32 = _mm256_setr_epi32(tmp_kv_shift[0], tmp_kv_shift[1], tmp_kv_shift[2], tmp_kv_shift[3], tmp_kv_shift[4], tmp_kv_shift[5], tmp_kv_shift[6], tmp_kv_shift[7]);
        __m256i tmp_kv_msb_epi32 = _mm256_setr_epi32(tmp_kv_msb[0], tmp_kv_msb[1], tmp_kv_msb[2], tmp_kv_msb[3], tmp_kv_msb[4], tmp_kv_msb[5], tmp_kv_msb[6], tmp_kv_msb[7]);
        __m256i mask_kv_msb_epi32 = _mm256_cmpgt_epi32(const_32768_epi32, abs_ov_epi32);
        __m256i kv_msb_epi32 = blend(abs_ov_epi32, tmp_kv_msb_epi32, mask_kv_msb_epi32);
        kv_shift_epi32 = blend(_mm256_setzero_si256(), kv_shift_epi32, mask_kv_msb_epi32);

        tmp_kd_msb[0] = get_best15_from32(_mm256_extract_epi32(abs_od_epi32, 0), &tmp_kd_shift[0]);
        tmp_kd_msb[1] = get_best15_from32(_mm256_extract_epi32(abs_od_epi32, 1), &tmp_kd_shift[1]);
        tmp_kd_msb[2] = get_best15_from32(_mm256_extract_epi32(abs_od_epi32, 2), &tmp_kd_shift[2]);
        tmp_kd_msb[3] = get_best15_from32(_mm256_extract_epi32(abs_od_epi32, 3), &tmp_kd_shift[3]);
        tmp_kd_msb[4] = get_best15_from32(_mm256_extract_epi32(abs_od_epi32, 4), &tmp_kd_shift[4]);
        tmp_kd_msb[5] = get_best15_from32(_mm256_extract_epi32(abs_od_epi32, 5), &tmp_kd_shift[5]);
        tmp_kd_msb[6] = get_best15_from32(_mm256_extract_epi32(abs_od_epi32, 6), &tmp_kd_shift[6]);
        tmp_kd_msb[7] = get_best15_from32(_mm256_extract_epi32(abs_od_epi32, 7), &tmp_kd_shift[7]);

        __m256i kd_shift_epi32 = _mm256_setr_epi32(tmp_kd_shift[0], tmp_kd_shift[1], tmp_kd_shift[2], tmp_kd_shift[3], tmp_kd_shift[4], tmp_kd_shift[5], tmp_kd_shift[6], tmp_kd_shift[7]);
        __m256i tmp_kd_msb_epi32 = _mm256_setr_epi32(tmp_kd_msb[0], tmp_kd_msb[1], tmp_kd_msb[2], tmp_kd_msb[3], tmp_kd_msb[4], tmp_kd_msb[5], tmp_kd_msb[6], tmp_kd_msb[7]);
        __m256i mask_kd_msb_epi32 = _mm256_cmpgt_epi32(const_32768_epi32, abs_od_epi32);
        __m256i kd_msb_epi32 = blend(abs_od_epi32, tmp_kd_msb_epi32, mask_kd_msb_epi32);
        kd_shift_epi32 = blend(_mm256_setzero_si256(), kd_shift_epi32, mask_kd_msb_epi32);

         // tmp_kh as int64
         __m256i div_lookup_kh_epi32 = _mm256_i32gather_epi32(adm_div_lookup, _mm256_add_epi32(kh_msb_epi32, const_32768_epi32), 4);
         __m256i one_kh_shift_epi32 = _mm256_sllv_epi32(const_1_epi32, _mm256_add_epi32(const_14_epi32, kh_shift_epi32));
         __m256i fifteen_kh_epi32 = _mm256_add_epi32(const_15_epi32, kh_shift_epi32);
         __m256i tmp_kh_lo_cond2_epi64 = _mm256_mul_epi32(                  _mm256_cvtepi32_epi64(_mm256_extracti128_si256(div_lookup_kh_epi32,0)),
                                                           _mm256_mul_epi32(th_lo_epi64,
                                                                            _mm256_cvtepi32_epi64 (_mm256_extracti128_si256(kh_sign_epi32,0))));
         tmp_kh_lo_cond2_epi64 = sra_epi64(_mm256_add_epi64(tmp_kh_lo_cond2_epi64,
                                             _mm256_cvtepi32_epi64(_mm256_extracti128_si256(one_kh_shift_epi32,0))),
                                             _mm256_cvtepi32_epi64(_mm256_extracti128_si256(fifteen_kh_epi32,0)));
         __m256i mask_kh_lo_epi64 = _mm256_cmpeq_epi64( oh_lo_epi64, const_0_epi64);
         __m256i tmp_kh_lo_epi64 = blend(const_32768_epi64, tmp_kh_lo_cond2_epi64, mask_kh_lo_epi64);
         __m256i tmp_kh_hi_cond2_epi64 = _mm256_mul_epi32(                  _mm256_cvtepi32_epi64(_mm256_extracti128_si256(div_lookup_kh_epi32,1)),
                                                           _mm256_mul_epi32(th_hi_epi64,
                                                                            _mm256_cvtepi32_epi64 (_mm256_extracti128_si256(kh_sign_epi32,1))));
         tmp_kh_hi_cond2_epi64 = sra_epi64(_mm256_add_epi64(tmp_kh_hi_cond2_epi64,
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(one_kh_shift_epi32,1))),
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(fifteen_kh_epi32,1)));
         __m256i mask_kh_hi_epi64 = _mm256_cmpeq_epi64( oh_hi_epi64, const_0_epi64);
         __m256i tmp_kh_hi_epi64 = blend(const_32768_epi64, tmp_kh_hi_cond2_epi64, mask_kh_hi_epi64);
          // tmp_kv as int64
         __m256i div_lookup_kv_epi32 = _mm256_i32gather_epi32(adm_div_lookup, _mm256_add_epi32(kv_msb_epi32, const_32768_epi32), 4);
         __m256i one_kv_shift_epi32 = _mm256_sllv_epi32(const_1_epi32, _mm256_add_epi32(const_14_epi32, kv_shift_epi32));
         __m256i fifteen_kv_epi32 = _mm256_add_epi32(const_15_epi32, kv_shift_epi32);
         __m256i tmp_kv_lo_cond2_epi64 = _mm256_mul_epi32(                  _mm256_cvtepi32_epi64(_mm256_extracti128_si256(div_lookup_kv_epi32,0)),
                                                           _mm256_mul_epi32(tv_lo_epi64,
                                                                            _mm256_cvtepi32_epi64 (_mm256_extracti128_si256(kv_sign_epi32,0))));
         tmp_kv_lo_cond2_epi64 = sra_epi64(_mm256_add_epi64(tmp_kv_lo_cond2_epi64,
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(one_kv_shift_epi32,0))),
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(fifteen_kv_epi32,0)));
         __m256i mask_kv_lo_epi64 = _mm256_cmpeq_epi64( ov_lo_epi64, const_0_epi64);
         __m256i tmp_kv_lo_epi64 = blend(const_32768_epi64, tmp_kv_lo_cond2_epi64, mask_kv_lo_epi64);
         __m256i tmp_kv_hi_cond2_epi64 = _mm256_mul_epi32(                  _mm256_cvtepi32_epi64(_mm256_extracti128_si256(div_lookup_kv_epi32,1)),
                                                           _mm256_mul_epi32(tv_hi_epi64,
                                                                            _mm256_cvtepi32_epi64 (_mm256_extracti128_si256(kv_sign_epi32,1))));
         tmp_kv_hi_cond2_epi64 = sra_epi64(_mm256_add_epi64(tmp_kv_hi_cond2_epi64,
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(one_kv_shift_epi32,1))),
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(fifteen_kv_epi32,1)));
         __m256i mask_kv_hi_epi64 = _mm256_cmpeq_epi64( ov_hi_epi64, const_0_epi64);
         __m256i tmp_kv_hi_epi64 = blend(const_32768_epi64, tmp_kv_hi_cond2_epi64, mask_kv_hi_epi64);
         // tmp_kd as int64
         __m256i div_lookup_kd_epi32 = _mm256_i32gather_epi32(adm_div_lookup, _mm256_add_epi32(kd_msb_epi32, const_32768_epi32), 4);
         __m256i one_kd_shift_epi32 = _mm256_sllv_epi32(const_1_epi32, _mm256_add_epi32(const_14_epi32, kd_shift_epi32));
         __m256i fifteen_kd_epi32 = _mm256_add_epi32(const_15_epi32, kd_shift_epi32);
         __m256i tmp_kd_lo_cond2_epi64 = _mm256_mul_epi32(                  _mm256_cvtepi32_epi64(_mm256_extracti128_si256(div_lookup_kd_epi32,0)),
                                                           _mm256_mul_epi32(td_lo_epi64,
                                                                            _mm256_cvtepi32_epi64 (_mm256_extracti128_si256(kd_sign_epi32,0))));
         tmp_kd_lo_cond2_epi64 = sra_epi64(_mm256_add_epi64(tmp_kd_lo_cond2_epi64,
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(one_kd_shift_epi32,0))),
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(fifteen_kd_epi32,0)));
         __m256i mask_kd_lo_epi64 = _mm256_cmpeq_epi64( od_lo_epi64, const_0_epi64);
         __m256i tmp_kd_lo_epi64 = blend(const_32768_epi64, tmp_kd_lo_cond2_epi64, mask_kd_lo_epi64);
         __m256i tmp_kd_hi_cond2_epi64 = _mm256_mul_epi32(                  _mm256_cvtepi32_epi64(_mm256_extracti128_si256(div_lookup_kd_epi32,1)),
                                                           _mm256_mul_epi32(td_hi_epi64,
                                                                            _mm256_cvtepi32_epi64 (_mm256_extracti128_si256(kd_sign_epi32,1))));
         tmp_kd_hi_cond2_epi64 = sra_epi64(_mm256_add_epi64(tmp_kd_hi_cond2_epi64,
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(one_kd_shift_epi32,1))),
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(fifteen_kd_epi32,1)));
         __m256i mask_kd_hi_epi64 = _mm256_cmpeq_epi64( od_hi_epi64, const_0_epi64);
         __m256i tmp_kd_hi_epi64 = blend(const_32768_epi64, tmp_kd_hi_cond2_epi64, mask_kd_hi_epi64);

         // kh as int64
         __m256i kh_lo_epi64 = blend(const_32768_epi64, tmp_kh_lo_epi64, _mm256_cmpgt_epi64( tmp_kh_lo_epi64, const_32768_epi64));
         kh_lo_epi64 = blend(const_0_epi64, kh_lo_epi64, _mm256_cmpgt_epi64( const_0_epi64, tmp_kh_lo_epi64));
         __m256i kh_hi_epi64 = blend(const_32768_epi64, tmp_kh_hi_epi64, _mm256_cmpgt_epi64( tmp_kh_hi_epi64, const_32768_epi64));
         kh_hi_epi64 = blend(const_0_epi64, kh_hi_epi64, _mm256_cmpgt_epi64( const_0_epi64, tmp_kh_hi_epi64));
         // kv as int64
         __m256i kv_lo_epi64 = blend(const_32768_epi64, tmp_kv_lo_epi64, _mm256_cmpgt_epi64( tmp_kv_lo_epi64, const_32768_epi64));
         kv_lo_epi64 = blend(const_0_epi64, kv_lo_epi64, _mm256_cmpgt_epi64( const_0_epi64, tmp_kv_lo_epi64));
         __m256i kv_hi_epi64 = blend(const_32768_epi64, tmp_kv_hi_epi64, _mm256_cmpgt_epi64( tmp_kv_hi_epi64, const_32768_epi64));
         kv_hi_epi64 = blend(const_0_epi64, kv_hi_epi64, _mm256_cmpgt_epi64( const_0_epi64, tmp_kv_hi_epi64));
         // kd as int64
         __m256i kd_lo_epi64 = blend(const_32768_epi64, tmp_kd_lo_epi64, _mm256_cmpgt_epi64( tmp_kd_lo_epi64, const_32768_epi64));
         kd_lo_epi64 = blend(const_0_epi64, kd_lo_epi64, _mm256_cmpgt_epi64( const_0_epi64, tmp_kd_lo_epi64));
         __m256i kd_hi_epi64 = blend(const_32768_epi64, tmp_kd_hi_epi64, _mm256_cmpgt_epi64( tmp_kd_hi_epi64, const_32768_epi64));
         kd_hi_epi64 = blend(const_0_epi64, kd_hi_epi64, _mm256_cmpgt_epi64( const_0_epi64, tmp_kd_hi_epi64));

         // rst convert 64 -> 32 is done in scalar
         // rst_h (int32_t)
         __m256i rst_h_lo_epi64 = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(kh_lo_epi64, oh_lo_epi64), const_16384_epi64), 15);
         __m256i rst_h_hi_epi64 = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(kh_hi_epi64, oh_hi_epi64), const_16384_epi64), 15);
         int64_t tmp_rst_h_c[8];
         _mm256_storeu_si256((__m256i*)(&(tmp_rst_h_c[0])),rst_h_lo_epi64);
         _mm256_storeu_si256((__m256i*)(&(tmp_rst_h_c[4])),rst_h_hi_epi64);
         __m256i rst_h_epi32 = _mm256_setr_epi32((int) tmp_rst_h_c[0], (int) tmp_rst_h_c[1], (int) tmp_rst_h_c[2], (int) tmp_rst_h_c[3],
                                                 (int) tmp_rst_h_c[4], (int) tmp_rst_h_c[5], (int) tmp_rst_h_c[6], (int) tmp_rst_h_c[7]);
         // rst_v (int32_t)
         __m256i rst_v_lo_epi64 = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(kv_lo_epi64, ov_lo_epi64), const_16384_epi64), 15);
         __m256i rst_v_hi_epi64 = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(kv_hi_epi64, ov_hi_epi64), const_16384_epi64), 15);
         int64_t tmp_rst_v_c[8];
         _mm256_storeu_si256((__m256i*)(&(tmp_rst_v_c[0])),rst_v_lo_epi64);
         _mm256_storeu_si256((__m256i*)(&(tmp_rst_v_c[4])),rst_v_hi_epi64);
         __m256i rst_v_epi32 = _mm256_setr_epi32((int) tmp_rst_v_c[0], (int) tmp_rst_v_c[1], (int) tmp_rst_v_c[2], (int) tmp_rst_v_c[3],
                                                 (int) tmp_rst_v_c[4], (int) tmp_rst_v_c[5], (int) tmp_rst_v_c[6], (int) tmp_rst_v_c[7]);
         // rst_d (int32_t)
         __m256i rst_d_lo_epi64 = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(kd_lo_epi64, od_lo_epi64), const_16384_epi64), 15);
         __m256i rst_d_hi_epi64 = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(kd_hi_epi64, od_hi_epi64), const_16384_epi64), 15);
         int64_t tmp_rst_d_c[8];
         _mm256_storeu_si256((__m256i*)(&(tmp_rst_d_c[0])),rst_d_lo_epi64);
         _mm256_storeu_si256((__m256i*)(&(tmp_rst_d_c[4])),rst_d_hi_epi64);
         __m256i rst_d_epi32 = _mm256_setr_epi32((int) tmp_rst_d_c[0], (int) tmp_rst_d_c[1], (int) tmp_rst_d_c[2], (int) tmp_rst_d_c[3],
                                                 (int) tmp_rst_d_c[4], (int) tmp_rst_d_c[5], (int) tmp_rst_d_c[6], (int) tmp_rst_d_c[7]);

	        __m256d adm_gain_d = _mm256_set1_pd(adm_enhn_gain_limit);

        // rst_h min/max as int64
        __m256i rst_h_lo_gain_epi64, rst_h_hi_gain_epi64;
        if (gain_is_int) {
            rst_h_lo_gain_epi64 = _mm256_mul_epi32(rst_h_lo_epi64, gain_epi64);
            rst_h_hi_gain_epi64 = _mm256_mul_epi32(rst_h_hi_epi64, gain_epi64);
        } else {
            __m256d rst_h_lo_gain_pd = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(rst_h_epi32,0)), adm_gain_d);
            __m256d rst_h_hi_gain_pd = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(rst_h_epi32,1)), adm_gain_d);
            // convert double -> 64 done in scalar
            double tmp_rst_h_gain_c[8];
            _mm256_storeu_pd((double*)(&(tmp_rst_h_gain_c[0])),rst_h_lo_gain_pd);
            _mm256_storeu_pd((double*)(&(tmp_rst_h_gain_c[4])),rst_h_hi_gain_pd);
            rst_h_lo_gain_epi64 = _mm256_setr_epi64x((int64_t) tmp_rst_h_gain_c[0], (int64_t) tmp_rst_h_gain_c[1], (int64_t) tmp_rst_h_gain_c[2], (int64_t) tmp_rst_h_gain_c[3]);
            rst_h_hi_gain_epi64 = _mm256_setr_epi64x((int64_t) tmp_rst_h_gain_c[4], (int64_t) tmp_rst_h_gain_c[5], (int64_t) tmp_rst_h_gain_c[6], (int64_t) tmp_rst_h_gain_c[7]);
        }
        __m256i rst_h_min_lo_epi64 = blend( rst_h_lo_gain_epi64, th_lo_epi64, _mm256_cmpgt_epi64(th_lo_epi64, rst_h_lo_gain_epi64));
        __m256i rst_h_min_hi_epi64 = blend( rst_h_hi_gain_epi64, th_hi_epi64, _mm256_cmpgt_epi64(th_hi_epi64, rst_h_hi_gain_epi64));
        __m256i rst_h_max_lo_epi64 = blend( rst_h_lo_gain_epi64, th_lo_epi64, _mm256_cmpgt_epi64(rst_h_lo_gain_epi64, th_lo_epi64));
        __m256i rst_h_max_hi_epi64 = blend( rst_h_hi_gain_epi64, th_hi_epi64, _mm256_cmpgt_epi64(rst_h_hi_gain_epi64, th_hi_epi64));

        // rst_h as int64 to int32 after conditionals
        const __m256i pos_kh_lo = _mm256_and_si256(_mm256_cmpgt_epi64(kh_lo_epi64, const_0_epi64), angle_set_lo);
        const __m256i pos_kh_hi = _mm256_and_si256(_mm256_cmpgt_epi64(kh_hi_epi64, const_0_epi64), angle_set_hi);
        __m256i mask_gt_h_lo_epi64 = _mm256_and_si256(pos_kh_lo, _mm256_cmpgt_epi64(oh_lo_epi64, const_0_epi64));
        __m256i mask_gt_h_hi_epi64 = _mm256_and_si256(pos_kh_hi, _mm256_cmpgt_epi64(oh_hi_epi64, const_0_epi64));
        __m256i mask_lt_h_lo_epi64 = _mm256_and_si256(pos_kh_lo, _mm256_cmpgt_epi64(const_0_epi64, oh_lo_epi64));
        __m256i mask_lt_h_hi_epi64 = _mm256_and_si256(pos_kh_hi, _mm256_cmpgt_epi64(const_0_epi64, oh_hi_epi64));
        rst_h_lo_epi64 = blend(rst_h_min_lo_epi64, rst_h_lo_epi64, mask_gt_h_lo_epi64);
        rst_h_hi_epi64 = blend(rst_h_min_hi_epi64, rst_h_hi_epi64, mask_gt_h_hi_epi64);
        rst_h_lo_epi64 = blend(rst_h_max_lo_epi64, rst_h_lo_epi64, mask_lt_h_lo_epi64);
        rst_h_hi_epi64 = blend(rst_h_max_hi_epi64, rst_h_hi_epi64, mask_lt_h_hi_epi64);
        // convert 64 -> 32 is done in scalar
        int64_t tmp_rst_h_c2[8];
        _mm256_storeu_si256((__m256i*)(&(tmp_rst_h_c2[0])),rst_h_lo_epi64);
        _mm256_storeu_si256((__m256i*)(&(tmp_rst_h_c2[4])),rst_h_hi_epi64);
        rst_h_epi32 = _mm256_setr_epi32((int) tmp_rst_h_c2[0], (int) tmp_rst_h_c2[1], (int) tmp_rst_h_c2[2], (int) tmp_rst_h_c2[3],
                                        (int) tmp_rst_h_c2[4], (int) tmp_rst_h_c2[5], (int) tmp_rst_h_c2[6], (int) tmp_rst_h_c2[7]);

        // rst_v min/max as int64
        __m256i rst_v_lo_gain_epi64, rst_v_hi_gain_epi64;
        if (gain_is_int) {
            rst_v_lo_gain_epi64 = _mm256_mul_epi32(rst_v_lo_epi64, gain_epi64);
            rst_v_hi_gain_epi64 = _mm256_mul_epi32(rst_v_hi_epi64, gain_epi64);
        } else {
            __m256d rst_v_lo_gain_pd = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(rst_v_epi32,0)), adm_gain_d);
            __m256d rst_v_hi_gain_pd = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(rst_v_epi32,1)), adm_gain_d);
            // convert double -> 64 done in scalar
            double tmp_rst_v_gain_c[8];
            _mm256_storeu_pd((double*)(&(tmp_rst_v_gain_c[0])),rst_v_lo_gain_pd);
            _mm256_storeu_pd((double*)(&(tmp_rst_v_gain_c[4])),rst_v_hi_gain_pd);
            rst_v_lo_gain_epi64 = _mm256_setr_epi64x((int64_t) tmp_rst_v_gain_c[0], (int64_t) tmp_rst_v_gain_c[1], (int64_t) tmp_rst_v_gain_c[2], (int64_t) tmp_rst_v_gain_c[3]);
            rst_v_hi_gain_epi64 = _mm256_setr_epi64x((int64_t) tmp_rst_v_gain_c[4], (int64_t) tmp_rst_v_gain_c[5], (int64_t) tmp_rst_v_gain_c[6], (int64_t) tmp_rst_v_gain_c[7]);
        }
        __m256i rst_v_min_lo_epi64 = blend( rst_v_lo_gain_epi64, tv_lo_epi64, _mm256_cmpgt_epi64(tv_lo_epi64, rst_v_lo_gain_epi64));
        __m256i rst_v_min_hi_epi64 = blend( rst_v_hi_gain_epi64, tv_hi_epi64, _mm256_cmpgt_epi64(tv_hi_epi64, rst_v_hi_gain_epi64));
        __m256i rst_v_max_lo_epi64 = blend( rst_v_lo_gain_epi64, tv_lo_epi64, _mm256_cmpgt_epi64(rst_v_lo_gain_epi64, tv_lo_epi64));
        __m256i rst_v_max_hi_epi64 = blend( rst_v_hi_gain_epi64, tv_hi_epi64, _mm256_cmpgt_epi64(rst_v_hi_gain_epi64, tv_hi_epi64));

        // rst_v as int64 to int32 after conditionals
        const __m256i pos_kv_lo = _mm256_and_si256(_mm256_cmpgt_epi64(kv_lo_epi64, const_0_epi64), angle_set_lo);
        const __m256i pos_kv_hi = _mm256_and_si256(_mm256_cmpgt_epi64(kv_hi_epi64, const_0_epi64), angle_set_hi);
        __m256i mask_gt_v_lo_epi64 = _mm256_and_si256(pos_kv_lo, _mm256_cmpgt_epi64(ov_lo_epi64, const_0_epi64));
        __m256i mask_gt_v_hi_epi64 = _mm256_and_si256(pos_kv_hi, _mm256_cmpgt_epi64(ov_hi_epi64, const_0_epi64));
        __m256i mask_lt_v_lo_epi64 = _mm256_and_si256(pos_kv_lo, _mm256_cmpgt_epi64(const_0_epi64, ov_lo_epi64));
        __m256i mask_lt_v_hi_epi64 = _mm256_and_si256(pos_kv_hi, _mm256_cmpgt_epi64(const_0_epi64, ov_hi_epi64));

        rst_v_lo_epi64 = blend(rst_v_min_lo_epi64, rst_v_lo_epi64, mask_gt_v_lo_epi64);
        rst_v_hi_epi64 = blend(rst_v_min_hi_epi64, rst_v_hi_epi64, mask_gt_v_hi_epi64);
        rst_v_lo_epi64 = blend(rst_v_max_lo_epi64, rst_v_lo_epi64, mask_lt_v_lo_epi64);
        rst_v_hi_epi64 = blend(rst_v_max_hi_epi64, rst_v_hi_epi64, mask_lt_v_hi_epi64);
        // convert 64 -> 32 needs done in scalar
        int64_t tmp_rst_v_c2[8];
        _mm256_storeu_si256((__m256i*)(&(tmp_rst_v_c2[0])),rst_v_lo_epi64);
        _mm256_storeu_si256((__m256i*)(&(tmp_rst_v_c2[4])),rst_v_hi_epi64);
        rst_v_epi32 = _mm256_setr_epi32((int) tmp_rst_v_c2[0], (int) tmp_rst_v_c2[1], (int) tmp_rst_v_c2[2], (int) tmp_rst_v_c2[3],
                                        (int) tmp_rst_v_c2[4], (int) tmp_rst_v_c2[5], (int) tmp_rst_v_c2[6], (int) tmp_rst_v_c2[7]);

        // rst_d min/max as int64
        __m256i rst_d_lo_gain_epi64, rst_d_hi_gain_epi64;
        if (gain_is_int) {
            rst_d_lo_gain_epi64 = _mm256_mul_epi32(rst_d_lo_epi64, gain_epi64);
            rst_d_hi_gain_epi64 = _mm256_mul_epi32(rst_d_hi_epi64, gain_epi64);
        } else {
            __m256d rst_d_lo_gain_pd = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(rst_d_epi32,0)), adm_gain_d);
            __m256d rst_d_hi_gain_pd = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(rst_d_epi32,1)), adm_gain_d);
            // convert double -> 64 done in scalar
            double tmp_rst_d_gain_c[8];
            _mm256_storeu_pd((double*)(&(tmp_rst_d_gain_c[0])),rst_d_lo_gain_pd);
            _mm256_storeu_pd((double*)(&(tmp_rst_d_gain_c[4])),rst_d_hi_gain_pd);
            rst_d_lo_gain_epi64 = _mm256_setr_epi64x((int64_t) tmp_rst_d_gain_c[0], (int64_t) tmp_rst_d_gain_c[1], (int64_t) tmp_rst_d_gain_c[2], (int64_t) tmp_rst_d_gain_c[3]);
            rst_d_hi_gain_epi64 = _mm256_setr_epi64x((int64_t) tmp_rst_d_gain_c[4], (int64_t) tmp_rst_d_gain_c[5], (int64_t) tmp_rst_d_gain_c[6], (int64_t) tmp_rst_d_gain_c[7]);
        }
        __m256i rst_d_min_lo_epi64 = blend( rst_d_lo_gain_epi64, td_lo_epi64, _mm256_cmpgt_epi64(td_lo_epi64, rst_d_lo_gain_epi64));
        __m256i rst_d_min_hi_epi64 = blend( rst_d_hi_gain_epi64, td_hi_epi64, _mm256_cmpgt_epi64(td_hi_epi64, rst_d_hi_gain_epi64));
        __m256i rst_d_max_lo_epi64 = blend( rst_d_lo_gain_epi64, td_lo_epi64, _mm256_cmpgt_epi64(rst_d_lo_gain_epi64, td_lo_epi64));
        __m256i rst_d_max_hi_epi64 = blend( rst_d_hi_gain_epi64, td_hi_epi64, _mm256_cmpgt_epi64(rst_d_hi_gain_epi64, td_hi_epi64));

        // rst_d as int64 to int32 after conditionals
        const __m256i pos_kd_lo = _mm256_and_si256(_mm256_cmpgt_epi64(kd_lo_epi64, const_0_epi64), angle_set_lo);
        const __m256i pos_kd_hi = _mm256_and_si256(_mm256_cmpgt_epi64(kd_hi_epi64, const_0_epi64), angle_set_hi);
        __m256i mask_gt_d_lo_epi64 = _mm256_and_si256(pos_kd_lo, _mm256_cmpgt_epi64(od_lo_epi64, const_0_epi64));
        __m256i mask_gt_d_hi_epi64 = _mm256_and_si256(pos_kd_hi, _mm256_cmpgt_epi64(od_hi_epi64, const_0_epi64));
        __m256i mask_lt_d_lo_epi64 = _mm256_and_si256(pos_kd_lo, _mm256_cmpgt_epi64(const_0_epi64, od_lo_epi64));
        __m256i mask_lt_d_hi_epi64 = _mm256_and_si256(pos_kd_hi, _mm256_cmpgt_epi64(const_0_epi64, od_hi_epi64));

        rst_d_lo_epi64 = blend(rst_d_min_lo_epi64, rst_d_lo_epi64, mask_gt_d_lo_epi64);
        rst_d_hi_epi64 = blend(rst_d_min_hi_epi64, rst_d_hi_epi64, mask_gt_d_hi_epi64);
        rst_d_lo_epi64 = blend(rst_d_max_lo_epi64, rst_d_lo_epi64, mask_lt_d_lo_epi64);
        rst_d_hi_epi64 = blend(rst_d_max_hi_epi64, rst_d_hi_epi64, mask_lt_d_hi_epi64);
        // convert 64 -> 32 done in scalar
        int64_t tmp_rst_d_c2[8];
        _mm256_storeu_si256((__m256i*)(&(tmp_rst_d_c2[0])),rst_d_lo_epi64);
        _mm256_storeu_si256((__m256i*)(&(tmp_rst_d_c2[4])),rst_d_hi_epi64);
        rst_d_epi32 = _mm256_setr_epi32((int) tmp_rst_d_c2[0], (int) tmp_rst_d_c2[1], (int) tmp_rst_d_c2[2], (int) tmp_rst_d_c2[3],
                                        (int) tmp_rst_d_c2[4], (int) tmp_rst_d_c2[5], (int) tmp_rst_d_c2[6], (int) tmp_rst_d_c2[7]);

        __m256i th_sub_rst_h_epi32 = _mm256_sub_epi32(th_epi32, rst_h_epi32);
        __m256i tv_sub_rst_v_epi32 = _mm256_sub_epi32(tv_epi32, rst_v_epi32);
        __m256i td_sub_rst_d_epi32 = _mm256_sub_epi32(td_epi32, rst_d_epi32);

        // store
        _mm256_storeu_si256((__m256i*)(r->band_h + dst_row * stride + j), rst_h_epi32);
        _mm256_storeu_si256((__m256i*)(r->band_v + dst_row * stride + j), rst_v_epi32);
        _mm256_storeu_si256((__m256i*)(r->band_d + dst_row * stride + j), rst_d_epi32);
        _mm256_storeu_si256((__m256i*)(a->band_h + dst_row * stride + j), th_sub_rst_h_epi32);
        _mm256_storeu_si256((__m256i*)(a->band_v + dst_row * stride + j), tv_sub_rst_v_epi32);
        _mm256_storeu_si256((__m256i*)(a->band_d + dst_row * stride + j), td_sub_rst_d_epi32);
    }

    for (int j = right_end; j < right; ++j)
    {
        int32_t oh = ref->band_h[src_row * stride + j];
        int32_t ov = ref->band_v[src_row * stride + j];
        int32_t od = ref->band_d[src_row * stride + j];
        int32_t th = dis->band_h[src_row * stride + j];
        int32_t tv = dis->band_v[src_row * stride + j];
        int32_t td = dis->band_d[src_row * stride + j];
        int32_t rst_h, rst_v, rst_d;

        /* Determine if angle between (oh,ov) and (th,tv) is less than 1 degree.
         * Given that u is the angle (oh,ov) and v is the angle (th,tv), this can
         * be done by testing the inequvality.
         *
         * { (u.v.) >= 0 } AND { (u.v)^2 >= cos(1deg)^2 * ||u||^2 * ||v||^2 }
         *
         * Proof:
         *
         * cos(theta) = (u.v) / (||u|| * ||v||)
         *
         * IF u.v >= 0 THEN
         *   cos(theta)^2 = (u.v)^2 / (||u||^2 * ||v||^2)
         *   (u.v)^2 = cos(theta)^2 * ||u||^2 * ||v||^2
         *
         *   IF |theta| < 1deg THEN
         *     (u.v)^2 >= cos(1deg)^2 * ||u||^2 * ||v||^2
         *   END
         * ELSE
         *   |theta| > 90deg
         * END
         */
        ot_dp = (int64_t)oh * th + (int64_t)ov * tv;
        o_mag_sq = (int64_t)oh * oh + (int64_t)ov * ov;
        t_mag_sq = (int64_t)th * th + (int64_t)tv * tv;

// cast to float changes the precision of the convertion, it can change the value of angle_flag
#if 1
        int angle_flag = (((float)ot_dp / 4096.0) >= 0.0f) &&
            (((float)ot_dp / 4096.0) * ((float)ot_dp / 4096.0) >=
                cos_1deg_sq * ((float)o_mag_sq / 4096.0) * ((float)t_mag_sq / 4096.0));
#else
        int angle_flag = (((double)ot_dp / 4096.0) >= 0.0f) &&
            (((double)ot_dp / 4096.0) * ((double)ot_dp / 4096.0) >=
                cos_1deg_sq * ((double)o_mag_sq / 4096.0) * ((double)t_mag_sq / 4096.0));
#endif

        /**
         * Division th/oh is carried using lookup table and converted to multiplication
         * int64 / int32 is converted to multiplication using following method
         * num /den :
         * DenAbs = Abs(den)
         * MSBDen = MSB(DenAbs)     (gives position of first 1 bit form msb side)
         * If (DenAbs < (1 << 15))
         *      Round = (1<<14)
         *      Score = (num *  div_lookup[den] + Round ) >> 15
         * else
         *      RoundD  = (1<< (16 - MSBDen))
         *      Round   = (1<< (14 + (17 - MSBDen))
         *      Score   = (num * div_lookup[(DenAbs + RoundD )>>(17 - MSBDen)]*sign(Denominator) + Round)
         *                  >> ((15 + (17 - MSBDen))
         */

        int32_t kh_shift = 0;
        int32_t kv_shift = 0;
        int32_t kd_shift = 0;

        uint32_t abs_oh = abs(oh);
        uint32_t abs_ov = abs(ov);
        uint32_t abs_od = abs(od);

        int8_t kh_sign = (oh < 0 ? -1 : 1);
        int8_t kv_sign = (ov < 0 ? -1 : 1);
        int8_t kd_sign = (od < 0 ? -1 : 1);

        uint16_t kh_msb = (abs_oh < (32768) ? abs_oh : get_best15_from32(abs_oh, &kh_shift));
        uint16_t kv_msb = (abs_ov < (32768) ? abs_ov : get_best15_from32(abs_ov, &kv_shift));
        uint16_t kd_msb = (abs_od < (32768) ? abs_od : get_best15_from32(abs_od, &kd_shift));

        int64_t tmp_kh = (oh == 0) ? 32768 : (((int64_t)adm_div_lookup[kh_msb + 32768] * th)*(kh_sign) +
            (1 << (14 + kh_shift))) >> (15 + kh_shift);
        int64_t tmp_kv = (ov == 0) ? 32768 : (((int64_t)adm_div_lookup[kv_msb + 32768] * tv)*(kv_sign) +
            (1 << (14 + kv_shift))) >> (15 + kv_shift);
        int64_t tmp_kd = (od == 0) ? 32768 : (((int64_t)adm_div_lookup[kd_msb + 32768] * td)*(kd_sign) +
            (1 << (14 + kd_shift))) >> (15 + kd_shift);

        int64_t kh = tmp_kh < 0 ? 0 : (tmp_kh > 32768 ? 32768 : tmp_kh);
        int64_t kv = tmp_kv < 0 ? 0 : (tmp_kv > 32768 ? 32768 : tmp_kv);
        int64_t kd = tmp_kd < 0 ? 0 : (tmp_kd > 32768 ? 32768 : tmp_kd);

        rst_h = ((kh * oh) + 16384) >> 15;
        rst_v = ((kv * ov) + 16384) >> 15;
        rst_d = ((kd * od) + 16384) >> 15;
#if 1
        const float rst_h_f = ((float)kh / 32768) * ((float)oh / 64);
        const float rst_v_f = ((float)kv / 32768) * ((float)ov / 64);
        const float rst_d_f = ((float)kd / 32768) * ((float)od / 64);
#else
        const double rst_h_f = ((double)kh / 32768) * ((double)oh / 64);
        const double rst_v_f = ((double)kv / 32768) * ((double)ov / 64);
        const double rst_d_f = ((double)kd / 32768) * ((double)od / 64);

#endif

        if (angle_flag && (rst_h_f > 0.)) rst_h = MIN((rst_h * adm_enhn_gain_limit), th);
        if (angle_flag && (rst_h_f < 0.)) rst_h = MAX((rst_h * adm_enhn_gain_limit), th);

        if (angle_flag && (rst_v_f > 0.)) rst_v = MIN(rst_v * adm_enhn_gain_limit, tv);
        if (angle_flag && (rst_v_f < 0.)) rst_v = MAX(rst_v * adm_enhn_gain_limit, tv);

        if (angle_flag && (rst_d_f > 0.)) rst_d = MIN(rst_d * adm_enhn_gain_limit, td);
        if (angle_flag && (rst_d_f < 0.)) rst_d = MAX(rst_d * adm_enhn_gain_limit, td);

        r->band_h[dst_row * stride + j] = rst_h;
        r->band_v[dst_row * stride + j] = rst_v;
        r->band_d[dst_row * stride + j] = rst_d;
        a->band_h[dst_row * stride + j] = th - rst_h;
        a->band_v[dst_row * stride + j] = tv - rst_v;
        a->band_d[dst_row * stride + j] = td - rst_d;
    }

}

/*
 * lambda = 0 (finest scale), 1, 2, 3 (coarsest scale);
 * theta = 0 (ll), 1 (lh - vertical), 2 (hh - diagonal), 3(hl - horizontal).
 */
static inline void adm_cm_row_sum_avx2(int32_t *dst, int16_t *const flt[3], int row, int stride, int col0, int n)
{
    const size_t off = (size_t)row * stride + col0;
    int p = 0;
    for (; p + 8 <= n; p += 8) {
        __m256i sum = _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(flt[0] + off + p))),
                                       _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(flt[1] + off + p))));
        sum = _mm256_add_epi32(sum, _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(flt[2] + off + p))));
        _mm256_storeu_si256((__m256i *)(dst + p), sum);
    }
    for (; p < n; p++)
        dst[p] = flt[0][off + p] + flt[1][off + p] + flt[2][off + p];
}

static inline void adm_cm_centre_avx2(int32_t *dst, int16_t *const ang[3], int16_t *const flt[3], int row, int stride,
                                      int col0, int n)
{
    const size_t off = (size_t)row * stride + col0;
    const __m256i one_by_15 = _mm256_set1_epi32(ONE_BY_15);
    const __m256i round = _mm256_set1_epi32(2048);
    int p = 0;
    for (; p + 8 <= n; p += 8) {
        __m256i acc = _mm256_setzero_si256();
        for (int b = 0; b < 3; b++) {
            __m256i a = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(ang[b] + off + p)));
            const __m256i f = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(flt[b] + off + p)));
            a = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(a), one_by_15), round), 12);
            acc = _mm256_add_epi32(acc, _mm256_sub_epi32(a, f));
        }
        _mm256_storeu_si256((__m256i *)(dst + p), acc);
    }
    for (; p < n; p++) {
        int32_t c = 0;
        for (int b = 0; b < 3; b++)
            c += (int16_t)(((ONE_BY_15 * abs((int32_t)ang[b][off + p])) + 2048) >> 12) - flt[b][off + p];
        dst[p] = c;
    }
}

static inline void adm_cm_csf_chunk8_avx2(__m256i *sum_out, __m256i *cen_out, int16_t *const dec[3],
                                          const uint16_t rfactor[3], size_t off)
{
    static const int32_t add_k[3] = { 16384, 16384, 65535 };
    static const int shift_k[3] = { 15, 15, 17 };
    const __m256i kone_by_30 = _mm256_set1_epi32(ONE_BY_30);
    const __m256i round = _mm256_set1_epi32(2048);
    __m256i sum = _mm256_setzero_si256();
    __m256i cen = _mm256_setzero_si256();
    for (int b = 0; b < 3; b++) {
        __m256i v = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(dec[b] + off)));
        v = _mm256_mullo_epi32(v, _mm256_set1_epi32(rfactor[b]));
        v = _mm256_sra_epi32(_mm256_add_epi32(v, _mm256_set1_epi32(add_k[b])), _mm_cvtsi32_si128(shift_k[b]));
        const __m256i c = _mm256_srai_epi32(_mm256_slli_epi32(v, 16), 16);
        const __m256i m1 = _mm256_abs_epi32(_mm256_madd_epi16(c, kone_by_30));
        const __m256i flt = _mm256_srai_epi32(_mm256_slli_epi32(_mm256_srai_epi32(_mm256_add_epi32(m1, round), 12), 16), 16);
        const __m256i rnd = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(m1, m1), round), 12);
        sum = _mm256_add_epi32(sum, flt);
        cen = _mm256_add_epi32(cen, _mm256_sub_epi32(rnd, flt));
    }
    *sum_out = sum;
    *cen_out = cen;
}

#define ADM_CM_CSF16_MAX 10000
static inline bool adm_cm_csf_chunk16_avx2(__m256i sum_out[2], __m256i cen_out[2], int16_t *const dec[3],
                                           const uint16_t rfactor[3], size_t off)
{
    __m256i sum = _mm256_setzero_si256();
    __m256i cen = _mm256_setzero_si256();
    __m256i umax = _mm256_setzero_si256();
    for (int b = 0; b < 3; b++) {
        const __m256i x = _mm256_loadu_si256((const __m256i *)(dec[b] + off));
        const __m256i r = _mm256_set1_epi16((int16_t) rfactor[b]);
        const int wide = rfactor[b] >= 32768;
        __m256i c;
        if (b < 2) {
            c = _mm256_mulhrs_epi16(x, r);
            if (wide) c = _mm256_add_epi16(c, _mm256_add_epi16(x, x));
        } else {
            __m256i t = _mm256_mulhi_epi16(x, r);
            const __m256i lo = _mm256_mullo_epi16(x, r);
            t = _mm256_add_epi16(t, _mm256_add_epi16(_mm256_cmpeq_epi16(lo, _mm256_setzero_si256()),
                                                     _mm256_set1_epi16(1)));
            if (wide) t = _mm256_add_epi16(t, x);
            c = _mm256_srai_epi16(t, 1);
        }
        const __m256i u = _mm256_abs_epi16(c);
        umax = _mm256_max_epu16(umax, u);
        const __m256i q1 = _mm256_mulhrs_epi16(u, _mm256_set1_epi16(ADM_CSF16_FLT_FRAC));
        const __m256i q2 = _mm256_mulhrs_epi16(u, _mm256_set1_epi16(ADM_CSF16_RND_FRAC));
        sum = _mm256_add_epi16(sum, _mm256_add_epi16(u, q1));
        cen = _mm256_add_epi16(cen, _mm256_sub_epi16(_mm256_add_epi16(u, q2), q1));
    }
    const __m256i over = _mm256_subs_epu16(umax, _mm256_set1_epi16(ADM_CM_CSF16_MAX));
    if (!_mm256_testz_si256(over, over))
        return false;
    sum_out[0] = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum));
    sum_out[1] = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum, 1));
    cen_out[0] = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(cen));
    cen_out[1] = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(cen, 1));
    return true;
}

static inline void adm_cm_row_csf_avx2(int32_t *sum_dst, int32_t *cen_dst, int16_t *const dec[3],
                                       const uint16_t rfactor[3], int row, int stride, int col0, int n,
                                       const int32_t *t_a, const int32_t *t_b, int32_t *t_dst)
{
    static const int32_t add_k[3] = { 16384, 16384, 65535 };
    static const int shift_k[3] = { 15, 15, 17 };
    const size_t off = (size_t)row * stride + col0;
    int p = 0;
    for (; p + 8 <= n; p += 16) {
        const int nv = p + 16 <= n ? 2 : 1;
        __m256i sum[2], cen[2];
        if (nv == 1 || !adm_cm_csf_chunk16_avx2(sum, cen, dec, rfactor, off + p)) {
            for (int v = 0; v < nv; v++)
                adm_cm_csf_chunk8_avx2(&sum[v], &cen[v], dec, rfactor, off + p + 8 * v);
        }
        for (int v = 0; v < nv; v++) {
            const int q = p + 8 * v;
            _mm256_storeu_si256((__m256i *)(sum_dst + q), sum[v]);
            if (cen_dst)
                _mm256_storeu_si256((__m256i *)(cen_dst + q), cen[v]);
            if (t_dst) {
                const __m256i t = _mm256_add_epi32(_mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(t_a + q)),
                                                                    _mm256_loadu_si256((const __m256i *)(t_b + q))), sum[v]);
                _mm256_storeu_si256((__m256i *)(t_dst + q), t);
            }
        }
        if (nv == 1)
            p -= 8;
    }
    if (p < n && n >= 8) {
        const int q = n - 8;
        __m256i sum, cen;
        adm_cm_csf_chunk8_avx2(&sum, &cen, dec, rfactor, off + q);
        _mm256_storeu_si256((__m256i *)(sum_dst + q), sum);
        if (cen_dst)
            _mm256_storeu_si256((__m256i *)(cen_dst + q), cen);
        if (t_dst) {
            const __m256i t = _mm256_add_epi32(_mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(t_a + q)),
                                                                _mm256_loadu_si256((const __m256i *)(t_b + q))), sum);
            _mm256_storeu_si256((__m256i *)(t_dst + q), t);
        }
        p = n;
    }
    for (; p < n; p++) {
        int32_t sum = 0, cen = 0;
        for (int b = 0; b < 3; b++) {
            const int32_t dst_val = rfactor[b] * (int32_t)dec[b][off + p];
            const int32_t a = abs((int32_t)(int16_t)((dst_val + add_k[b]) >> shift_k[b]));
            const int16_t flt = (int16_t)(((ONE_BY_30 * a) + 2048) >> 12);
            sum += flt;
            cen += (int16_t)(((ONE_BY_15 * a) + 2048) >> 12) - flt;
        }
        sum_dst[p] = sum;
        if (cen_dst)
            cen_dst[p] = cen;
        if (t_dst)
            t_dst[p] = t_a[p] + t_b[p] + sum;
    }
}

static inline void adm_cm_row_csf_avx2_edge(int32_t *sum_dst, int32_t *cen_dst, int16_t *const dec[3],
                                            const uint16_t rfactor[3], int row, int stride, int col0, int n,
                                            const int32_t *t_a, const int32_t *t_b, int32_t *t_dst, bool pad)
{
    const int l = pad;
    adm_cm_row_csf_avx2(sum_dst + l, cen_dst ? cen_dst + l : NULL, dec, rfactor, row, stride, col0 + l, n - 2 * l,
                        t_a ? t_a + l : NULL, t_b ? t_b + l : NULL, t_dst ? t_dst + l : NULL);
    if (pad) {
        sum_dst[0] = sum_dst[2];
        sum_dst[n - 1] = sum_dst[n - 2];
        if (cen_dst) { cen_dst[0] = cen_dst[2]; cen_dst[n - 1] = cen_dst[n - 2]; }
        if (t_dst) { t_dst[0] = t_dst[2]; t_dst[n - 1] = t_dst[n - 2]; }
    }
}

static FORCE_INLINE void
adm_dwt_decouple_cm_avx2_impl(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2],
        const int n_vd, float num[2], float aim[2])
{
    const int np = 2 * n_vd;
#define CM_BLOCK8(KEEP) { \
\
                const int col = start_col + q; \
                for (int p = 0; p < np; p++) { \
                    __m256i xh_256 = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(x_src[p & 1]->band_h + ADM_RING_ROW(i) * src_stride + col))); \
                    __m256i xv_256 = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(x_src[p & 1]->band_v + ADM_RING_ROW(i) * src_stride + col))); \
                    __m256i xd_256 = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(x_src[p & 1]->band_d + ADM_RING_ROW(i) * src_stride + col))); \
                    xh_256 = _mm256_mullo_epi32(xh_256, i_rfactor_v[p >> 1][0]); \
                    xv_256 = _mm256_mullo_epi32(xv_256, i_rfactor_v[p >> 1][1]); \
                    xd_256 = _mm256_mullo_epi32(xd_256, i_rfactor_v[p >> 1][2]); \
                    xh_256 = _mm256_and_si256(xh_256, KEEP); \
                    xv_256 = _mm256_and_si256(xv_256, KEEP); \
                    xd_256 = _mm256_and_si256(xd_256, KEEP); \
\
                    __m256i thr_256 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(t_row[p] + q)), \
                                                       _mm256_loadu_si256((const __m256i *)(t_row[p] + q + 1))); \
                    thr_256 = _mm256_add_epi32(thr_256, _mm256_loadu_si256((const __m256i *)(t_row[p] + q + 2))); \
                    thr_256 = _mm256_add_epi32(thr_256, _mm256_loadu_si256((const __m256i *)(cen_cur[p] + q + 1))); \
\
                    ADM_CM_ACCUM_ROUND_avx256(xh_256, thr_256, shift_xhsub, xh_sq, add_shift_xhsq, shift_xhsq, val, \
                                    add_shift_xhcub, shift_xhcub, acc_lo[p][0], acc_hi[p][0]); \
                    ADM_CM_ACCUM_ROUND_avx256(xv_256, thr_256, shift_xvsub, xv_sq, add_shift_xvsq, shift_xvsq, val, \
                                    add_shift_xvcub, shift_xvcub, acc_lo[p][1], acc_hi[p][1]); \
                    ADM_CM_ACCUM_ROUND_avx256(xd_256, thr_256, shift_xdsub, xd_sq, add_shift_xdsq, shift_xdsq, val, \
                                    add_shift_xdcub, shift_xdcub, acc_lo[p][2], acc_hi[p][2]); \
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

    /* The computation of the scales is not required for the regions which lie
     * outside the frame borders
     */
    int left = w * ADM_BORDER_FACTOR - 0.5;
    int top = h * ADM_BORDER_FACTOR - 0.5;
    int right = w - left;
    int bottom = h - top;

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

    int32_t xh, xv, xd, thr;
    int32_t xh_sq, xv_sq, xd_sq;
    int64_t val;
    int64_t accum[4][3] = { { 0 } };

    __m256i i_rfactor_v[2][3];
    for (int vd = 0; vd < 2; vd++)
        for (int k = 0; k < 3; k++)
            i_rfactor_v[vd][k] = _mm256_set1_epi32(i_rfactor[vd][k]);

    const int n_out = end_col - start_col;
    const int n_vec = n_out & ~7;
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
        adm_decouple_avx2_row(buf, ADM_RING_ROW(r), ADM_RING_ROW(r), dec_left, dec_right, src_stride, buf->enhn_gain_limit, buf->div_lookup); \
        if ((r) >= top && (r) < bottom) { \
            uint64_t ds[3]; \
            adm_csf_den_scale_avx2_row(&buf->ref_dwt2, ADM_RING_ROW(r), left, right, src_stride, ds); \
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
                adm_cm_row_csf_avx2_edge(row_sum[p][0], NULL, csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(start_row - 1), src_stride, start_col - 1, n_t,
                               NULL, NULL, NULL, edge_c);
            adm_cm_row_csf_avx2_edge(row_sum[p][1], cen_cur[p], csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(start_row), src_stride, start_col - 1, n_t,
                               NULL, NULL, NULL, edge_c);
        }

        for (int i = start_row; i < end_row; ++i) {
            const bool last = edge_r && i == h - 1;
            if (!last)
                DEC_ROW(i + 1);
            __m256i acc_lo[4][3], acc_hi[4][3];
            int64_t inner[4][3] = { { 0 } };
            for (int p = 0; p < np; p++) {
                for (int k = 0; k < 3; k++)
                    acc_lo[p][k] = acc_hi[p][k] = _mm256_setzero_si256();
                if (last || (edge_r && i == 0)) {
                    if (last) {
                        memcpy(row_sum[p][2], row_sum[p][1], n_t * sizeof(int32_t));
                    } else {
                        adm_cm_row_csf_avx2_edge(row_sum[p][2], cen_next[p], csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(i + 1), src_stride, start_col - 1, n_t, NULL, NULL, NULL, edge_c);
                        memcpy(row_sum[p][0], row_sum[p][2], n_t * sizeof(int32_t));
                    }
                    for (int q = 0; q < n_t; q++)
                        t_row[p][q] = row_sum[p][0][q] + row_sum[p][1][q] + row_sum[p][2][q];
                } else {
                    adm_cm_row_csf_avx2_edge(row_sum[p][2], cen_next[p], csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(i + 1), src_stride, start_col - 1, n_t,
                                    row_sum[p][0], row_sum[p][1], t_row[p], edge_c);
                }
            }

            {
                const __m256i all = _mm256_set1_epi32(-1);
                for (int q = 0; q < n_vec; q += 8)
                    CM_BLOCK8(all)
            }
            int q_scalar = n_vec;
            if (n_vec < n_out && n_out >= 8) {
                const int q = n_out - 8;
                const __m256i keep = _mm256_cmpgt_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                                        _mm256_set1_epi32(7 - (n_out - n_vec)));
                CM_BLOCK8(keep)
                q_scalar = n_out;
            }
#undef CM_BLOCK8
            for (int q = q_scalar; q < n_out; q++) {
                const int j = start_col + q;
                for (int p = 0; p < np; p++) {
                    xh = x_src[p & 1]->band_h[ADM_RING_ROW(i) * src_stride + j] * i_rfactor[p >> 1][0];
                    xv = x_src[p & 1]->band_v[ADM_RING_ROW(i) * src_stride + j] * i_rfactor[p >> 1][1];
                    xd = x_src[p & 1]->band_d[ADM_RING_ROW(i) * src_stride + j] * i_rfactor[p >> 1][2];
                    thr = t_row[p][q] + t_row[p][q + 1] + t_row[p][q + 2] + cen_cur[p][q + 1];

                    ADM_CM_ACCUM_ROUND(xh, thr, shift_xhsub, xh_sq, add_shift_xhsq, shift_xhsq, val,
                                       add_shift_xhcub, shift_xhcub, inner[p][0]);
                    ADM_CM_ACCUM_ROUND(xv, thr, shift_xvsub, xv_sq, add_shift_xvsq, shift_xvsq, val,
                                       add_shift_xvcub, shift_xvcub, inner[p][1]);
                    ADM_CM_ACCUM_ROUND(xd, thr, shift_xdsub, xd_sq, add_shift_xdsq, shift_xdsq, val,
                                       add_shift_xdcub, shift_xdcub, inner[p][2]);
                }
            }

            for (int p = 0; p < np; p++) {
                for (int k = 0; k < 3; k++) {
                    const __m256i lo = _mm256_add_epi64(acc_lo[p][k], acc_hi[p][k]);
                    const __m128i r2 = _mm_add_epi64(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
                    accum[p][k] += (inner[p][k] + mm_hadd_epi64(r2) + add_shift_inner_accum) >> shift_inner_accum;
                }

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
        const double nw = (p & 1) ? 0.0 : csf[p >> 1]->noise_weight;
        const int64_t accum_h = accum[p][0], accum_v = accum[p][1], accum_d = accum[p][2];
        float f_accum_h = (float)((float)accum_h / pow(2, (52 - shift_xhcub - shift_inner_accum)));
        float f_accum_v = (float)(accum_v / pow(2, (52 - shift_xvcub - shift_inner_accum)));
        float f_accum_d = (float)(accum_d / pow(2, (57 - shift_xdcub - shift_inner_accum)));

        float num_scale_h = powf(f_accum_h, 1.0f / 3.0f) + powf((bottom - top) *
                            (right - left) * nw, 1.0f / 3.0f);
        float num_scale_v = powf(f_accum_v, 1.0f / 3.0f) + powf((bottom - top) *
                            (right - left) * nw, 1.0f / 3.0f);
        float num_scale_d = powf(f_accum_d, 1.0f / 3.0f) + powf((bottom - top) *
                            (right - left) * nw, 1.0f / 3.0f);

        score[p] = (num_scale_h + num_scale_v + num_scale_d);
    }
    for (int v = 0; v < n_vd; v++) {
        num[v] = score[2 * v];
        aim[v] = score[2 * v + 1];
    }
}

void adm_dwt_decouple_cm_avx2(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    if (n_vd == 2)
        adm_dwt_decouple_cm_avx2_impl(buf, w, h, src_stride, csf, 2, num, aim);
    else
        adm_dwt_decouple_cm_avx2_impl(buf, w, h, src_stride, csf, 1, num, aim);
}

static inline void i4_adm_cm_row_sum_avx2(int32_t *dst, int32_t *const flt[3], int row, int stride, int col0, int n)
{
    const size_t off = (size_t)row * stride + col0;
    int p = 0;
    for (; p + 8 <= n; p += 8) {
        __m256i sum = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(flt[0] + off + p)),
                                       _mm256_loadu_si256((const __m256i *)(flt[1] + off + p)));
        sum = _mm256_add_epi32(sum, _mm256_loadu_si256((const __m256i *)(flt[2] + off + p)));
        _mm256_storeu_si256((__m256i *)(dst + p), sum);
    }
    for (; p < n; p++)
        dst[p] = flt[0][off + p] + flt[1][off + p] + flt[2][off + p];
}

static inline void i4_adm_cm_centre_avx2(int32_t *dst, int32_t *const ang[3], int32_t *const flt[3], int row,
                                         int stride, int col0, int n, int32_t add_bef_shift, uint32_t shift)
{
    const size_t off = (size_t)row * stride + col0;
    const __m256i one_by_15 = _mm256_set1_epi64x(I4_ONE_BY_15);
    const __m256i round = _mm256_set1_epi64x(add_bef_shift);
    const __m128i cnt = _mm_cvtsi32_si128((int)shift);
    const __m256i lo32 = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    int p = 0;
    for (; p + 4 <= n; p += 4) {
        __m128i acc = _mm_setzero_si128();
        for (int b = 0; b < 3; b++) {
            const __m128i a32 = _mm_abs_epi32(_mm_loadu_si128((const __m128i *)(ang[b] + off + p)));
            __m256i a = _mm256_cvtepu32_epi64(a32);
            a = _mm256_srl_epi64(_mm256_add_epi64(_mm256_mul_epi32(a, one_by_15), round), cnt);
            const __m128i r = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(a, lo32));
            const __m128i f = _mm_loadu_si128((const __m128i *)(flt[b] + off + p));
            acc = _mm_add_epi32(acc, _mm_sub_epi32(r, f));
        }
        _mm_storeu_si128((__m128i *)(dst + p), acc);
    }
    for (; p < n; p++) {
        int32_t c = 0;
        for (int b = 0; b < 3; b++)
            c += (int32_t)((((int64_t)I4_ONE_BY_15 * abs((int32_t)ang[b][off + p])) + add_bef_shift) >> shift) -
                 flt[b][off + p];
        dst[p] = c;
    }
}

static inline void i4_adm_cm_row_csf_avx2(int32_t *sum_dst, int32_t *cen_dst, int32_t *const dec[3],
                                          const uint32_t rfactor[3], int32_t add_dst, int32_t add_flt, int row,
                                          int stride, int col0, int n)
{
    const size_t off = (size_t)row * stride + col0;
    const __m256i fix_one_by_30 = _mm256_set1_epi64x(143165577);
    const __m256i one_by_15 = _mm256_set1_epi64x(I4_ONE_BY_15);
    const __m256i add_d = _mm256_set1_epi64x(add_dst);
    const __m256i add_f = _mm256_set1_epi64x(add_flt);
    const __m256i lo32 = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const int n_vec_end = n >= 4 ? n : 0;
    for (int pb = 0; pb < n_vec_end; pb += 4) {
        const int p = pb + 4 <= n ? pb : n - 4;
        __m128i sum = _mm_setzero_si128();
        __m128i cen = _mm_setzero_si128();
        for (int b = 0; b < 3; b++) {
            const __m256i src = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(dec[b] + off + p)));
            const __m256i x = _mm256_add_epi64(_mm256_mul_epi32(src, _mm256_set1_epi64x(rfactor[b])), add_d);
            const __m256i v = _mm256_srli_epi64(x, 28);
            const __m128i c32 = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(v, lo32));
            const __m256i a = _mm256_cvtepu32_epi64(_mm_abs_epi32(c32));
            const __m128i flt = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
                _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epu32(a, fix_one_by_30), add_f), 32), lo32));
            const __m128i rnd = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
                _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epu32(a, one_by_15), add_f), 32), lo32));
            sum = _mm_add_epi32(sum, flt);
            cen = _mm_add_epi32(cen, _mm_sub_epi32(rnd, flt));
        }
        _mm_storeu_si128((__m128i *)(sum_dst + p), sum);
        if (cen_dst)
            _mm_storeu_si128((__m128i *)(cen_dst + p), cen);
    }
    for (int p = n_vec_end; p < n; p++) {
        int32_t sum = 0, cen = 0;
        for (int b = 0; b < 3; b++) {
            const int32_t dst_val = (int32_t)(((rfactor[b] * (int64_t)dec[b][off + p]) + add_dst) >> 28);
            const int32_t a = abs(dst_val);
            const int32_t flt = (int32_t)((((int64_t)143165577 * a) + add_flt) >> 32);
            sum += flt;
            cen += (int32_t)((((int64_t)I4_ONE_BY_15 * a) + add_flt) >> 32) - flt;
        }
        sum_dst[p] = sum;
        if (cen_dst)
            cen_dst[p] = cen;
    }
}

static inline void i4_adm_cm_row_csf_avx2_edge(int32_t *sum_dst, int32_t *cen_dst, int32_t *const dec[3],
                                               const uint32_t rfactor[3], int32_t add_dst, int32_t add_flt, int row,
                                               int stride, int col0, int n, bool pad)
{
    const int l = pad;
    i4_adm_cm_row_csf_avx2(sum_dst + l, cen_dst ? cen_dst + l : NULL, dec, rfactor, add_dst, add_flt, row, stride,
                           col0 + l, n - 2 * l);
    if (pad) {
        sum_dst[0] = sum_dst[2];
        sum_dst[n - 1] = sum_dst[n - 2];
        if (cen_dst) { cen_dst[0] = cen_dst[2]; cen_dst[n - 1] = cen_dst[n - 2]; }
    }
}

static FORCE_INLINE void
i4_adm_dwt_decouple_cm_avx2_impl(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2],
        const int n_vd, float num[2], float aim[2])
{
    const int np = 2 * n_vd;
#define CM_BLOCK4(KEEP) { \
\
                const int col = start_col + q; \
                for (int p = 0; p < np; p++) { \
                    __m256i xh_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(x_src[p & 1]->band_h + ADM_RING_ROW(i) * src_stride + col))); \
                    __m256i xv_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(x_src[p & 1]->band_v + ADM_RING_ROW(i) * src_stride + col))); \
                    __m256i xd_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(x_src[p & 1]->band_d + ADM_RING_ROW(i) * src_stride + col))); \
\
                    xh_256 = _mm256_add_epi64(_mm256_mul_epi32(xh_256, rfactor_v[p >> 1][0]), add_shift); \
                    __m256i xh_mask_msb_shift_dst = _mm256_and_si256(mask_msb_shift_dst, _mm256_cmpgt_epi64(_mm256_setzero_si256(), xh_256)); \
                    xh_256 = _mm256_or_si256(_mm256_srli_epi64(xh_256, shift_dst[scale - 1]), xh_mask_msb_shift_dst); \
\
                    xv_256 = _mm256_add_epi64(_mm256_mul_epi32(xv_256, rfactor_v[p >> 1][1]), add_shift); \
                    __m256i xv_mask_msb_shift_dst = _mm256_and_si256(mask_msb_shift_dst, _mm256_cmpgt_epi64(_mm256_setzero_si256(), xv_256)); \
                    xv_256 = _mm256_or_si256(_mm256_srli_epi64(xv_256, shift_dst[scale - 1]), xv_mask_msb_shift_dst); \
\
                    xd_256 = _mm256_add_epi64(_mm256_mul_epi32(xd_256, rfactor_v[p >> 1][2]), add_shift); \
                    __m256i xd_mask_msb_shift_dst = _mm256_and_si256(mask_msb_shift_dst, _mm256_cmpgt_epi64(_mm256_setzero_si256(), xd_256)); \
                    xd_256 = _mm256_or_si256(_mm256_srli_epi64(xd_256, shift_dst[scale - 1]), xd_mask_msb_shift_dst); \
                    xh_256 = _mm256_and_si256(xh_256, KEEP); \
                    xv_256 = _mm256_and_si256(xv_256, KEEP); \
                    xd_256 = _mm256_and_si256(xd_256, KEEP); \
\
                    __m128i thr_128 = _mm_add_epi32(_mm_loadu_si128((const __m128i *)(t_row[p] + q)), \
                                                    _mm_loadu_si128((const __m128i *)(t_row[p] + q + 1))); \
                    thr_128 = _mm_add_epi32(thr_128, _mm_loadu_si128((const __m128i *)(t_row[p] + q + 2))); \
                    thr_128 = _mm_add_epi32(thr_128, _mm_loadu_si128((const __m128i *)(cen_cur[p] + q + 1))); \
                    const __m256i thr_256 = _mm256_cvtepi32_epi64(thr_128); \
\
                    I4_ADM_CM_ACCUM_ROUND_avx256(xh_256, thr_256, shift_sub, xh_sq, add_shift_sq, shift_sq, val, \
                                          add_shift_cub, shift_cub, acc[p][0]); \
                    I4_ADM_CM_ACCUM_ROUND_avx256(xv_256, thr_256, shift_sub, xv_sq, add_shift_sq, shift_sq, val, \
                                          add_shift_cub, shift_cub, acc[p][1]); \
                    I4_ADM_CM_ACCUM_ROUND_avx256(xd_256, thr_256, shift_sub, xd_sq, add_shift_sq, shift_sq, val, \
                                          add_shift_cub, shift_cub, acc[p][2]); \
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

    uint32_t shift_cub = (uint32_t)ceil(log2(w));
    uint32_t add_shift_cub = (uint32_t)pow(2, (shift_cub - 1));

    uint32_t shift_inner_accum = (uint32_t)ceil(log2(h));
    uint32_t add_shift_inner_accum = (uint32_t)pow(2, (shift_inner_accum - 1));

    float final_shift[3] = { pow(2,(45 - shift_cub - shift_inner_accum)),
                             pow(2,(39 - shift_cub - shift_inner_accum)),
                             pow(2,(36 - shift_cub - shift_inner_accum)) };

    __m256i mask_msb_shift_dst = _mm256_set1_epi64x(0xFFFFFFF000000000);

    const int32_t shift_sq = 30;
    const int32_t add_shift_sq = 536870912; //2^29
    const int32_t shift_sub = 0;
    /* The computation of the scales is not required for the regions which lie
     * outside the frame borders
     */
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

    int32_t xh, xv, xd, thr;
    int32_t xh_sq, xv_sq, xd_sq;
    int64_t val;
    int64_t accum[4][3] = { { 0 } };

    __m256i rfactor_v[2][3];
    for (int vd = 0; vd < 2; vd++)
        for (int k = 0; k < 3; k++)
            rfactor_v[vd][k] = _mm256_set1_epi64x(rfactor[vd][k]);

    const int n_out = end_col - start_col;
    const int n_vec = n_out & ~3;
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
        adm_decouple_s123_avx2_row(buf, ADM_RING_ROW(r), ADM_RING_ROW(r), dec_left, dec_right, src_stride, buf->enhn_gain_limit, buf->div_lookup); \
        if ((r) >= top && (r) < bottom) { \
            uint64_t ds[3]; \
            adm_csf_den_s123_avx2_row(&buf->i4_ref_dwt2, scale, ADM_RING_ROW(r), left, right, src_stride, buf->den_shift_cub, ds); \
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
                i4_adm_cm_row_csf_avx2_edge(row_sum[p][0], NULL, csf_dec[p & 1], rfactor[p >> 1], add_bef_shift_dst[scale - 1],
                                   add_bef_shift_flt[scale - 1], ADM_RING_ROW(start_row - 1), src_stride, start_col - 1, n_t, edge_c);
            i4_adm_cm_row_csf_avx2_edge(row_sum[p][1], cen_cur[p], csf_dec[p & 1], rfactor[p >> 1], add_bef_shift_dst[scale - 1],
                                   add_bef_shift_flt[scale - 1], ADM_RING_ROW(start_row), src_stride, start_col - 1, n_t, edge_c);
        }

        const __m256i add_shift = _mm256_set1_epi64x(add_bef_shift_dst[scale - 1]);

        for (int i = start_row; i < end_row; ++i) {
            const bool last = edge_r && i == h - 1;
            if (!last)
                DEC_ROW(i + 1);
            __m256i acc[4][3];
            int64_t inner[4][3] = { { 0 } };
            for (int p = 0; p < np; p++) {
                for (int k = 0; k < 3; k++)
                    acc[p][k] = _mm256_setzero_si256();
                if (last) {
                    memcpy(row_sum[p][2], row_sum[p][1], n_t * sizeof(int32_t));
                } else {
                    i4_adm_cm_row_csf_avx2_edge(row_sum[p][2], cen_next[p], csf_dec[p & 1], rfactor[p >> 1], add_bef_shift_dst[scale - 1],
                                       add_bef_shift_flt[scale - 1], ADM_RING_ROW(i + 1), src_stride, start_col - 1, n_t, edge_c);
                    if (edge_r && i == 0)
                        memcpy(row_sum[p][0], row_sum[p][2], n_t * sizeof(int32_t));
                }
                for (int q = 0; q < n_t; q += 8) {
                    __m256i t = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(row_sum[p][0] + q)),
                                                 _mm256_loadu_si256((const __m256i *)(row_sum[p][1] + q)));
                    t = _mm256_add_epi32(t, _mm256_loadu_si256((const __m256i *)(row_sum[p][2] + q)));
                    _mm256_storeu_si256((__m256i *)(t_row[p] + q), t);
                }
            }

            {
                const __m256i all = _mm256_set1_epi64x(-1);
                for (int q = 0; q < n_vec; q += 4)
                    CM_BLOCK4(all)
            }
            int q_scalar = n_vec;
            if (n_vec < n_out && n_out >= 4) {
                const int q = n_out - 4;
                const __m256i keep = _mm256_cmpgt_epi64(_mm256_setr_epi64x(0, 1, 2, 3),
                                                        _mm256_set1_epi64x(3 - (n_out - n_vec)));
                CM_BLOCK4(keep)
                q_scalar = n_out;
            }
#undef CM_BLOCK4
            for (int q = q_scalar; q < n_out; q++) {
                const int j = start_col + q;
                for (int p = 0; p < np; p++) {
                    xh = (int32_t)((((int64_t)x_src[p & 1]->band_h[ADM_RING_ROW(i) * src_stride + j] * rfactor[p >> 1][0]) +
                        add_bef_shift_dst[scale - 1]) >> shift_dst[scale - 1]);
                    xv = (int32_t)((((int64_t)x_src[p & 1]->band_v[ADM_RING_ROW(i) * src_stride + j] * rfactor[p >> 1][1]) +
                        add_bef_shift_dst[scale - 1]) >> shift_dst[scale - 1]);
                    xd = (int32_t)((((int64_t)x_src[p & 1]->band_d[ADM_RING_ROW(i) * src_stride + j] * rfactor[p >> 1][2]) +
                        add_bef_shift_dst[scale - 1]) >> shift_dst[scale - 1]);
                    thr = t_row[p][q] + t_row[p][q + 1] + t_row[p][q + 2] + cen_cur[p][q + 1];

                    I4_ADM_CM_ACCUM_ROUND(xh, thr, shift_sub, xh_sq, add_shift_sq, shift_sq, val,
                                          add_shift_cub, shift_cub, inner[p][0]);
                    I4_ADM_CM_ACCUM_ROUND(xv, thr, shift_sub, xv_sq, add_shift_sq, shift_sq, val,
                                          add_shift_cub, shift_cub, inner[p][1]);
                    I4_ADM_CM_ACCUM_ROUND(xd, thr, shift_sub, xd_sq, add_shift_sq, shift_sq, val,
                                          add_shift_cub, shift_cub, inner[p][2]);
                }
            }

            for (int p = 0; p < np; p++) {
                for (int k = 0; k < 3; k++) {
                    const __m128i r2 = _mm_add_epi64(_mm256_castsi256_si128(acc[p][k]), _mm256_extracti128_si256(acc[p][k], 1));
                    accum[p][k] += (inner[p][k] + mm_hadd_epi64(r2) + add_shift_inner_accum) >> shift_inner_accum;
                }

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
        const double nw = (p & 1) ? 0.0 : csf[p >> 1]->noise_weight;
        const int64_t accum_h = accum[p][0], accum_v = accum[p][1], accum_d = accum[p][2];
        float f_accum_h = (float)(accum_h / final_shift[scale - 1]);
        float f_accum_v = (float)(accum_v / final_shift[scale - 1]);
        float f_accum_d = (float)(accum_d / final_shift[scale - 1]);

        float num_scale_h = powf(f_accum_h, 1.0f / 3.0f) + powf((bottom - top) * (right - left) * nw, 1.0f / 3.0f);
        float num_scale_v = powf(f_accum_v, 1.0f / 3.0f) + powf((bottom - top) * (right - left) * nw, 1.0f / 3.0f);
        float num_scale_d = powf(f_accum_d, 1.0f / 3.0f) + powf((bottom - top) * (right - left) * nw, 1.0f / 3.0f);

        score[p] = (num_scale_h + num_scale_v + num_scale_d);
    }
    for (int v = 0; v < n_vd; v++) {
        num[v] = score[2 * v];
        aim[v] = score[2 * v + 1];
    }
}

void i4_adm_dwt_decouple_cm_avx2(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    if (n_vd == 2)
        i4_adm_dwt_decouple_cm_avx2_impl(buf, w, h, src_stride, scale, csf, 2, num, aim);
    else
        i4_adm_dwt_decouple_cm_avx2_impl(buf, w, h, src_stride, scale, csf, 1, num, aim);
}

void adm_dwt2_16_avx2_row(const void *src_void, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h,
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

    __m256i f01_lo = _mm256_set1_epi32(filter_lo[0] + ((uint32_t)filter_lo[1] << 16) /* + (1 << 16) */);
    __m256i f23_lo = _mm256_set1_epi32(filter_lo[2] + ((uint32_t)filter_lo[3] << 16) /* + (1 << 16) */);
    __m256i f01_hi = _mm256_set1_epi32(filter_hi[0] + ((uint32_t)filter_hi[1] << 16) + (1 << 16));
    __m256i f23_hi = _mm256_set1_epi32(filter_hi[2] + ((uint32_t)filter_hi[3] << 16) /*+ (1 << 16)*/);

    __m256i  accum0_lo, accum0_hi;

    const int j_vec_end = (w + 1) / 2 - 2 > 1 ? (w + 1) / 2 - 2 : 1;
    int j_done = 1;

    const int j_vend = col_in1 - col_in0 >= 16 ? col_in1 : col_in0;
    {
        const uint16_t *row0 = src + (size_t)ind_y[0][i] * src_stride;
        const uint16_t *row1 = src + (size_t)ind_y[1][i] * src_stride;
        const uint16_t *row2 = src + (size_t)ind_y[2][i] * src_stride;
        const uint16_t *row3 = src + (size_t)ind_y[3][i] * src_stride;
        const int bias16 = buf->bpc == 16;
        const __m256i bias = _mm256_set1_epi16((int16_t)0x8000);
        const int64_t lo_corr = (int64_t)dwt2_db2_coeffs_lo_sum * ((bias16 ? 32768 : 0) - add_shift_VP);
        const __m256i add_vp_lo = _mm256_set1_epi32((int32_t)(uint32_t)(int64_t)(add_shift_VP + lo_corr));
        const __m256i add_vp_hi = _mm256_set1_epi32(add_shift_VP);
        const __m128i shift_vp = _mm_cvtsi32_si128(shift_VP);
        const __m256i f01_lo_v = _mm256_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_lo[1] << 16) | (uint16_t)filter_lo[0]));
        const __m256i f23_lo_v = _mm256_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_lo[3] << 16) | (uint16_t)filter_lo[2]));
        const __m256i f01_hi_v = _mm256_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_hi[1] << 16) | (uint16_t)filter_hi[0]));
        const __m256i f23_hi_v = _mm256_set1_epi32((int32_t)(((uint32_t)(uint16_t)filter_hi[3] << 16) | (uint16_t)filter_hi[2]));
        const int pf = i + 1 < (h + 1) / 2;
        const uint16_t *pf2 = pf ? src + (size_t)ind_y[2][i + 1] * src_stride : row2;
        const uint16_t *pf3 = pf ? src + (size_t)ind_y[3][i + 1] * src_stride : row3;
        for (int jv = col_in0; jv < j_vend; jv += 16) {
            const int j = jv + 16 <= col_in1 ? jv : col_in1 - 16;
            _mm_prefetch((const char *)(pf2 + j), _MM_HINT_T0);
            _mm_prefetch((const char *)(pf3 + j), _MM_HINT_T0);
            __m256i r0 = _mm256_loadu_si256((const __m256i *)(row0 + j));
            __m256i r1 = _mm256_loadu_si256((const __m256i *)(row1 + j));
            __m256i r2 = _mm256_loadu_si256((const __m256i *)(row2 + j));
            __m256i r3 = _mm256_loadu_si256((const __m256i *)(row3 + j));
            if (bias16) {
                r0 = _mm256_xor_si256(r0, bias); r1 = _mm256_xor_si256(r1, bias);
                r2 = _mm256_xor_si256(r2, bias); r3 = _mm256_xor_si256(r3, bias);
            }
            const __m256i p01_lo = _mm256_unpacklo_epi16(r0, r1), p01_hi = _mm256_unpackhi_epi16(r0, r1);
            const __m256i p23_lo = _mm256_unpacklo_epi16(r2, r3), p23_hi = _mm256_unpackhi_epi16(r2, r3);

            __m256i lo_l = _mm256_add_epi32(_mm256_madd_epi16(p01_lo, f01_lo_v), _mm256_madd_epi16(p23_lo, f23_lo_v));
            __m256i lo_h = _mm256_add_epi32(_mm256_madd_epi16(p01_hi, f01_lo_v), _mm256_madd_epi16(p23_hi, f23_lo_v));
            lo_l = _mm256_sra_epi32(_mm256_add_epi32(lo_l, add_vp_lo), shift_vp);
            lo_h = _mm256_sra_epi32(_mm256_add_epi32(lo_h, add_vp_lo), shift_vp);
            _mm256_storeu_si256((__m256i *)(tmplo + j), _mm256_packs_epi32(lo_l, lo_h));

            __m256i hi_l = _mm256_add_epi32(_mm256_madd_epi16(p01_lo, f01_hi_v), _mm256_madd_epi16(p23_lo, f23_hi_v));
            __m256i hi_h = _mm256_add_epi32(_mm256_madd_epi16(p01_hi, f01_hi_v), _mm256_madd_epi16(p23_hi, f23_hi_v));
            hi_l = _mm256_sra_epi32(_mm256_add_epi32(hi_l, add_vp_hi), shift_vp);
            hi_h = _mm256_sra_epi32(_mm256_add_epi32(hi_h, add_vp_hi), shift_vp);
            _mm256_storeu_si256((__m256i *)(tmphi + j), _mm256_packs_epi32(hi_l, hi_h));
        }
    }

    for (int j = j_vend; j < col_in1; ++j) {
        uint16_t u_s0 = src[ind_y[0][i] * src_stride + j];
        uint16_t u_s1 = src[ind_y[1][i] * src_stride + j];
        uint16_t u_s2 = src[ind_y[2][i] * src_stride + j];
        uint16_t u_s3 = src[ind_y[3][i] * src_stride + j];

        accum = 0;
        accum += (int32_t)filter_lo[0] * (int32_t)u_s0;
        accum += (int32_t)filter_lo[1] * (int32_t)u_s1;
        accum += (int32_t)filter_lo[2] * (int32_t)u_s2;
        accum += (int32_t)filter_lo[3] * (int32_t)u_s3;

        /* normalizing is done for range from(0 to N) to (-N/2 to N/2) */
        accum -= (int32_t)dwt2_db2_coeffs_lo_sum * add_shift_VP;

        tmplo[j] = (accum + add_shift_VP) >> shift_VP;

        accum = 0;
        accum += (int32_t)filter_hi[0] * (int32_t)u_s0;
        accum += (int32_t)filter_hi[1] * (int32_t)u_s1;
        accum += (int32_t)filter_hi[2] * (int32_t)u_s2;
        accum += (int32_t)filter_hi[3] * (int32_t)u_s3;

        /* normalizing is done for range from(0 to N) to (-N/2 to N/2) */
        accum -= (int32_t)dwt2_db2_coeffs_hi_sum * add_shift_VP;

        tmphi[j] = (accum + add_shift_VP) >> shift_VP;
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

    for (int jh = 1; jh < j_vec_end; jh += 16) {
        const int j = jh + 16 <= j_vec_end ? jh : j_vec_end - 16;
        if (j < 1)
            break;
        j_done = j + 16;
        int j0 = ind_x[0][j];
        int j2 = ind_x[2][j];
        int j16 = ind_x[0][j + 8];
        int j18 = ind_x[2][j + 8];

        __m256i s0 = _mm256_loadu_si256((__m256i*)(tmplo + j0));
        __m256i s2 = _mm256_loadu_si256((__m256i*)(tmplo + j2));
        __m256i s0_32 = _mm256_loadu_si256((__m256i*)(tmplo + j16));
        __m256i s2_32 = _mm256_loadu_si256((__m256i*)(tmplo + j18));

        accum0_lo = _mm256_setzero_si256();
        accum0_hi = _mm256_setzero_si256();

        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_madd_epi16(s0, f01_lo));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_madd_epi16(s0_32, f01_lo));
        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_madd_epi16(s2, f23_lo));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_madd_epi16(s2_32, f23_lo));

        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_set1_epi32(add_shift_HP));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_set1_epi32(add_shift_HP));

        accum0_lo = _mm256_srai_epi32(accum0_lo, shift_HP);
        accum0_hi = _mm256_srai_epi32(accum0_hi, shift_HP);

        _mm256_storeu_si256((__m256i*)(dst->band_a32 + i * dst_stride + j), accum0_lo);
        _mm256_storeu_si256((__m256i*)(dst->band_a32 + i * dst_stride + j + 8), accum0_hi);

        accum0_lo = _mm256_setzero_si256();
        accum0_hi = _mm256_setzero_si256();

        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_madd_epi16(s0, f01_hi));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_madd_epi16(s0_32, f01_hi));
        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_madd_epi16(s2, f23_hi));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_madd_epi16(s2_32, f23_hi));

        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_set1_epi32(add_shift_HP));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_set1_epi32(add_shift_HP));
        accum0_lo = _mm256_srai_epi32(accum0_lo, shift_HP);
        accum0_hi = _mm256_srai_epi32(accum0_hi, shift_HP);
        accum0_lo = _mm256_packs_epi32(accum0_lo, accum0_hi);
        _mm256_storeu_si256((__m256i*)(dst->band_v + hvd_row * dst_stride + j), _mm256_permute4x64_epi64(accum0_lo, 0xD8));

        s0 = _mm256_loadu_si256((__m256i*)(tmphi + j0));
        s2 = _mm256_loadu_si256((__m256i*)(tmphi + j2));
        s0_32 = _mm256_loadu_si256((__m256i*)(tmphi + j16));
        s2_32 = _mm256_loadu_si256((__m256i*)(tmphi + j18));

        accum0_lo = _mm256_setzero_si256();
        accum0_hi = _mm256_setzero_si256();

        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_madd_epi16(s0, f01_lo));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_madd_epi16(s0_32, f01_lo));
        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_madd_epi16(s2, f23_lo));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_madd_epi16(s2_32, f23_lo));

        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_set1_epi32(add_shift_HP));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_set1_epi32(add_shift_HP));
        accum0_lo = _mm256_srai_epi32(accum0_lo, shift_HP);
        accum0_hi = _mm256_srai_epi32(accum0_hi, shift_HP);
        accum0_lo = _mm256_packs_epi32(accum0_lo, accum0_hi);
        _mm256_storeu_si256((__m256i*)(dst->band_h + hvd_row * dst_stride + j), _mm256_permute4x64_epi64(accum0_lo, 0xD8));

        accum0_lo = _mm256_setzero_si256();
        accum0_hi = _mm256_setzero_si256();

        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_madd_epi16(s0, f01_hi));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_madd_epi16(s0_32, f01_hi));
        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_madd_epi16(s2, f23_hi));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_madd_epi16(s2_32, f23_hi));

        accum0_lo = _mm256_add_epi32(accum0_lo, _mm256_set1_epi32(add_shift_HP));
        accum0_hi = _mm256_add_epi32(accum0_hi, _mm256_set1_epi32(add_shift_HP));
        accum0_lo = _mm256_srai_epi32(accum0_lo, shift_HP);
        accum0_hi = _mm256_srai_epi32(accum0_hi, shift_HP);
        accum0_lo = _mm256_packs_epi32(accum0_lo, accum0_hi);
        _mm256_storeu_si256((__m256i*)(dst->band_d + hvd_row * dst_stride + j), _mm256_permute4x64_epi64(accum0_lo, 0xD8));
    }

    for (int j = j_done; j < (w + 1) / 2; ++j) {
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

void adm_dwt2_s123_combined_avx2_row(const int32_t *i4_ref_scale, const int32_t *i4_curr_dis,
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

const int32_t add_bef_shift_round_VP[3] = { 0, 32768, 32768 };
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
int add_bef_shift_VP = add_bef_shift_round_VP[scale - 1];
int add_bef_shift_HP = add_bef_shift_round_HP[scale - 1];

__m256i mask_msb_shift_VP = _mm256_andnot_si256(_mm256_srli_epi64(_mm256_set1_epi64x(0xFFFFFFFFFFFFFFFF),shift_VP), _mm256_set1_epi8((char)0xFF));
__m256i mask_msb_shift_HP = _mm256_andnot_si256(_mm256_srli_epi64(_mm256_set1_epi64x(0xFFFFFFFFFFFFFFFF),shift_HP), _mm256_set1_epi8((char)0xFF));

__m256i accum_ref_lo_256, accum_ref_hi_256, accum_dis_lo_256, accum_dis_hi_256;
__m256i f0_lo = _mm256_set1_epi64x(filter_lo[0]);
__m256i f1_lo = _mm256_set1_epi64x(filter_lo[1]);
__m256i f2_lo = _mm256_set1_epi64x(filter_lo[2]);
__m256i f3_lo = _mm256_set1_epi64x(filter_lo[3]);

__m256i f0_hi = _mm256_set1_epi64x(filter_hi[0]);
__m256i f1_hi = _mm256_set1_epi64x(filter_hi[1]);
__m256i f2_hi = _mm256_set1_epi64x(filter_hi[2]);
__m256i f3_hi = _mm256_set1_epi64x(filter_hi[3]);
__m256i add_bef_shift_round_VP_256 = _mm256_set1_epi64x(add_bef_shift_round_VP[scale - 1]);
__m256i add_bef_shift_round_HP_256 = _mm256_set1_epi64x(add_bef_shift_round_HP[scale - 1]);

const int j_vec_end = (w + 1) / 2 - 2 > 1 ? (w + 1) / 2 - 2 : 1;
int j_done = 1;

        /* Vertical pass. */
    const int v_end = col_in1 - col_in0 >= 4 ? col_in1 : col_in0;
    for (int jv = col_in0; jv < v_end; jv += 4)
    {
        const int j = jv + 4 <= col_in1 ? jv : col_in1 - 4;
        __m256i ref10_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((__m128i*)(i4_ref_scale + (ind_y[0][i] * ref_stride) + j)));
        __m256i ref11_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((__m128i*)(i4_ref_scale + (ind_y[1][i] * ref_stride) + j)));
        __m256i ref12_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((__m128i*)(i4_ref_scale + (ind_y[2][i] * ref_stride) + j)));
        __m256i ref13_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((__m128i*)(i4_ref_scale + (ind_y[3][i] * ref_stride) + j)));

        __m256i dis10_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((__m128i*)(i4_curr_dis + (ind_y[0][i] * dis_stride) + j)));
        __m256i dis11_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((__m128i*)(i4_curr_dis + (ind_y[1][i] * dis_stride) + j)));
        __m256i dis12_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((__m128i*)(i4_curr_dis + (ind_y[2][i] * dis_stride) + j)));
        __m256i dis13_256 = _mm256_cvtepi32_epi64(_mm_loadu_si128((__m128i*)(i4_curr_dis + (ind_y[3][i] * dis_stride) + j)));

        __m256i ref10_lo = _mm256_mul_epi32(ref10_256, f0_lo);
        __m256i ref11_lo = _mm256_mul_epi32(ref11_256, f1_lo);
        __m256i ref12_lo = _mm256_mul_epi32(ref12_256, f2_lo);
        __m256i ref13_lo = _mm256_mul_epi32(ref13_256, f3_lo);

        __m256i ref10_hi = _mm256_mul_epi32(ref10_256, f0_hi);
        __m256i ref11_hi = _mm256_mul_epi32(ref11_256, f1_hi);
        __m256i ref12_hi = _mm256_mul_epi32(ref12_256, f2_hi);
        __m256i ref13_hi = _mm256_mul_epi32(ref13_256, f3_hi);

        __m256i dis10_lo = _mm256_mul_epi32(dis10_256, f0_lo);
        __m256i dis11_lo = _mm256_mul_epi32(dis11_256, f1_lo);
        __m256i dis12_lo = _mm256_mul_epi32(dis12_256, f2_lo);
        __m256i dis13_lo = _mm256_mul_epi32(dis13_256, f3_lo);

        __m256i dis10_hi = _mm256_mul_epi32(dis10_256, f0_hi);
        __m256i dis11_hi = _mm256_mul_epi32(dis11_256, f1_hi);
        __m256i dis12_hi = _mm256_mul_epi32(dis12_256, f2_hi);
        __m256i dis13_hi = _mm256_mul_epi32(dis13_256, f3_hi);

        accum_ref_lo_256 = _mm256_add_epi64(ref10_lo, ref11_lo);
        accum_ref_lo_256 = _mm256_add_epi64(accum_ref_lo_256, ref12_lo);
        accum_ref_lo_256 = _mm256_add_epi64(accum_ref_lo_256, ref13_lo);

        accum_ref_hi_256 = _mm256_add_epi64(ref10_hi, ref11_hi);
        accum_ref_hi_256 = _mm256_add_epi64(accum_ref_hi_256, ref12_hi);
        accum_ref_hi_256 = _mm256_add_epi64(accum_ref_hi_256, ref13_hi);

        accum_dis_lo_256 = _mm256_add_epi64(dis10_lo, dis11_lo);
        accum_dis_lo_256 = _mm256_add_epi64(accum_dis_lo_256, dis12_lo);
        accum_dis_lo_256 = _mm256_add_epi64(accum_dis_lo_256, dis13_lo);

        accum_dis_hi_256 = _mm256_add_epi64(dis10_hi, dis11_hi);
        accum_dis_hi_256 = _mm256_add_epi64(accum_dis_hi_256, dis12_hi);
        accum_dis_hi_256 = _mm256_add_epi64(accum_dis_hi_256, dis13_hi);

        // 0 1 2 3
        accum_ref_lo_256 = _mm256_add_epi64(accum_ref_lo_256, add_bef_shift_round_VP_256);
        // if (scale > 1)
        // {
        //     print_256_64(accum_ref_lo_256); printf("\n");
        // }
        accum_ref_lo_256 = _mm256_or_si256(_mm256_srli_epi64(accum_ref_lo_256, shift_VP), _mm256_and_si256(accum_ref_lo_256, mask_msb_shift_VP));
        // if (scale > 1)
        // {
        //     print_256_64(accum_ref_lo_256); printf("\n");
        // }
        accum_ref_hi_256 = _mm256_add_epi64(accum_ref_hi_256, add_bef_shift_round_VP_256);
        accum_ref_hi_256 = _mm256_or_si256(_mm256_srli_epi64(accum_ref_hi_256, shift_VP), _mm256_and_si256(accum_ref_hi_256, mask_msb_shift_VP));
        accum_dis_lo_256 = _mm256_add_epi64(accum_dis_lo_256, add_bef_shift_round_VP_256);
        accum_dis_lo_256 = _mm256_or_si256(_mm256_srli_epi64(accum_dis_lo_256, shift_VP), _mm256_and_si256(accum_dis_lo_256, mask_msb_shift_VP));
        accum_dis_hi_256 = _mm256_add_epi64(accum_dis_hi_256, add_bef_shift_round_VP_256);
        accum_dis_hi_256 = _mm256_or_si256(_mm256_srli_epi64(accum_dis_hi_256, shift_VP), _mm256_and_si256(accum_dis_hi_256, mask_msb_shift_VP));

        // if (scale > 1)
        // {
        //     print_256_32(_mm256_permutevar8x32_epi32(accum_ref_lo_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))); printf("\n");
        //     while(1);
        // }

        _mm_storeu_si128((__m128i*)(tmplo_ref + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_ref_lo_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));
        _mm_storeu_si128((__m128i*)(tmphi_ref + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_ref_hi_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));
        _mm_storeu_si128((__m128i*)(tmplo_dis + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_dis_lo_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));
        _mm_storeu_si128((__m128i*)(tmphi_dis + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_dis_hi_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));

    }

    for (int j = v_end; j < col_in1; ++j)
    {
        s10 = i4_ref_scale[ind_y[0][i] * ref_stride + j];
        s11 = i4_ref_scale[ind_y[1][i] * ref_stride + j];
        s12 = i4_ref_scale[ind_y[2][i] * ref_stride + j];
        s13 = i4_ref_scale[ind_y[3][i] * ref_stride + j];
        accum_ref = 0;
        accum_ref += (int64_t)filter_lo[0] * s10;
        accum_ref += (int64_t)filter_lo[1] * s11;
        accum_ref += (int64_t)filter_lo[2] * s12;
        accum_ref += (int64_t)filter_lo[3] * s13;
        tmplo_ref[j] = (int32_t)((accum_ref + add_bef_shift_VP) >> shift_VP);
        accum_ref = 0;
        accum_ref += (int64_t)filter_hi[0] * s10;
        accum_ref += (int64_t)filter_hi[1] * s11;
        accum_ref += (int64_t)filter_hi[2] * s12;
        accum_ref += (int64_t)filter_hi[3] * s13;
        tmphi_ref[j] = (int32_t)((accum_ref + add_bef_shift_VP) >> shift_VP);

        s10 = i4_curr_dis[ind_y[0][i] * dis_stride + j];
        s11 = i4_curr_dis[ind_y[1][i] * dis_stride + j];
        s12 = i4_curr_dis[ind_y[2][i] * dis_stride + j];
        s13 = i4_curr_dis[ind_y[3][i] * dis_stride + j];
        accum_ref = 0;
        accum_ref += (int64_t)filter_lo[0] * s10;
        accum_ref += (int64_t)filter_lo[1] * s11;
        accum_ref += (int64_t)filter_lo[2] * s12;
        accum_ref += (int64_t)filter_lo[3] * s13;
        tmplo_dis[j] = (int32_t)((accum_ref + add_bef_shift_VP) >> shift_VP);

        accum_ref = 0;
        accum_ref += (int64_t)filter_hi[0] * s10;
        accum_ref += (int64_t)filter_hi[1] * s11;
        accum_ref += (int64_t)filter_hi[2] * s12;
        accum_ref += (int64_t)filter_hi[3] * s13;
        tmphi_dis[j] = (int32_t)((accum_ref + add_bef_shift_VP) >> shift_VP);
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

    /* Horizontal pass (lo and hi). */
    for (int jh = 1; jh < j_vec_end; jh += 4)
    {
        const int j = jh + 4 <= j_vec_end ? jh : j_vec_end - 4;
        if (j < 1)
            break;
        j_done = j + 4;
        int j0 = ind_x[0][j];
        int j1 = ind_x[1][j];
        int j2 = ind_x[2][j];
        int j3 = ind_x[3][j];

        __m256i ref10_lo = _mm256_loadu_si256((__m256i*)(tmplo_ref + j0));
        __m256i ref11_lo = _mm256_loadu_si256((__m256i*)(tmplo_ref + j1));
        __m256i ref12_lo = _mm256_loadu_si256((__m256i*)(tmplo_ref + j2));
        __m256i ref13_lo = _mm256_loadu_si256((__m256i*)(tmplo_ref + j3));

        __m256i ref10_lo_f0_lo = _mm256_mul_epi32(ref10_lo, f0_lo);
        __m256i ref11_lo_f1_lo = _mm256_mul_epi32(ref11_lo, f1_lo);
        __m256i ref12_lo_f2_lo = _mm256_mul_epi32(ref12_lo, f2_lo);
        __m256i ref13_lo_f3_lo = _mm256_mul_epi32(ref13_lo, f3_lo);

        __m256i ref10_lo_f0_hi = _mm256_mul_epi32(ref10_lo, f0_hi);
        __m256i ref11_lo_f1_hi = _mm256_mul_epi32(ref11_lo, f1_hi);
        __m256i ref12_lo_f2_hi = _mm256_mul_epi32(ref12_lo, f2_hi);
        __m256i ref13_lo_f3_hi = _mm256_mul_epi32(ref13_lo, f3_hi);

        accum_ref_lo_256 = _mm256_add_epi64(ref10_lo_f0_lo, ref11_lo_f1_lo);
        accum_ref_lo_256 = _mm256_add_epi64(accum_ref_lo_256, ref12_lo_f2_lo);
        accum_ref_lo_256 = _mm256_add_epi64(accum_ref_lo_256, ref13_lo_f3_lo);

        accum_ref_hi_256 = _mm256_add_epi64(ref10_lo_f0_hi, ref11_lo_f1_hi);
        accum_ref_hi_256 = _mm256_add_epi64(accum_ref_hi_256, ref12_lo_f2_hi);
        accum_ref_hi_256 = _mm256_add_epi64(accum_ref_hi_256, ref13_lo_f3_hi);

        accum_ref_lo_256 = _mm256_add_epi64(accum_ref_lo_256, add_bef_shift_round_HP_256);
        accum_ref_lo_256 = _mm256_or_si256(_mm256_srli_epi64(accum_ref_lo_256, shift_HP), _mm256_and_si256(accum_ref_lo_256, mask_msb_shift_HP));

        accum_ref_hi_256 = _mm256_add_epi64(accum_ref_hi_256, add_bef_shift_round_HP_256);
        accum_ref_hi_256 = _mm256_or_si256(_mm256_srli_epi64(accum_ref_hi_256, shift_HP), _mm256_and_si256(accum_ref_hi_256, mask_msb_shift_HP));

        _mm_storeu_si128((__m128i*)(i4_ref_dwt2->band_a + (i * dst_stride) + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_ref_lo_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));
        _mm_storeu_si128((__m128i*)(i4_ref_dwt2->band_v + (hvd_row * dst_stride) + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_ref_hi_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));

        __m256i ref10_hi = _mm256_loadu_si256((__m256i*)(tmphi_ref + j0));
        __m256i ref11_hi = _mm256_loadu_si256((__m256i*)(tmphi_ref + j1));
        __m256i ref12_hi = _mm256_loadu_si256((__m256i*)(tmphi_ref + j2));
        __m256i ref13_hi = _mm256_loadu_si256((__m256i*)(tmphi_ref + j3));

        __m256i ref10_hi_f0_lo = _mm256_mul_epi32(ref10_hi, f0_lo);
        __m256i ref11_hi_f1_lo = _mm256_mul_epi32(ref11_hi, f1_lo);
        __m256i ref12_hi_f2_lo = _mm256_mul_epi32(ref12_hi, f2_lo);
        __m256i ref13_hi_f3_lo = _mm256_mul_epi32(ref13_hi, f3_lo);

        __m256i ref10_hi_f0_hi = _mm256_mul_epi32(ref10_hi, f0_hi);
        __m256i ref11_hi_f1_hi = _mm256_mul_epi32(ref11_hi, f1_hi);
        __m256i ref12_hi_f2_hi = _mm256_mul_epi32(ref12_hi, f2_hi);
        __m256i ref13_hi_f3_hi = _mm256_mul_epi32(ref13_hi, f3_hi);

        accum_ref_lo_256 = _mm256_add_epi64(ref10_hi_f0_lo, ref11_hi_f1_lo);
        accum_ref_lo_256 = _mm256_add_epi64(accum_ref_lo_256, ref12_hi_f2_lo);
        accum_ref_lo_256 = _mm256_add_epi64(accum_ref_lo_256, ref13_hi_f3_lo);

        accum_ref_hi_256 = _mm256_add_epi64(ref10_hi_f0_hi, ref11_hi_f1_hi);
        accum_ref_hi_256 = _mm256_add_epi64(accum_ref_hi_256, ref12_hi_f2_hi);
        accum_ref_hi_256 = _mm256_add_epi64(accum_ref_hi_256, ref13_hi_f3_hi);

        accum_ref_lo_256 = _mm256_add_epi64(accum_ref_lo_256, add_bef_shift_round_HP_256);
        accum_ref_lo_256 = _mm256_or_si256(_mm256_srli_epi64(accum_ref_lo_256, shift_HP), _mm256_and_si256(accum_ref_lo_256, mask_msb_shift_HP));
        accum_ref_hi_256 = _mm256_add_epi64(accum_ref_hi_256, add_bef_shift_round_HP_256);
        accum_ref_hi_256 = _mm256_or_si256(_mm256_srli_epi64(accum_ref_hi_256, shift_HP), _mm256_and_si256(accum_ref_hi_256, mask_msb_shift_HP));

        _mm_storeu_si128((__m128i*)(i4_ref_dwt2->band_h + (hvd_row * dst_stride) + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_ref_lo_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));
        _mm_storeu_si128((__m128i*)(i4_ref_dwt2->band_d + (hvd_row * dst_stride) + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_ref_hi_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));

        __m256i dis10_lo = _mm256_loadu_si256((__m256i*)(tmplo_dis + j0));
        __m256i dis11_lo = _mm256_loadu_si256((__m256i*)(tmplo_dis + j1));
        __m256i dis12_lo = _mm256_loadu_si256((__m256i*)(tmplo_dis + j2));
        __m256i dis13_lo = _mm256_loadu_si256((__m256i*)(tmplo_dis + j3));

        __m256i dis10_lo_f0_lo = _mm256_mul_epi32(dis10_lo, f0_lo);
        __m256i dis11_lo_f1_lo = _mm256_mul_epi32(dis11_lo, f1_lo);
        __m256i dis12_lo_f2_lo = _mm256_mul_epi32(dis12_lo, f2_lo);
        __m256i dis13_lo_f3_lo = _mm256_mul_epi32(dis13_lo, f3_lo);

        __m256i dis10_lo_f0_hi = _mm256_mul_epi32(dis10_lo, f0_hi);
        __m256i dis11_lo_f1_hi = _mm256_mul_epi32(dis11_lo, f1_hi);
        __m256i dis12_lo_f2_hi = _mm256_mul_epi32(dis12_lo, f2_hi);
        __m256i dis13_lo_f3_hi = _mm256_mul_epi32(dis13_lo, f3_hi);

        accum_dis_lo_256 = _mm256_add_epi64(dis10_lo_f0_lo, dis11_lo_f1_lo);
        accum_dis_lo_256 = _mm256_add_epi64(accum_dis_lo_256, dis12_lo_f2_lo);
        accum_dis_lo_256 = _mm256_add_epi64(accum_dis_lo_256, dis13_lo_f3_lo);

        accum_dis_hi_256 = _mm256_add_epi64(dis10_lo_f0_hi, dis11_lo_f1_hi);
        accum_dis_hi_256 = _mm256_add_epi64(accum_dis_hi_256, dis12_lo_f2_hi);
        accum_dis_hi_256 = _mm256_add_epi64(accum_dis_hi_256, dis13_lo_f3_hi);

        accum_dis_lo_256 = _mm256_add_epi64(accum_dis_lo_256, add_bef_shift_round_HP_256);
        accum_dis_lo_256 = _mm256_or_si256(_mm256_srli_epi64(accum_dis_lo_256, shift_HP), _mm256_and_si256(accum_dis_lo_256, mask_msb_shift_HP));
        accum_dis_hi_256 = _mm256_add_epi64(accum_dis_hi_256, add_bef_shift_round_HP_256);
        accum_dis_hi_256 = _mm256_or_si256(_mm256_srli_epi64(accum_dis_hi_256, shift_HP), _mm256_and_si256(accum_dis_hi_256, mask_msb_shift_HP));

        _mm_storeu_si128((__m128i*)(i4_dis_dwt2->band_a + (i * dst_stride) + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_dis_lo_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));
        _mm_storeu_si128((__m128i*)(i4_dis_dwt2->band_v + (hvd_row * dst_stride) + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_dis_hi_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));

        __m256i dis10_hi = _mm256_loadu_si256((__m256i*)(tmphi_dis + j0));
        __m256i dis11_hi = _mm256_loadu_si256((__m256i*)(tmphi_dis + j1));
        __m256i dis12_hi = _mm256_loadu_si256((__m256i*)(tmphi_dis + j2));
        __m256i dis13_hi = _mm256_loadu_si256((__m256i*)(tmphi_dis + j3));

        __m256i dis10_hi_f0_lo = _mm256_mul_epi32(dis10_hi, f0_lo);
        __m256i dis11_hi_f1_lo = _mm256_mul_epi32(dis11_hi, f1_lo);
        __m256i dis12_hi_f2_lo = _mm256_mul_epi32(dis12_hi, f2_lo);
        __m256i dis13_hi_f3_lo = _mm256_mul_epi32(dis13_hi, f3_lo);

        __m256i dis10_hi_f0_hi = _mm256_mul_epi32(dis10_hi, f0_hi);
        __m256i dis11_hi_f1_hi = _mm256_mul_epi32(dis11_hi, f1_hi);
        __m256i dis12_hi_f2_hi = _mm256_mul_epi32(dis12_hi, f2_hi);
        __m256i dis13_hi_f3_hi = _mm256_mul_epi32(dis13_hi, f3_hi);

        accum_dis_lo_256 = _mm256_add_epi64(dis10_hi_f0_lo, dis11_hi_f1_lo);
        accum_dis_lo_256 = _mm256_add_epi64(accum_dis_lo_256, dis12_hi_f2_lo);
        accum_dis_lo_256 = _mm256_add_epi64(accum_dis_lo_256, dis13_hi_f3_lo);

        accum_dis_hi_256 = _mm256_add_epi64(dis10_hi_f0_hi, dis11_hi_f1_hi);
        accum_dis_hi_256 = _mm256_add_epi64(accum_dis_hi_256, dis12_hi_f2_hi);
        accum_dis_hi_256 = _mm256_add_epi64(accum_dis_hi_256, dis13_hi_f3_hi);

        accum_dis_lo_256 = _mm256_add_epi64(accum_dis_lo_256, add_bef_shift_round_HP_256);
        accum_dis_lo_256 = _mm256_or_si256(_mm256_srli_epi64(accum_dis_lo_256, shift_HP), _mm256_and_si256(accum_dis_lo_256, mask_msb_shift_HP));
        accum_dis_hi_256 = _mm256_add_epi64(accum_dis_hi_256, add_bef_shift_round_HP_256);
        accum_dis_hi_256 = _mm256_or_si256(_mm256_srli_epi64(accum_dis_hi_256, shift_HP), _mm256_and_si256(accum_dis_hi_256, mask_msb_shift_HP));

        _mm_storeu_si128((__m128i*)(i4_dis_dwt2->band_h + (hvd_row * dst_stride) + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_dis_lo_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));
        _mm_storeu_si128((__m128i*)(i4_dis_dwt2->band_d + (hvd_row * dst_stride) + j), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(accum_dis_hi_256, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));
    }

    for (int j = j_done; j < (w + 1) / 2; ++j)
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

void adm_csf_den_scale_avx2_row(const adm_dwt_band_t *src, int row, int left, int right, int src_stride, uint64_t out[3])
{
    const int16_t *src_h = src->band_h + row * src_stride;
    const int16_t *src_v = src->band_v + row * src_stride;
    const int16_t *src_d = src->band_d + row * src_stride;
    int right_mod_8 = right - ((right - left) % 8);

    uint64_t accum_inner_h = 0;
    uint64_t accum_inner_v = 0;
    uint64_t accum_inner_d = 0;
    __m256i accum_inner_h_lo, accum_inner_h_hi, accum_inner_v_lo, accum_inner_v_hi, accum_inner_d_lo, accum_inner_d_hi;
    accum_inner_h_lo = accum_inner_h_hi = accum_inner_v_lo = accum_inner_v_hi = accum_inner_d_lo = accum_inner_d_hi = _mm256_setzero_si256();

    for (int j = left; j < right_mod_8; j += 8) {
        __m256i h = _mm256_cvtepu16_epi32(_mm_abs_epi16(_mm_loadu_si128((__m128i*)(src_h + j))));
        __m256i v = _mm256_cvtepu16_epi32(_mm_abs_epi16(_mm_loadu_si128((__m128i*)(src_v + j))));
        __m256i d = _mm256_cvtepu16_epi32(_mm_abs_epi16(_mm_loadu_si128((__m128i*)(src_d + j))));

        __m256i h_sq = _mm256_mullo_epi32(h, h);
        __m256i h_cu_lo = _mm256_mul_epu32(h_sq, h);
        __m256i h_cu_hi = _mm256_mul_epu32(_mm256_srli_epi64(h_sq, 32), _mm256_srli_epi64(h, 32));
        accum_inner_h_lo = _mm256_add_epi64(accum_inner_h_lo, h_cu_lo);
        accum_inner_h_hi = _mm256_add_epi64(accum_inner_h_hi, h_cu_hi);

        __m256i v_sq = _mm256_mullo_epi32(v, v);
        __m256i v_cu_lo = _mm256_mul_epu32(v_sq, v);
        __m256i v_cu_hi = _mm256_mul_epu32(_mm256_srli_epi64(v_sq, 32), _mm256_srli_epi64(v, 32));
        accum_inner_v_lo = _mm256_add_epi64(accum_inner_v_lo, v_cu_lo);
        accum_inner_v_hi = _mm256_add_epi64(accum_inner_v_hi, v_cu_hi);

        __m256i d_sq = _mm256_mullo_epi32(d, d);
        __m256i d_cu_lo = _mm256_mul_epu32(d_sq, d);
        __m256i d_cu_hi = _mm256_mul_epu32(_mm256_srli_epi64(d_sq, 32), _mm256_srli_epi64(d, 32));
        accum_inner_d_lo = _mm256_add_epi64(accum_inner_d_lo, d_cu_lo);
        accum_inner_d_hi = _mm256_add_epi64(accum_inner_d_hi, d_cu_hi);
    }

    accum_inner_h_lo = _mm256_add_epi64(accum_inner_h_lo, accum_inner_h_hi);
    __m128i h_r2 = _mm_add_epi64(_mm256_castsi256_si128(accum_inner_h_lo), _mm256_extracti128_si256(accum_inner_h_lo, 1));
    uint64_t h_r1 = mm_hadd_epi64(h_r2);

    accum_inner_v_lo = _mm256_add_epi64(accum_inner_v_lo, accum_inner_v_hi);
    __m128i v_r2 = _mm_add_epi64(_mm256_castsi256_si128(accum_inner_v_lo), _mm256_extracti128_si256(accum_inner_v_lo, 1));
    uint64_t v_r1 = mm_hadd_epi64(v_r2);

    accum_inner_d_lo = _mm256_add_epi64(accum_inner_d_lo, accum_inner_d_hi);
    __m128i d_r2 = _mm_add_epi64(_mm256_castsi256_si128(accum_inner_d_lo), _mm256_extracti128_si256(accum_inner_d_lo, 1));
    uint64_t d_r1 = mm_hadd_epi64(d_r2);

    for (int j = right_mod_8; j < right; ++j) {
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

void adm_csf_den_s123_avx2_row(const i4_adm_dwt_band_t *src, int scale, int row, int left, int right, int src_stride,
        uint32_t shift_cub, uint64_t out[3])
{
    const int32_t *src_h = src->band_h + row * src_stride;
    const int32_t *src_v = src->band_v + row * src_stride;
    const int32_t *src_d = src->band_d + row * src_stride;
    const uint32_t add_shift_cub = 1u << (shift_cub - 1);
    const uint32_t shift_sq[3] = { 31, 30, 31 };
    const uint32_t add_shift_sq[3] =
        { 1u << shift_sq[0], 1u << shift_sq[1], 1u << shift_sq[2] };
    int right_mod_4 = right - ((right - left) % 4);

    uint64_t accum_inner_h = 0;
    uint64_t accum_inner_v = 0;
    uint64_t accum_inner_d = 0;
    __m256i accum_inner_h_256, accum_inner_v_256, accum_inner_d_256;
    accum_inner_h_256 = accum_inner_v_256 = accum_inner_d_256 = _mm256_setzero_si256();
    for (int j = left; j < right_mod_4; j+=4)
    {
        __m256i h = _mm256_cvtepu32_epi64(_mm_abs_epi32(_mm_loadu_si128((__m128i*)(src_h + j))));
        __m256i v = _mm256_cvtepu32_epi64(_mm_abs_epi32(_mm_loadu_si128((__m128i*)(src_v + j))));
        __m256i d = _mm256_cvtepu32_epi64(_mm_abs_epi32(_mm_loadu_si128((__m128i*)(src_d + j))));

        __m256i h_sq = _mm256_add_epi64(_mm256_mul_epu32(h, h), _mm256_set1_epi64x(add_shift_sq[scale - 1]));
        h_sq = _mm256_srli_epi64(h_sq, shift_sq[scale - 1]);
        __m256i h_cu = _mm256_add_epi64(_mm256_mul_epu32(h_sq, h), _mm256_set1_epi64x(add_shift_cub));
        h_cu = _mm256_srli_epi64(h_cu, shift_cub);
        accum_inner_h_256 = _mm256_add_epi64(accum_inner_h_256, h_cu);

        __m256i v_sq = _mm256_add_epi64(_mm256_mul_epu32(v, v), _mm256_set1_epi64x(add_shift_sq[scale - 1]));
        v_sq = _mm256_srli_epi64(v_sq, shift_sq[scale - 1]);
        __m256i v_cu = _mm256_add_epi64(_mm256_mul_epu32(v_sq, v), _mm256_set1_epi64x(add_shift_cub));
        v_cu = _mm256_srli_epi64(v_cu, shift_cub);
        accum_inner_v_256 = _mm256_add_epi64(accum_inner_v_256, v_cu);

        __m256i d_sq = _mm256_add_epi64(_mm256_mul_epu32(d, d), _mm256_set1_epi64x(add_shift_sq[scale - 1]));
        d_sq = _mm256_srli_epi64(d_sq, shift_sq[scale - 1]);
        __m256i d_cu = _mm256_add_epi64(_mm256_mul_epu32(d_sq, d), _mm256_set1_epi64x(add_shift_cub));
        d_cu = _mm256_srli_epi64(d_cu, shift_cub);
        accum_inner_d_256 = _mm256_add_epi64(accum_inner_d_256, d_cu);
    }
    __m128i h_r2 = _mm_add_epi64(_mm256_castsi256_si128(accum_inner_h_256), _mm256_extracti128_si256(accum_inner_h_256, 1));
    uint64_t h_r1 = mm_hadd_epi64(h_r2);

    __m128i d_r2 = _mm_add_epi64(_mm256_castsi256_si128(accum_inner_d_256), _mm256_extracti128_si256(accum_inner_d_256, 1));
    uint64_t d_r1 = mm_hadd_epi64(d_r2);

    __m128i v_r2 = _mm_add_epi64(_mm256_castsi256_si128(accum_inner_v_256), _mm256_extracti128_si256(accum_inner_v_256, 1));
    uint64_t v_r1 = mm_hadd_epi64(v_r2);

    for (int j = right_mod_4; j < right; ++j)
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
