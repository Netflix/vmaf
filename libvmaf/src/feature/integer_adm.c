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

#include <limits.h>
#include "barten_csf_tools.h"
#include "cpu.h"
#include "dict.h"
#include "feature_collector.h"
#include "feature_extractor.h"
#include "feature_name.h"
#include "integer_adm.h"
#include "log.h"

#if ARCH_X86
#include "x86/adm_avx2.h"
#if HAVE_AVX512
#include "x86/adm_avx512.h"
#endif
#elif ARCH_AARCH64
#include "arm64/adm_neon.h"
#endif

_Static_assert(ONE_BY_15 == 2 * ONE_BY_30, "the centre term shares the product of the filtered csf");
_Static_assert(ONE_BY_30 > 4096 && ONE_BY_15 > 8192 && ADM_CSF16_RND_FRAC < 32768,
               "the 16 bit lane csf filter needs small remainder constants");

int32_t div_lookup[65537];

static const VmafOption options[] = {
    {
        .name = "debug",
        .help = "debug mode: enable additional output",
        .offset = offsetof(AdmState, debug),
        .type = VMAF_OPT_TYPE_BOOL,
        .default_val.b = false,
    },
    {
        .name = "adm_csf_scale",
        .alias = "scf",
        .help = "scale coefficient for the horizontal & vertical direction terms of CSF",
        .offset = offsetof(AdmState, adm_csf_scale),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_ADM_CSF_SCALE,
        .min = 0.0,
        .max = 50.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "adm_csf_diag_scale",
        .alias = "scfd",
        .help = "scale coefficient for the diagonal direction term of CSF",
        .offset = offsetof(AdmState, adm_csf_diag_scale),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_ADM_CSF_DIAG_SCALE,
        .min = 0.0,
        .max = 50.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "adm_dlm_weight",
        .alias = "dlmw",
        .help = "linear weighting between DLM and AIM; 1 corresponds to DLM-only",
        .offset = offsetof(AdmState, adm_dlm_weight),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = 0.5,
        .min = 0.0,
        .max = 1.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "adm_enhn_gain_limit",
        .alias = "egl",
        .help = "enhancement gain imposed on adm, must be >= 1.0, "
                "where 1.0 means the gain is completely disabled",
        .offset = offsetof(AdmState, adm_enhn_gain_limit),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_ADM_ENHN_GAIN_LIMIT,
        .min = 1.0,
        .max = DEFAULT_ADM_ENHN_GAIN_LIMIT,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "adm_norm_view_dist",
        .alias = "nvd",
        .help = "normalized viewing distance = viewing distance / ref display's physical height",
        .offset = offsetof(AdmState, adm_norm_view_dist),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_ADM_NORM_VIEW_DIST,
        .min = 0.75,
        .max = 24.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "adm_norm_view_dist_extra",
        .alias = "nvde",
        .help = "extra normalized viewing distance; when > 0, ADM is also "
                "evaluated at this viewing distance reusing the shared "
                "DWT/decouple stages, exposed under the same feature names "
                "carrying this distance's nvd suffix",
        .offset = offsetof(AdmState, adm_norm_view_dist_extra),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = 0.0,
        .min = 0.0,
        .max = 24.0,
    },
    {
        .name = "adm_ref_display_height",
        .alias = "rdh",
        .help = "reference display height in pixels",
        .offset = offsetof(AdmState, adm_ref_display_height),
        .type = VMAF_OPT_TYPE_INT,
        .default_val.i = DEFAULT_ADM_REF_DISPLAY_HEIGHT,
        .min = 1,
        .max = 4320,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "adm_csf_mode",
        .alias = "csf",
        .help = "contrast sensitivity function",
        .offset = offsetof(AdmState, adm_csf_mode),
        .type = VMAF_OPT_TYPE_INT,
        .default_val.i = DEFAULT_ADM_CSF_MODE,
        .min = 0,
        .max = 3,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "adm_noise_weight",
        .alias = "nw",
        .help = "noise weight",
        .offset = offsetof(AdmState, adm_noise_weight),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_ADM_NOISE_WEIGHT,
        .min = 0.0,
        .max = 1500.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "adm_skip_aim",
        .help = "skip the calculation of AIM",
        .offset = offsetof(AdmState, adm_skip_aim),
        .type = VMAF_OPT_TYPE_BOOL,
        .default_val.b = false,
    },
    {
        .name = "adm_approx_cube",
        .help = "accumulate the cubes of adm_cm in floating point instead of 64 bit fixed point: the scores differ "
                "by about 1e-7 relative from the exact ones. Only used where an approximate kernel exists (avx512)",
        .offset = offsetof(AdmState, adm_approx_cube),
        .type = VMAF_OPT_TYPE_BOOL,
        .default_val.b = false,
    },
    {
        .name = "adm_skip_scale0",
        .alias = "ssz",
        .help = "skip the calculation of scale 0",
        .offset = offsetof(AdmState, adm_skip_scale0),
        .type = VMAF_OPT_TYPE_BOOL,
        .default_val.b = false,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "adm_min_val",
        .alias = "min",
        .help = "minimum value allowed; lower values will be clipped to this value",
        .offset = offsetof(AdmState, adm_min_val),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_ADM_MIN_VAL,
        .min = 0.0,
        .max = 1.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    { 0 }
};

/*
 * lambda = 0 (finest scale), 1, 2, 3 (coarsest scale);
 * theta = 0 (ll), 1 (lh - vertical), 2 (hh - diagonal), 3(hl - horizontal).
 */
static inline float
dwt_quant_step(const struct dwt_model_params *params, int lambda, int theta,
        double adm_norm_view_dist, int adm_ref_display_height)
{
    // Formula (1), page 1165 - display visual resolution (DVR), in pixels/degree
    // of visual angle. This should be 56.55
    float r = adm_norm_view_dist * adm_ref_display_height * M_PI / 180.0;

    // Formula (9), page 1171
    float temp = log10(pow(2.0, lambda + 1)*params->f0*params->g[theta] / r);
    float Q = 2.0*params->a*pow(10.0, params->k*temp*temp) /
        dwt_7_9_basis_function_amplitudes[lambda][theta];

    return Q;
}

void adm_csf_init(AdmState *s)
{
    const int display_height = s->adm_ref_display_height;
    for (int v = 0; v < adm_n_view_dist(s); v++) {
        const double view_dist = v ? s->adm_norm_view_dist_extra : s->adm_norm_view_dist;
        for (int scale = 0; scale < 4; scale++) {
            float factor1, factor2;
            switch (s->adm_csf_mode) {
            case ADM_CSF_MODE_BARTEN:
                factor1 = barten_csf(scale, view_dist, display_height, DEFAULT_ADM_CSF_LUM, s->adm_csf_scale);
                factor2 = barten_csf(scale, view_dist, display_height, DEFAULT_ADM_CSF_LUM, s->adm_csf_diag_scale);
                break;
            case ADM_CSF_MODE_BARTEN_WATSON_BLEND:
                factor1 = barten_watson_blend_csf(scale, 0, view_dist, display_height);
                factor2 = barten_watson_blend_csf(scale, 1, view_dist, display_height);
                break;
            case ADM_CSF_MODE_BARTEN_WATSON_BLEND_MAE:
                factor1 = barten_watson_blend_csf_mae(scale, 0, view_dist, display_height);
                factor2 = barten_watson_blend_csf_mae(scale, 1, view_dist, display_height);
                break;
            case ADM_CSF_MODE_WATSON97:
            default:
                factor1 = 1.0f / dwt_quant_step(&dwt_7_9_YCbCr_threshold[0], scale, 1, view_dist, display_height);
                factor2 = 1.0f / dwt_quant_step(&dwt_7_9_YCbCr_threshold[0], scale, 2, view_dist, display_height);
                break;
            }
            AdmCsf *c = &s->csf[v][scale];
            c->factor[0] = c->factor[1] = factor1;
            c->factor[2] = factor2;
            c->noise_weight = s->adm_noise_weight;
            for (int b = 0; b < 3; b++)
                c->rfactor[b] = (uint32_t)(c->factor[b] * pow(2, 32));

            if (fabs(view_dist * display_height - DEFAULT_ADM_NORM_VIEW_DIST * DEFAULT_ADM_REF_DISPLAY_HEIGHT) < 1.0e-8 &&
                s->adm_csf_mode == ADM_CSF_MODE_WATSON97) {
                c->i_rfactor[0] = c->i_rfactor[1] = 36453;
                c->i_rfactor[2] = 49417;
            } else {
                c->i_rfactor[0] = (uint16_t)(c->factor[0] * pow(2, 21));
                c->i_rfactor[1] = (uint16_t)(c->factor[1] * pow(2, 21));
                c->i_rfactor[2] = (uint16_t)(c->factor[2] * pow(2, 23));
            }
        }
    }
}

static void dwt2_src_indices_line(int **ind, int n)
{
    const int n_out = (n + 1) / 2;
    for (int i = 0; i < n_out; i++) {
        for (int k = 0; k < 4; k++) {
            int p = 2 * i - 1 + k;
            if (p < 0)
                p = -p;
            if (i > 0 && p >= n)
                p = 2 * n - p - 1;
            ind[k][i] = p;
        }
    }
}

void dwt2_src_indices_filt(int **src_ind_y, int **src_ind_x, int w, int h)
{
    dwt2_src_indices_line(src_ind_y, h);
    dwt2_src_indices_line(src_ind_x, w);
}

/* Whether the angle between (oh,ov) and (th,tv) is less than 1 degree.
 *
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
 *
 * The test is done in floating-point by converting the fixed-point variables back to floating-point. */
static inline bool adm_angle_flag(int32_t oh, int32_t ov, int32_t th, int32_t tv)
{
    const float cos_1deg_sq = ADM_COS_1DEG_SQ;
    const int64_t ot_dp = (int64_t)oh * th + (int64_t)ov * tv;
    const int64_t o_mag_sq = (int64_t)oh * oh + (int64_t)ov * ov;
    const int64_t t_mag_sq = (int64_t)th * th + (int64_t)tv * tv;

    return (((float)ot_dp / 4096.0) >= 0.0f) &&
        (((float)ot_dp / 4096.0) * ((float)ot_dp / 4096.0) >=
            cos_1deg_sq * ((float)o_mag_sq / 4096.0) * ((float)t_mag_sq / 4096.0));
}

static inline int32_t adm_decouple_k(int32_t o, int32_t t, const int32_t *adm_div_lookup)
{
    const int32_t k = (o == 0) ? 32768 : (((int64_t)adm_div_lookup[o + 32768] * t) + 16384) >> 15;
    return k < 0 ? 0 : (k > 32768 ? 32768 : k);
}

static inline int32_t adm_decouple_rst(int32_t o, int32_t t, int64_t k, bool angle_flag, double adm_enhn_gain_limit)
{
    int32_t rst = (int32_t)(((k * o) + 16384) >> 15);
    const float rst_f = ((float)k / 32768) * ((float)o / 64);

    if (angle_flag && (rst_f > 0.)) rst = MIN(rst * adm_enhn_gain_limit, t);
    if (angle_flag && (rst_f < 0.)) rst = MAX(rst * adm_enhn_gain_limit, t);
    return rst;
}

void adm_decouple_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                         double adm_enhn_gain_limit,
                         int32_t *adm_div_lookup)
{
    const adm_dwt_band_t *ref = &buf->ref_dwt2;
    const adm_dwt_band_t *dis = &buf->dis_dwt2;
    const adm_dwt_band_t *r = &buf->decouple_r;
    const adm_dwt_band_t *a = &buf->decouple_a;
    const int16_t *ref_band[3] = { ref->band_h, ref->band_v, ref->band_d };
    const int16_t *dis_band[3] = { dis->band_h, dis->band_v, dis->band_d };
    int16_t *r_band[3] = { r->band_h, r->band_v, r->band_d };
    int16_t *a_band[3] = { a->band_h, a->band_v, a->band_d };

    for (int j = left; j < right; ++j) {
        int32_t o[3], t[3];
        for (int b = 0; b < 3; b++) {
            o[b] = ref_band[b][src_row * stride + j];
            t[b] = dis_band[b][src_row * stride + j];
        }

        const bool angle_flag = adm_angle_flag(o[0], o[1], t[0], t[1]);

        for (int b = 0; b < 3; b++) {
            const int32_t k = adm_decouple_k(o[b], t[b], adm_div_lookup);
            const int32_t rst = adm_decouple_rst(o[b], t[b], k, angle_flag, adm_enhn_gain_limit);
            r_band[b][dst_row * stride + j] = rst;
            a_band[b][dst_row * stride + j] = t[b] - rst;
        }
    }
}

/* adm_decouple_k() for the 32 bit coefficients of the scales 1 to 3: the denominator is first reduced to 15 bits.
 *
 * num / den :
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
static inline int64_t adm_decouple_k_s123(int32_t o, int32_t t, const int32_t *adm_div_lookup)
{
    int32_t shift = 0;
    const uint32_t abs_o = abs(o);
    const int8_t sign = (o < 0 ? -1 : 1);
    const uint16_t msb = (abs_o < (32768) ? abs_o : get_best15_from32(abs_o, &shift));

    const int64_t k = (o == 0) ? 32768 : (((int64_t)adm_div_lookup[msb + 32768] * t) * sign +
        (1 << (14 + shift))) >> (15 + shift);
    return k < 0 ? 0 : (k > 32768 ? 32768 : k);
}

void adm_decouple_s123_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                              double adm_enhn_gain_limit,
                              int32_t *adm_div_lookup)
{
    const i4_adm_dwt_band_t *ref = &buf->i4_ref_dwt2;
    const i4_adm_dwt_band_t *dis = &buf->i4_dis_dwt2;
    const i4_adm_dwt_band_t *r = &buf->i4_decouple_r;
    const i4_adm_dwt_band_t *a = &buf->i4_decouple_a;
    const int32_t *ref_band[3] = { ref->band_h, ref->band_v, ref->band_d };
    const int32_t *dis_band[3] = { dis->band_h, dis->band_v, dis->band_d };
    int32_t *r_band[3] = { r->band_h, r->band_v, r->band_d };
    int32_t *a_band[3] = { a->band_h, a->band_v, a->band_d };

    for (int j = left; j < right; ++j) {
        int32_t o[3], t[3];
        for (int b = 0; b < 3; b++) {
            o[b] = ref_band[b][src_row * stride + j];
            t[b] = dis_band[b][src_row * stride + j];
        }

        const bool angle_flag = adm_angle_flag(o[0], o[1], t[0], t[1]);

        for (int b = 0; b < 3; b++) {
            const int64_t k = adm_decouple_k_s123(o[b], t[b], adm_div_lookup);
            const int32_t rst = adm_decouple_rst(o[b], t[b], k, angle_flag, adm_enhn_gain_limit);
            r_band[b][dst_row * stride + j] = rst;
            a_band[b][dst_row * stride + j] = t[b] - rst;
        }
    }
}

float adm_csf_den_scale_finish(uint64_t accum_h, uint64_t accum_v, uint64_t accum_d, int32_t shift_accum, int w, int h,
        const AdmCsf *csf)
{
    const float *const rfactor = csf->factor;

    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left;
    const int bottom = h - top;

    /**
     * rfactor is multiplied after cubing
     * accum_h,v,d is converted to floating-point for score calculation
     * 6bits are yet to be shifted from previous stage that is after dwt hence
     * after cubing 18bits are to shifted
     * Hence final shift is 18-shift_accum
     */
    double shift_csf = pow(2, (18 - shift_accum));
    double csf_h = (double)(accum_h / shift_csf) * pow(rfactor[0], 3);
    double csf_v = (double)(accum_v / shift_csf) * pow(rfactor[1], 3);
    double csf_d = (double)(accum_d / shift_csf) * pow(rfactor[2], 3);

    // float powf_add = powf((bottom - top) * (right - left) * adm_noise_weight, 1.0f / adm_p_norm);
    // float den_scale_h = powf(csf_h, 1.0f / adm_p_norm) + powf_add;
    // float den_scale_v = powf(csf_v, 1.0f / adm_p_norm) + powf_add;
    // float den_scale_d = powf(csf_d, 1.0f / adm_p_norm) + powf_add;
    float powf_add = powf((bottom - top) * (right - left) * csf->noise_weight, 1.0f / 3.0f);
    float den_scale_h = powf(csf_h, 1.0f / 3.0f) + powf_add;
    float den_scale_v = powf(csf_v, 1.0f / 3.0f) + powf_add;
    float den_scale_d = powf(csf_d, 1.0f / 3.0f) + powf_add;

    return (den_scale_h + den_scale_v + den_scale_d);
}

void adm_csf_den_scale_row(const adm_dwt_band_t *src, int row, int left, int right, int src_stride, uint64_t out[3])
{
    const int16_t *src_h = src->band_h + row * src_stride;
    const int16_t *src_v = src->band_v + row * src_stride;
    const int16_t *src_d = src->band_d + row * src_stride;

    uint64_t accum_inner_h = 0;
    uint64_t accum_inner_v = 0;
    uint64_t accum_inner_d = 0;
    for (int j = left; j < right; ++j) {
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

    out[0] = accum_inner_h;
    out[1] = accum_inner_v;
    out[2] = accum_inner_d;
}

void adm_csf_den_s123_row(const i4_adm_dwt_band_t *src, int scale, int row, int left, int right, int src_stride,
        uint32_t shift_cub, uint64_t out[3])
{
    const int32_t *src_h = src->band_h + row * src_stride;
    const int32_t *src_v = src->band_v + row * src_stride;
    const int32_t *src_d = src->band_d + row * src_stride;
    const uint32_t add_shift_cub = 1u << (shift_cub - 1);
    const uint32_t shift_sq[3] = { 31, 30, 31 };
    const uint32_t add_shift_sq[3] =
        { 1u << shift_sq[0], 1u << shift_sq[1], 1u << shift_sq[2] };

    uint64_t accum_inner_h = 0;
    uint64_t accum_inner_v = 0;
    uint64_t accum_inner_d = 0;
    for (int j = left; j < right; ++j)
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

    out[0] = accum_inner_h;
    out[1] = accum_inner_v;
    out[2] = accum_inner_d;
}

float adm_csf_den_s123_finish(uint64_t accum_h, uint64_t accum_v, uint64_t accum_d, int scale, uint32_t shift_accum,
        uint32_t shift_cub, int w, int h,
        const AdmCsf *csf)
{
    const float *const rfactor = csf->factor;

    const uint32_t accum_convert_float[3] = { 32, 27, 23 };
    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left;
    const int bottom = h - top;

    /**
     * All the results are converted to floating-point to calculate the scores
     * For all scales the final shift is 3*shifts from dwt - total shifts done here
     */
    double shift_csf = pow(2, (accum_convert_float[scale - 1] - shift_accum - shift_cub));
    double csf_h = (double)(accum_h / shift_csf) * pow(rfactor[0], 3);
    double csf_v = (double)(accum_v / shift_csf) * pow(rfactor[1], 3);
    double csf_d = (double)(accum_d / shift_csf) * pow(rfactor[2], 3);

    float powf_add = powf((bottom - top) * (right - left) * csf->noise_weight, 1.0f / 3.0f);
    float den_scale_h = powf(csf_h, 1.0f / 3.0f) + powf_add;
    float den_scale_v = powf(csf_v, 1.0f / 3.0f) + powf_add;
    float den_scale_d = powf(csf_d, 1.0f / 3.0f) + powf_add;

    return (den_scale_h + den_scale_v + den_scale_d);
}

static void adm_cm_row_csf(int32_t *sum_dst, int32_t *cen_dst, int16_t *const dec[3], const uint16_t rfactor[3],
                           int row, int stride, int col0, int n,
                           const int32_t *t_a, const int32_t *t_b, int32_t *t_dst)
{
    static const int32_t add_k[3] = { 16384, 16384, 65535 };
    static const int shift_k[3] = { 15, 15, 17 };
    const size_t off = (size_t)row * stride + col0;
    for (int p = 0; p < n; p++) {
        int32_t sum = 0, cen = 0;
        for (int b = 0; b < 3; b++) {
            const int32_t dst_val = rfactor[b] * (int32_t)dec[b][off + p];
            const int32_t a = abs((int32_t)(int16_t)((dst_val + add_k[b]) >> shift_k[b]));
            const int32_t m1 = ONE_BY_30 * a;
            const int16_t flt = (int16_t)((m1 + 2048) >> 12);
            sum += flt;
            cen += (int16_t)(((2 * m1) + 2048) >> 12) - flt;
        }
        sum_dst[p] = sum;
        if (cen_dst)
            cen_dst[p] = cen;
        if (t_dst)
            t_dst[p] = t_a[p] + t_b[p] + sum;
    }
}

static void adm_cm_row_csf_edge(int32_t *sum_dst, int32_t *cen_dst, int16_t *const dec[3], const uint16_t rfactor[3],
                                int row, int stride, int start_col, int n_t, bool pad_l, bool pad_r,
                                const int32_t *t_a, const int32_t *t_b, int32_t *t_dst)
{
    const int l = pad_l, r = pad_r;
    adm_cm_row_csf(sum_dst + l, cen_dst ? cen_dst + l : NULL, dec, rfactor, row, stride, start_col - 1 + l,
                   n_t - l - r, t_a ? t_a + l : NULL, t_b ? t_b + l : NULL, t_dst ? t_dst + l : NULL);
    if (pad_l) {
        sum_dst[0] = sum_dst[2];
        if (cen_dst) cen_dst[0] = cen_dst[2];
        if (t_dst) t_dst[0] = t_dst[2];
    }
    if (pad_r) {
        sum_dst[n_t - 1] = sum_dst[n_t - 2];
        if (cen_dst) cen_dst[n_t - 1] = cen_dst[n_t - 2];
        if (t_dst) t_dst[n_t - 1] = t_dst[n_t - 2];
    }
}

static void i4_adm_cm_row_csf(int32_t *sum_dst, int32_t *cen_dst, int32_t *const dec[3], const uint32_t rfactor[3],
                              int32_t add_dst, int32_t add_flt, int row, int stride, int col0, int n)
{
    const size_t off = (size_t)row * stride + col0;
    for (int p = 0; p < n; p++) {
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

static void i4_adm_cm_row_csf_edge(int32_t *sum_dst, int32_t *cen_dst, int32_t *const dec[3], const uint32_t rfactor[3],
                                   int32_t add_dst, int32_t add_flt, int row, int stride, int start_col, int n_t,
                                   bool pad_l, bool pad_r)
{
    const int l = pad_l, r = pad_r;
    i4_adm_cm_row_csf(sum_dst + l, cen_dst ? cen_dst + l : NULL, dec, rfactor, add_dst, add_flt, row, stride,
                      start_col - 1 + l, n_t - l - r);
    if (pad_l) {
        sum_dst[0] = sum_dst[2];
        if (cen_dst) cen_dst[0] = cen_dst[2];
    }
    if (pad_r) {
        sum_dst[n_t - 1] = sum_dst[n_t - 2];
        if (cen_dst) cen_dst[n_t - 1] = cen_dst[n_t - 2];
    }
}

void adm_dwt_decouple_cm(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    const int np = 2 * n_vd;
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

    const int n_out = end_col - start_col;
    const int n_t = n_out + 2;
    const int n_tp = (n_t + 15) & ~15;
    int dec_left, dec_right;
    adm_decouple_cols(w, &dec_left, &dec_right);
    const int pipe_c0 = buf->dwt_col0 > 0 ? buf->dwt_col0 : 0;
    const int pipe_c1 = buf->dwt_col1 < w ? buf->dwt_col1 : w;
    int pipe_in0 = 0, pipe_in1 = 0;
    dwt2_tap_range(buf->pipe_w, pipe_c0, pipe_c1, &pipe_in0, &pipe_in1);
#define DEC_ROW(r) do { \
        adm_pipe_dwt_row(buf, (r), src_stride, pipe_in0, pipe_in1); \
        adm_decouple_row(buf, ADM_RING_ROW(r), ADM_RING_ROW(r), dec_left, dec_right, src_stride, buf->enhn_gain_limit, buf->div_lookup); \
        if ((r) >= top && (r) < bottom) { \
            uint64_t ds[3]; \
            adm_csf_den_scale_row(&buf->ref_dwt2, ADM_RING_ROW(r), left, right, src_stride, ds); \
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
        int32_t *row_sum[4][3], *t_row[4], *cen_cur[4], *cen_next[4];
        for (int p = 0; p < np; p++) {
            int32_t *base = buf->cm_scratch + (size_t)p * 6 * n_tp;
            row_sum[p][0] = base; row_sum[p][1] = base + n_tp; row_sum[p][2] = base + 2 * n_tp;
            t_row[p] = base + 3 * n_tp; cen_cur[p] = base + 4 * n_tp; cen_next[p] = base + 5 * n_tp;
        }
        if (!edge_r)
            DEC_ROW(start_row - 1);
        DEC_ROW(start_row);
        for (int p = 0; p < np; p++) {
            if (!edge_r)
                adm_cm_row_csf_edge(row_sum[p][0], NULL, csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(start_row - 1), src_stride,
                                    start_col, n_t, edge_c, edge_c, NULL, NULL, NULL);
            adm_cm_row_csf_edge(row_sum[p][1], cen_cur[p], csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(start_row), src_stride,
                                start_col, n_t, edge_c, edge_c, NULL, NULL, NULL);
        }

        for (int i = start_row; i < end_row; ++i) {
            const bool last = edge_r && i == h - 1;
            if (!last)
                DEC_ROW(i + 1);
            int64_t inner[4][3] = { { 0 } };
            for (int p = 0; p < np; p++) {
                if (last) {
                    memcpy(row_sum[p][2], row_sum[p][1], n_t * sizeof(int32_t));
                    for (int q = 0; q < n_t; q++)
                        t_row[p][q] = row_sum[p][0][q] + row_sum[p][1][q] + row_sum[p][2][q];
                } else if (edge_r && i == 0) {
                    adm_cm_row_csf_edge(row_sum[p][2], cen_next[p], csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(i + 1), src_stride,
                                        start_col, n_t, edge_c, edge_c, NULL, NULL, NULL);
                    memcpy(row_sum[p][0], row_sum[p][2], n_t * sizeof(int32_t));
                    for (int q = 0; q < n_t; q++)
                        t_row[p][q] = row_sum[p][0][q] + row_sum[p][1][q] + row_sum[p][2][q];
                } else {
                    adm_cm_row_csf_edge(row_sum[p][2], cen_next[p], csf_dec[p & 1], i_rfactor[p >> 1], ADM_RING_ROW(i + 1), src_stride,
                                        start_col, n_t, edge_c, edge_c, row_sum[p][0], row_sum[p][1], t_row[p]);
                }
            }

            for (int q = 0; q < n_out; q++) {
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
                for (int k = 0; k < 3; k++)
                    accum[p][k] += (inner[p][k] + add_shift_inner_accum) >> shift_inner_accum;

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
        float f_accum_h = (float)(accum_h / pow(2, (52 - shift_xhcub - shift_inner_accum)));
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

void i4_adm_dwt_decouple_cm(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    const int np = 2 * n_vd;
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

    const int n_out = end_col - start_col;
    const int n_t = n_out + 2;
    const int n_tp = (n_t + 15) & ~15;
    int dec_left, dec_right;
    adm_decouple_cols(w, &dec_left, &dec_right);
    const int pipe_c0 = buf->dwt_col0 > 0 ? buf->dwt_col0 : 0;
    const int pipe_c1 = buf->dwt_col1 < w ? buf->dwt_col1 : w;
    int pipe_in0 = 0, pipe_in1 = 0;
    dwt2_tap_range(buf->pipe_w, pipe_c0, pipe_c1, &pipe_in0, &pipe_in1);
#define DEC_ROW(r) do { \
        adm_pipe_dwt_row_s123(buf, scale, (r), src_stride, pipe_in0, pipe_in1); \
        adm_decouple_s123_row(buf, ADM_RING_ROW(r), ADM_RING_ROW(r), dec_left, dec_right, src_stride, buf->enhn_gain_limit, buf->div_lookup); \
        if ((r) >= top && (r) < bottom) { \
            uint64_t ds[3]; \
            adm_csf_den_s123_row(&buf->i4_ref_dwt2, scale, ADM_RING_ROW(r), left, right, src_stride, buf->den_shift_cub, ds); \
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
        int32_t *row_sum[4][3], *t_row[4], *cen_cur[4], *cen_next[4];
        for (int p = 0; p < np; p++) {
            int32_t *base = buf->cm_scratch + (size_t)p * 6 * n_tp;
            row_sum[p][0] = base; row_sum[p][1] = base + n_tp; row_sum[p][2] = base + 2 * n_tp;
            t_row[p] = base + 3 * n_tp; cen_cur[p] = base + 4 * n_tp; cen_next[p] = base + 5 * n_tp;
        }
        if (!edge_r)
            DEC_ROW(start_row - 1);
        DEC_ROW(start_row);
        for (int p = 0; p < np; p++) {
            if (!edge_r)
                i4_adm_cm_row_csf_edge(row_sum[p][0], NULL, csf_dec[p & 1], rfactor[p >> 1], add_bef_shift_dst[scale - 1],
                                       add_bef_shift_flt[scale - 1], ADM_RING_ROW(start_row - 1), src_stride, start_col, n_t,
                                       edge_c, edge_c);
            i4_adm_cm_row_csf_edge(row_sum[p][1], cen_cur[p], csf_dec[p & 1], rfactor[p >> 1], add_bef_shift_dst[scale - 1],
                                   add_bef_shift_flt[scale - 1], ADM_RING_ROW(start_row), src_stride, start_col, n_t,
                                   edge_c, edge_c);
        }

        for (int i = start_row; i < end_row; ++i) {
            const bool last = edge_r && i == h - 1;
            if (!last)
                DEC_ROW(i + 1);
            int64_t inner[4][3] = { { 0 } };
            for (int p = 0; p < np; p++) {
                if (last) {
                    memcpy(row_sum[p][2], row_sum[p][1], n_t * sizeof(int32_t));
                } else {
                    i4_adm_cm_row_csf_edge(row_sum[p][2], cen_next[p], csf_dec[p & 1], rfactor[p >> 1], add_bef_shift_dst[scale - 1],
                                           add_bef_shift_flt[scale - 1], ADM_RING_ROW(i + 1), src_stride, start_col, n_t,
                                           edge_c, edge_c);
                    if (edge_r && i == 0)
                        memcpy(row_sum[p][0], row_sum[p][2], n_t * sizeof(int32_t));
                }
                for (int q = 0; q < n_t; q++)
                    t_row[p][q] = row_sum[p][0][q] + row_sum[p][1][q] + row_sum[p][2][q];
            }

            for (int q = 0; q < n_out; q++) {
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
                for (int k = 0; k < 3; k++)
                    accum[p][k] += (inner[p][k] + add_shift_inner_accum) >> shift_inner_accum;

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

static inline int32_t dwt2_filter4(const int16_t *f, int32_t s0, int32_t s1, int32_t s2, int32_t s3, int32_t add,
                                   int shift)
{
    const int32_t accum = f[0] * s0 + f[1] * s1 + f[2] * s2 + f[3] * s3;
    return (accum + add) >> shift;
}

static inline int32_t dwt2_filter4_i64(const int16_t *f, int32_t s0, int32_t s1, int32_t s2, int32_t s3, int32_t add,
                                       int shift)
{
    const int64_t accum = (int64_t)f[0] * s0 + (int64_t)f[1] * s1 + (int64_t)f[2] * s2 + (int64_t)f[3] * s3;
    return (int32_t)((accum + add) >> shift);
}

static inline void adm_dwt2_row_impl(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w,
                                     int src_stride, int dst_stride, bool wide, int bits, int i, int hvd_row,
                                     int col_in0, int col_in1)
{
    const int16_t *filter[2] = { dwt2_db2_coeffs_lo, dwt2_db2_coeffs_hi };
    const int half = 1 << (bits - 1);
    int **ind_y = buf->ind_y;
    int **ind_x = buf->ind_x;

    int16_t *tmp_base = buf->tmp_ref;
    int16_t *tmp[2] = { tmp_base, tmp_base + w };
    int16_t *out[2][2] = {
        { NULL, dst->band_v + hvd_row * dst_stride },
        { dst->band_h + hvd_row * dst_stride, dst->band_d + hvd_row * dst_stride },
    };

    /* Vertical pass. */
    int row[4];
    for (int k = 0; k < 4; k++)
        row[k] = ind_y[k][i] * src_stride;
    for (int j = col_in0; j < col_in1; ++j) {
        int32_t s[4];
        for (int k = 0; k < 4; k++)
            s[k] = (wide ? ((const uint16_t *)src)[row[k] + j] : ((const uint8_t *)src)[row[k] + j]) - half;
        for (int f = 0; f < 2; f++)
            tmp[f][j] = dwt2_filter4(filter[f], s[0], s[1], s[2], s[3], half, bits);
    }

    /* Horizontal pass (lo and hi). */
    for (int j = 0; j < (w + 1) / 2; ++j) {
        for (int v = 0; v < 2; v++) {
            const int16_t *t = tmp[v];
            const int s0 = t[ind_x[0][j]], s1 = t[ind_x[1][j]], s2 = t[ind_x[2][j]], s3 = t[ind_x[3][j]];
            for (int f = 0; f < 2; f++) {
                const int32_t val = dwt2_filter4(filter[f], s0, s1, s2, s3, 32768, 16);
                if (v == 0 && f == 0)
                    adm_dwt_ll_store(dst, i, dst_stride, j, val);
                else
                    out[v][f][j] = val;
            }
        }
    }
}

void adm_dwt2_8_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h, int src_stride,
                    int dst_stride, int i, int hvd_row, int col_in0, int col_in1)
{
    (void) h;
    adm_dwt2_row_impl(src, dst, buf, w, src_stride, dst_stride, false, 8, i, hvd_row, col_in0, col_in1);
}

static inline void adm_dwt2_lo_impl(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h,
                                    int src_stride, int dst_stride, int wide, int bits)
{
    const int16_t *filter_lo = dwt2_db2_coeffs_lo;

    const int16_t shift_VP = bits;
    const int16_t shift_HP = 16;
    const int32_t add_shift_VP = 1 << (bits - 1);
    const int32_t add_shift_HP = 32768;

    int **ind_y = buf->ind_y;
    int **ind_x = buf->ind_x;

    int16_t *tmplo = (int16_t *)buf->tmp_ref;
    int32_t accum;

    for (int i = 0; i < (h + 1) / 2; ++i) {
        /* Vertical pass. */
        for (int j = 0; j < w; ++j) {
            uint16_t u_s[4];
            for (int k = 0; k < 4; ++k) {
                const size_t idx = (size_t)ind_y[k][i] * src_stride + j;
                u_s[k] = wide ? ((const uint16_t *)src)[idx] : ((const uint8_t *)src)[idx];
            }

            accum = 0;
            for (int k = 0; k < 4; ++k)
                accum += (int32_t)filter_lo[k] * (int32_t)u_s[k];

            /* normalizing is done for range from(0 to N) to (-N/2 to N/2) */
            accum -= (int32_t)dwt2_db2_coeffs_lo_sum * add_shift_VP;

            tmplo[j] = (accum + add_shift_VP) >> shift_VP;
        }

        /* Horizontal pass */
        for (int j = 0; j < (w + 1) / 2; ++j) {
            accum = 0;
            for (int k = 0; k < 4; ++k)
                accum += (int32_t)filter_lo[k] * tmplo[ind_x[k][j]];
            adm_dwt_ll_store(dst, i, dst_stride, j, (accum + add_shift_HP) >> shift_HP);
        }
    }
}

static void adm_dwt2_8_lo(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h, int src_stride,
                          int dst_stride)
{
    adm_dwt2_lo_impl(src, dst, buf, w, h, src_stride, dst_stride, 0, 8);
}

static void adm_dwt2_16_lo(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h, int src_stride,
                           int dst_stride)
{
    adm_dwt2_lo_impl(src, dst, buf, w, h, src_stride, dst_stride, 1, buf->bpc);
}

void adm_dwt2_16_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h, int src_stride,
                     int dst_stride, int i, int hvd_row, int col_in0, int col_in1)
{
    (void) h;
    adm_dwt2_row_impl(src, dst, buf, w, src_stride, dst_stride, true, buf->bpc, i, hvd_row, col_in0, col_in1);
}

void adm_dwt2_s123_combined_row(const int32_t *i4_ref_scale, const int32_t *i4_curr_dis,
                                   AdmBuffer *buf, int w, int h, int ref_stride,
                                   int dis_stride, int dst_stride, int scale, int i, int hvd_row,
    int col_in0, int col_in1)
{
    (void) h;
    int **ind_y = buf->ind_y;
    int **ind_x = buf->ind_x;

    const int16_t *filter[2] = { dwt2_db2_coeffs_lo, dwt2_db2_coeffs_hi };

    const int32_t add_bef_shift_round_VP[3] = { 0, 32768, 32768 };
    const int32_t add_bef_shift_round_HP[3] = { 16384, 32768, 16384 };
    const int16_t shift_VerticalPass[3] = { 0, 16, 16 };
    const int16_t shift_HorizontalPass[3] = { 15, 16, 15 };
    const int32_t add_vp = add_bef_shift_round_VP[scale - 1], add_hp = add_bef_shift_round_HP[scale - 1];
    const int shift_vp = shift_VerticalPass[scale - 1], shift_hp = shift_HorizontalPass[scale - 1];

    const int32_t *src[2] = { i4_ref_scale, i4_curr_dis };
    const int src_stride[2] = { ref_stride, dis_stride };
    int32_t *tmp_base = buf->tmp_ref;
    int32_t *tmp[2][2] = {
        { tmp_base, tmp_base + w },
        { tmp_base + 2 * w, tmp_base + 3 * w },
    };
    const i4_adm_dwt_band_t *dwt[2] = { &buf->i4_ref_dwt2, &buf->i4_dis_dwt2 };
    int32_t *out[2][2][2];
    for (int pic = 0; pic < 2; pic++) {
        out[pic][0][0] = dwt[pic]->band_a + i * dst_stride;
        out[pic][0][1] = dwt[pic]->band_v + hvd_row * dst_stride;
        out[pic][1][0] = dwt[pic]->band_h + hvd_row * dst_stride;
        out[pic][1][1] = dwt[pic]->band_d + hvd_row * dst_stride;
    }

    for (int j = col_in0; j < col_in1; ++j) {
        for (int pic = 0; pic < 2; pic++) {
            int32_t s[4];
            for (int k = 0; k < 4; k++)
                s[k] = src[pic][ind_y[k][i] * src_stride[pic] + j];
            for (int f = 0; f < 2; f++)
                tmp[pic][f][j] = dwt2_filter4_i64(filter[f], s[0], s[1], s[2], s[3], add_vp, shift_vp);
        }
    }

    /* Horizontal pass (lo and hi). */
    for (int j = 0; j < (w + 1) / 2; ++j) {
        for (int pic = 0; pic < 2; pic++) {
            for (int t = 0; t < 2; t++) {
                const int32_t *v = tmp[pic][t];
                const int32_t s0 = v[ind_x[0][j]], s1 = v[ind_x[1][j]], s2 = v[ind_x[2][j]], s3 = v[ind_x[3][j]];
                for (int f = 0; f < 2; f++)
                    out[pic][t][f][j] = dwt2_filter4_i64(filter[f], s0, s1, s2, s3, add_hp, shift_hp);
            }
        }
    }
}

void dwt2_tap_range(int n, int lo, int hi, int *tlo, int *thi)
{
    const int half = (n + 1) / 2;
    int mn = n, mx = -1;
    for (int i = lo; i < hi; i++) {
        int t[4];
        if (i == 0) {
            t[0] = 1; t[1] = 0; t[2] = 1; t[3] = 2;
        } else {
            const int c = 2 * i;
            t[0] = c - 1; t[1] = c; t[2] = c + 1; t[3] = c + 2;
            if (i >= half - 2) {
                for (int k = 0; k < 4; k++)
                    if (t[k] >= n)
                        t[k] = 2 * n - t[k] - 1;
            }
        }
        for (int k = 0; k < 4; k++) {
            if (t[k] < mn) mn = t[k];
            if (t[k] > mx) mx = t[k];
        }
    }
    *tlo = mn;
    *thi = mx + 1;
}

typedef struct AdmRegion { int r0, r1, c0, c1; } AdmRegion;

static void adm_dwt_regions(AdmRegion out[4], int w, int h)
{
    int wi[5], hi[5];
    AdmRegion use[4];
    wi[0] = w;
    hi[0] = h;
    for (int sc = 0; sc < 4; sc++) {
        const int bw = (wi[sc] + 1) / 2, bh = (hi[sc] + 1) / 2;
        wi[sc + 1] = bw;
        hi[sc + 1] = bh;
        int left = bw * ADM_BORDER_FACTOR - 0.5 - 1;
        int top = bh * ADM_BORDER_FACTOR - 0.5 - 1;
        if (left < 0) left = 0;
        if (top < 0) top = 0;
        int right = bw - left + 2;
        int bottom = bh - top + 2;
        if (right > bw) right = bw;
        if (bottom > bh) bottom = bh;
        use[sc] = (AdmRegion) { top, bottom, left, right };
    }
    out[3] = use[3];
    for (int sc = 2; sc >= 0; sc--) {
        int r0, r1, c0, c1;
        dwt2_tap_range(hi[sc + 1], out[sc + 1].r0, out[sc + 1].r1, &r0, &r1);
        dwt2_tap_range(wi[sc + 1], out[sc + 1].c0, out[sc + 1].c1, &c0, &c1);
        out[sc].r0 = use[sc].r0 < r0 ? use[sc].r0 : r0;
        out[sc].r1 = use[sc].r1 > r1 ? use[sc].r1 : r1;
        out[sc].c0 = use[sc].c0 < c0 ? use[sc].c0 : c0;
        out[sc].c1 = use[sc].c1 > c1 ? use[sc].c1 : c1;
    }
}

static void adm_select_scale(AdmBuffer *buf, int scale)
{
    const AdmScaleInfo *info = &buf->scales[scale];
    buf->ind_y = (int **)info->ind_y;
    buf->ind_x = (int **)info->ind_x;
    buf->dwt_row0 = info->row0;
    buf->dwt_row1 = info->row1;
    buf->dwt_col0 = info->col0;
    buf->dwt_col1 = info->col1;
}

static void adm_store_scale(const AdmState *s, AdmScore out[2], int scale, const float num[2], const float aim[2],
                            const float den[2])
{
    for (int v = 0; v < adm_n_view_dist(s); v++) {
        out[v].scores[2 * scale + 0] = num[v];
        out[v].scores[2 * scale + 1] = den[v];
        out[v].aim_scales[scale] = s->adm_skip_aim ? 0.0f : aim[v];
    }
}

static void adm_score_scale0(const AdmState *s, AdmBuffer *buf, int scale, const VmafPicture *ref_pic,
                             const VmafPicture *dis_pic, AdmScore out[2])
{
    float num[2] = { 0.0f, 0.0f }, aim[2] = { 0.0f, 0.0f }, den[2];
    const AdmScaleInfo *info = &buf->scales[scale];
    const int sample_shift = buf->bpc == 8 ? 0 : 1;
    const size_t ref_stride = ref_pic->stride[0] >> sample_shift;
    const size_t dis_stride = dis_pic->stride[0] >> sample_shift;
    if (s->adm_skip_scale0) {
        // skip scale 0 by downsampling by 2 using low-pass filters in DWT2
        s->dwt2_lo(ref_pic->data[0], &buf->ref_dwt2, buf, info->in_w, info->in_h, ref_stride, buf->stride);
        s->dwt2_lo(dis_pic->data[0], &buf->dis_dwt2, buf, info->in_w, info->in_h, dis_stride, buf->stride);
        den[0] = den[1] = 1e-10f;  // avoid divide by zero
        adm_store_scale(s, out, scale, num, aim, den);
        return;
    }
    buf->pipe_ref_stride = ref_stride;
    buf->pipe_dis_stride = dis_stride;
    buf->pipe_ref_src = ref_pic->data[0];
    buf->pipe_dis_src = dis_pic->data[0];
    buf->pipe_w = info->in_w;
    buf->pipe_h = info->in_h;
    buf->den_shift_accum = adm_den_shift_accum_scale0(info->w, info->h);
    const int n_vd = adm_n_view_dist(s);
    const AdmCsf *const csf[2] = { &s->csf[0][scale], &s->csf[1][scale] };
    buf->den_accum[0] = buf->den_accum[1] = buf->den_accum[2] = 0;
    s->adm_dwt_decouple_cm(buf, info->w, info->h, buf->stride, csf, n_vd, num, aim);
    for (int v = 0; v < n_vd; v++)
        den[v] = adm_csf_den_scale_finish(buf->den_accum[0], buf->den_accum[1], buf->den_accum[2],
                                          (int32_t)buf->den_shift_accum, info->w, info->h, csf[v]);
    adm_store_scale(s, out, scale, num, aim, den);
}

static void adm_score_scale123(const AdmState *s, AdmBuffer *buf, int scale, const VmafPicture *ref_pic,
                               const VmafPicture *dis_pic, AdmScore out[2])
{
    float num[2] = { 0.0f, 0.0f }, aim[2] = { 0.0f, 0.0f }, den[2] = { 1e-10f, 1e-10f };
    (void) ref_pic;
    (void) dis_pic;
    const AdmScaleInfo *info = &buf->scales[scale];
    buf->pipe_ref_stride = buf->pipe_dis_stride = buf->stride;
    buf->pipe_ref_src = buf->i4_ref_dwt2.band_a;
    buf->pipe_dis_src = buf->i4_dis_dwt2.band_a;
    buf->pipe_w = info->in_w;
    buf->pipe_h = info->in_h;
    adm_den_shifts_s123(info->w, info->h, &buf->den_shift_accum, &buf->den_shift_cub);
    const int n_vd = adm_n_view_dist(s);
    const AdmCsf *const csf[2] = { &s->csf[0][scale], &s->csf[1][scale] };
    buf->den_accum[0] = buf->den_accum[1] = buf->den_accum[2] = 0;
    s->i4_adm_dwt_decouple_cm(buf, info->w, info->h, buf->stride, scale, csf, n_vd, num, aim);
    for (int v = 0; v < n_vd; v++)
        den[v] = adm_csf_den_s123_finish(buf->den_accum[0], buf->den_accum[1], buf->den_accum[2], scale,
                                         buf->den_shift_accum, buf->den_shift_cub, info->w, info->h, csf[v]);
    adm_store_scale(s, out, scale, num, aim, den);
}

static void integer_compute_adm(AdmState *s, VmafPicture *ref_pic, VmafPicture *dis_pic,
                                AdmBuffer *buf, AdmScore out[2])
{
    // Evaluate ADM at one or two viewing distances (the second is used only
    // when adm_norm_view_dist_extra > 0). The DWT + decouple stages are
    // view-distance-independent, so they run once per scale; only the CSF
    // weighting + pooling is repeated per distance, reusing the shared buffers.
    for (int scale = 0; scale < 4; ++scale) {
        adm_select_scale(buf, scale);
        buf->scales[scale].score(s, buf, scale, ref_pic, dis_pic, out);
    }

    const int n_vd = adm_n_view_dist(s);
    const double numden_limit = 1e-10 * (buf->scales[0].in_w * buf->scales[0].in_h) / (1920.0 * 1080.0);

    for (int v = 0; v < n_vd; v++) {
        double num = 0, den = 0, aim_num = 0;
        for (int scale = 0; scale < 4; scale++) {
            num += out[v].scores[2 * scale + 0];
            den += out[v].scores[2 * scale + 1];
            aim_num += out[v].aim_scales[scale];
        }

        double num_v = num < numden_limit ? 0 : num;
        double den_v = den < numden_limit ? 0 : den;

        if (den_v == 0.0) {
            out[v].score = 1.0f;
        } else {
            // normalize AIM score by the DLM denominator
            out[v].aim = aim_num / den_v;
            out[v].score = num_v / den_v;
        }

        out[v].num = num_v;
        out[v].den = den_v;
    }
}

static inline void *init_index(int32_t **index, char *data_top, size_t stride)
{
    index[0] = (int32_t *)data_top; data_top += stride;
    index[1] = (int32_t *)data_top; data_top += stride;
    index[2] = (int32_t *)data_top; data_top += stride;
    index[3] = (int32_t *)data_top; data_top += stride;
    return data_top;
}

static inline void *i4_init_dwt_band(i4_adm_dwt_band_t *band, char *data_top,
                                     size_t stride_a, size_t stride_hvd)
{
    band->band_a = (int32_t *)data_top; data_top += stride_a;
    band->band_h = (int32_t *)data_top; data_top += stride_hvd;
    band->band_v = (int32_t *)data_top; data_top += stride_hvd;
    band->band_d = (int32_t *)data_top; data_top += stride_hvd;
    return data_top;
}

static inline void *init_dwt_band_hvd(adm_dwt_band_t *band, char *data_top, size_t stride)
{
    band->band_a32 = NULL;
    band->band_a = NULL;
    band->band_h = (int16_t *)data_top; data_top += stride;
    band->band_v = (int16_t *)data_top; data_top += stride;
    band->band_d = (int16_t *)data_top; data_top += stride;
    return data_top;
}

static inline void *i4_init_dwt_band_hvd(i4_adm_dwt_band_t *band, char *data_top, size_t stride)
{
    band->band_a = NULL;
    band->band_h = (int32_t *)data_top; data_top += stride;
    band->band_v = (int32_t *)data_top; data_top += stride;
    band->band_d = (int32_t *)data_top; data_top += stride;
    return data_top;
}

static inline size_t adm_ind_line_size(int n)
{
    return ALIGN_CEIL(((n + 1) / 2) * sizeof(int32_t));
}

static size_t adm_ind_mem_size(int w, int h)
{
    size_t size = 0;
    for (int sc = 0; sc < 4; sc++, w = (w + 1) / 2, h = (h + 1) / 2)
        size += 4 * (adm_ind_line_size(w) + adm_ind_line_size(h));
    return size;
}

static void adm_scales_init(AdmBuffer *buf, int w, int h)
{
    AdmRegion roi[4];
    const bool use_roi = w >= 64 && h >= 64;
    if (use_roi)
        adm_dwt_regions(roi, w, h);
    char *ind_top = buf->ind_mem;
    for (int sc = 0, sw = w, sh = h; sc < 4; sc++) {
        const int in_w = sw, in_h = sh;
        sw = (sw + 1) / 2;
        sh = (sh + 1) / 2;
        AdmScaleInfo info = {
            .in_w = in_w, .in_h = in_h, .w = sw, .h = sh,
            .row0 = use_roi ? roi[sc].r0 : 0, .row1 = use_roi ? roi[sc].r1 : INT_MAX,
            .col0 = use_roi ? roi[sc].c0 : 0, .col1 = use_roi ? roi[sc].c1 : INT_MAX,
            .score = sc == 0 ? adm_score_scale0 : adm_score_scale123,
        };
        ind_top = init_index(info.ind_x, ind_top, adm_ind_line_size(in_w));
        ind_top = init_index(info.ind_y, ind_top, adm_ind_line_size(in_h));
        dwt2_src_indices_filt(info.ind_y, info.ind_x, in_w, in_h);
        buf->scales[sc] = info;
    }
    buf->ind_x = buf->scales[0].ind_x;
    buf->ind_y = buf->scales[0].ind_y;
}

int adm_buffer_alloc(AdmBuffer *buf, int w, int h)
{
    memset(buf, 0, sizeof(*buf));

    buf->ind_size_x   = ALIGN_CEIL(((w + 1) / 2) * sizeof(int32_t));
    buf->stride       = buf->ind_size_x / sizeof(int32_t);
    const size_t buf_sz_one = buf->ind_size_x * ((h + 1) / 2);
    const size_t ring_i16 = ALIGN_CEIL(ADM_RING_ROWS * (buf->ind_size_x / 2));
    const size_t ring_i32 = ALIGN_CEIL(ADM_RING_ROWS * buf->ind_size_x);
    const size_t n_rings = 12;
    const size_t data_sz = n_rings * ring_i16
                         + 2 * buf_sz_one + n_rings * ring_i32;

    buf->data_buf = aligned_malloc(data_sz, MAX_ALIGN);
    if (!buf->data_buf) goto fail;
    memset(buf->data_buf, 0, data_sz);
    buf->tmp_ref = aligned_malloc(ALIGN_CEIL(w * sizeof(int32_t)) * 4, MAX_ALIGN);
    if (!buf->tmp_ref) goto fail;
    buf->ind_mem = aligned_malloc(adm_ind_mem_size(w, h), MAX_ALIGN);
    if (!buf->ind_mem) goto fail;
    const size_t cm_row_n = (buf->stride + 15) & ~15;
    buf->cm_scratch = aligned_malloc((4 * 6 * (cm_row_n + 64) + 64) * sizeof(int32_t), MAX_ALIGN);
    if (!buf->cm_scratch) goto fail;
    buf->dwt_row0 = buf->dwt_col0 = 0;
    buf->dwt_row1 = buf->dwt_col1 = INT_MAX;

    void *data_top = buf->data_buf;
    data_top = init_dwt_band_hvd(&buf->ref_dwt2, data_top, ring_i16);
    data_top = init_dwt_band_hvd(&buf->dis_dwt2, data_top, ring_i16);
    data_top = init_dwt_band_hvd(&buf->decouple_r, data_top, ring_i16);
    data_top = init_dwt_band_hvd(&buf->decouple_a, data_top, ring_i16);

    data_top = i4_init_dwt_band(&buf->i4_ref_dwt2, data_top, buf_sz_one, ring_i32);
    data_top = i4_init_dwt_band(&buf->i4_dis_dwt2, data_top, buf_sz_one, ring_i32);
    data_top = i4_init_dwt_band_hvd(&buf->i4_decouple_r, data_top, ring_i32);
    data_top = i4_init_dwt_band_hvd(&buf->i4_decouple_a, data_top, ring_i32);

    buf->ref_dwt2.band_a32 = buf->i4_ref_dwt2.band_a;
    buf->dis_dwt2.band_a32 = buf->i4_dis_dwt2.band_a;

    adm_scales_init(buf, w, h);

    div_lookup_generator();

    return 0;

fail:
    adm_buffer_free(buf);
    return -ENOMEM;
}

void adm_buffer_free(AdmBuffer *buf)
{
    if (buf->data_buf)    aligned_free(buf->data_buf);
    if (buf->tmp_ref)     aligned_free(buf->tmp_ref);
    if (buf->ind_mem)     aligned_free(buf->ind_mem);
    if (buf->cm_scratch)  aligned_free(buf->cm_scratch);
    memset(buf, 0, sizeof(*buf));
}

void adm_init_dispatch(AdmState *s)
{
    const unsigned cpu_flags = vmaf_get_cpu_flags();
    const int bpc = s->buf.bpc;

    s->adm_dwt_decouple_cm = adm_dwt_decouple_cm;
    s->i4_adm_dwt_decouple_cm = i4_adm_dwt_decouple_cm;
    s->dwt2_lo = bpc == 8 ? adm_dwt2_8_lo : adm_dwt2_16_lo;
    s->buf.dwt2_row = bpc == 8 ? adm_dwt2_8_row : adm_dwt2_16_row;
    s->buf.dwt2_row_s123 = adm_dwt2_s123_combined_row;

#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2) {
        s->adm_dwt_decouple_cm = adm_dwt_decouple_cm_avx2;
        s->i4_adm_dwt_decouple_cm = i4_adm_dwt_decouple_cm_avx2;
        s->buf.dwt2_row_s123 = adm_dwt2_s123_combined_avx2_row;
        s->buf.dwt2_row = bpc == 8 ? adm_dwt2_8_avx2_row : adm_dwt2_16_avx2_row;
    }
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512) {
        s->adm_dwt_decouple_cm = s->adm_approx_cube ? adm_dwt_decouple_cm_approx_avx512 : adm_dwt_decouple_cm_avx512;
        s->i4_adm_dwt_decouple_cm =
            s->adm_approx_cube ? i4_adm_dwt_decouple_cm_approx_avx512 : i4_adm_dwt_decouple_cm_avx512;
        s->buf.dwt2_row_s123 = adm_dwt2_s123_combined_avx512_row;
        s->buf.dwt2_row = bpc == 8 ? adm_dwt2_8_avx512_row : adm_dwt2_16_avx512_row;
    }
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON) {
        s->adm_dwt_decouple_cm = adm_dwt_decouple_cm_neon;
        s->i4_adm_dwt_decouple_cm = i4_adm_dwt_decouple_cm_neon;
        s->buf.dwt2_row_s123 = adm_dwt2_s123_combined_neon_row;
        s->buf.dwt2_row = bpc == 8 ? adm_dwt2_8_neon_row : adm_dwt2_16_neon_row;
    }
#else
    (void) cpu_flags;
#endif
}

static int init(VmafFeatureExtractor *fex, enum VmafPixelFormat pix_fmt,
                unsigned bpc, unsigned w, unsigned h)
{
    AdmState *s = fex->priv;
    (void) pix_fmt;

    // current implementation is limited by the 16-bit data pipeline, thus
    // cannot handle an angular frequency smaller than 1080p * 3H
    const double nvd[2] = { s->adm_norm_view_dist, s->adm_norm_view_dist_extra };
    for (int v = 0; v < adm_n_view_dist(s); v++) {
        if (nvd[v] * s->adm_ref_display_height <
            DEFAULT_ADM_NORM_VIEW_DIST * DEFAULT_ADM_REF_DISPLAY_HEIGHT)
            return -EINVAL;
    }

    if (adm_buffer_alloc(&s->buf, w, h)) goto fail;
    s->buf.bpc = bpc;
    adm_init_dispatch(s);
    s->buf.enhn_gain_limit = s->adm_enhn_gain_limit;
    s->buf.div_lookup = div_lookup;
    adm_csf_init(s);
    s->feature_name_dict =
        vmaf_feature_name_dict_from_provided_features(fex->provided_features,
                fex->options, s);
    if (!s->feature_name_dict) goto fail;

    // When a secondary viewing distance is requested, build a second
    // feature-name dictionary rendered as if adm_norm_view_dist were
    // adm_norm_view_dist_extra. The secondary scores are then registered under the
    // same base feature names, so they carry the nvd suffix a second model at
    // that viewing distance expects to look up.
    if (s->adm_norm_view_dist_extra > 0.0) {
        const double primary_nvd = s->adm_norm_view_dist;
        s->adm_norm_view_dist = s->adm_norm_view_dist_extra;
        s->feature_name_dict_extra =
            vmaf_feature_name_dict_from_provided_features(fex->provided_features,
                    fex->options, s);
        s->adm_norm_view_dist = primary_nvd;
        if (!s->feature_name_dict_extra) goto fail;
    }

    return 0;

fail:
    adm_buffer_free(&s->buf);
    vmaf_dictionary_free(&s->feature_name_dict);
    vmaf_dictionary_free(&s->feature_name_dict_extra);
    return -ENOMEM;
}

typedef struct {
    const char *name;
    double val;
} AdmFeature;

static int adm_append(VmafFeatureCollector *feature_collector, VmafDictionary *dict, unsigned index,
                      const AdmFeature *feats, size_t n)
{
    int err = 0;
    for (size_t i = 0; i < n; i++)
        err |= vmaf_feature_collector_append_with_dict(feature_collector, dict, feats[i].name, feats[i].val, index);
    return err;
}

static int extract(VmafFeatureExtractor *fex,
                   VmafPicture *ref_pic, VmafPicture *ref_pic_90,
                   VmafPicture *dist_pic, VmafPicture *dist_pic_90,
                   unsigned index, VmafFeatureCollector *feature_collector)
{
    AdmState *s = fex->priv;
    int err = 0;

    (void) ref_pic_90;
    (void) dist_pic_90;

    // One or two viewing distances. Each registers under the same base feature
    // names via its own dictionary; dict[1] renders the names with the
    // adm_norm_view_dist_extra suffix that a second model at that distance
    const int n_vd = adm_n_view_dist(s);
    VmafDictionary *dict[2] = { s->feature_name_dict, s->feature_name_dict_extra };
    AdmScore out[2] = {{ 0 }};

    integer_compute_adm(s, ref_pic, dist_pic, &s->buf, out);

    for (int v = 0; v < n_vd; v++) {
        const double *sc = out[v].scores;
        const AdmFeature feats[] = {
            { "VMAF_integer_feature_adm2_score", out[v].score },
            { "VMAF_integer_feature_aim_score", out[v].aim },
            { "VMAF_integer_feature_adm3_score",
              MAX(out[v].score * s->adm_dlm_weight + (1 - out[v].aim) * (1 - s->adm_dlm_weight), s->adm_min_val) },
            { "integer_adm_scale0", sc[0] / sc[1] },
            { "integer_adm_scale1", sc[2] / sc[3] },
            { "integer_adm_scale2", sc[4] / sc[5] },
            { "integer_adm_scale3", sc[6] / sc[7] },
        };
        err |= adm_append(feature_collector, dict[v], index, feats, sizeof(feats) / sizeof(feats[0]));
    }

    if (!s->debug) return err;

    // debug features: primary distance only
    const AdmScore *p = &out[0];
    const AdmFeature debug_feats[] = {
        { "integer_adm", p->score },
        { "integer_adm_num", p->num },
        { "integer_adm_den", p->den },
        { "integer_adm_num_scale0", p->scores[0] },
        { "integer_adm_den_scale0", p->scores[1] },
        { "integer_adm_num_scale1", p->scores[2] },
        { "integer_adm_den_scale1", p->scores[3] },
        { "integer_adm_num_scale2", p->scores[4] },
        { "integer_adm_den_scale2", p->scores[5] },
        { "integer_adm_num_scale3", p->scores[6] },
        { "integer_adm_den_scale3", p->scores[7] },
    };
    return err | adm_append(feature_collector, s->feature_name_dict, index, debug_feats,
                            sizeof(debug_feats) / sizeof(debug_feats[0]));
}

static int close(VmafFeatureExtractor *fex)
{
    AdmState *s = fex->priv;

    adm_buffer_free(&s->buf);
    vmaf_dictionary_free(&s->feature_name_dict);
    vmaf_dictionary_free(&s->feature_name_dict_extra);

    return 0;
}

static const char *provided_features[] = {
    "VMAF_integer_feature_adm2_score", "VMAF_integer_feature_aim_score", "VMAF_integer_feature_adm3_score",
    "integer_adm_scale0", "integer_adm_scale1", "integer_adm_scale2", "integer_adm_scale3",
    "integer_adm", "integer_adm_num", "integer_adm_den",
    "integer_adm_num_scale0", "integer_adm_den_scale0", "integer_adm_num_scale1",
    "integer_adm_den_scale1", "integer_adm_num_scale2", "integer_adm_den_scale2",
    "integer_adm_num_scale3", "integer_adm_den_scale3",
    NULL
};

// Merge hook (see VmafFeatureExtractor.merge): fold a second adm extractor that
// is identical except for adm_norm_view_dist into this one, so both viewing
// distances are evaluated from a single shared DWT/decouple.
static int adm_try_merge_view_dist(VmafFeatureExtractorContext *existing,
                                   VmafFeatureExtractorContext *incoming)
{
    AdmState *e = existing->fex->priv;
    AdmState *n = incoming->fex->priv;
    if (!e || !n) return 0;

    // At most two viewing distances per shared extractor, and the distances
    // must differ (identical configs are handled by the registry's dedup).
    if (e->adm_norm_view_dist_extra > 0.0 || n->adm_norm_view_dist_extra > 0.0)
        return 0;
    if (e->adm_norm_view_dist == n->adm_norm_view_dist) return 0;

    // Mergeable only if the two configurations are identical apart from the
    // viewing distance, since the fused extractor applies one parameter set to
    // the shared DWT/decouple and CSF stages. Reuse the framework's option
    // serialization -- the same basis the registry uses to dedup extractors --
    // by rendering both names with the viewing distance neutralized and
    // requiring a match. adm_skip_aim affects adm3 but is not a feature-param
    // (absent from the rendered name), so compare it explicitly.
    if (e->adm_skip_aim != n->adm_skip_aim) return 0;

    const double se = e->adm_norm_view_dist, sn = n->adm_norm_view_dist;
    e->adm_norm_view_dist = n->adm_norm_view_dist = DEFAULT_ADM_NORM_VIEW_DIST;
    char *fa = vmaf_feature_name_from_options(existing->fex->name,
                                              existing->fex->options, e);
    char *fb = vmaf_feature_name_from_options(incoming->fex->name,
                                              incoming->fex->options, n);
    e->adm_norm_view_dist = se;
    n->adm_norm_view_dist = sn;
    const int same = fa && fb && !strcmp(fa, fb);
    free(fa);
    free(fb);
    if (!same) return 0;

    // Fold the incoming viewing distance into the existing context: the parsed
    // private state for the synchronous path, and opts_dict so per-thread
    // worker contexts -- cloned by re-parsing opts_dict, not by copying priv --
    // inherit it. init() builds the secondary feature-name dictionary from it.
    e->adm_norm_view_dist_extra = n->adm_norm_view_dist;

    char buf[32];
    snprintf(buf, sizeof(buf), "%.17g", n->adm_norm_view_dist);
    int err = vmaf_dictionary_set(&existing->opts_dict,
                                  "adm_norm_view_dist_extra", buf, 0);
    if (err) {
        e->adm_norm_view_dist_extra = 0.0;
        return err;
    }

    return 1;
}

VmafFeatureExtractor vmaf_fex_integer_adm = {
    .name = "adm",
    .init = init,
    .extract = extract,
    .merge = adm_try_merge_view_dist,
    .options = options,
    .close = close,
    .priv_size = sizeof(AdmState),
    .provided_features = provided_features,
};
