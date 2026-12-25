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

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <checkasm/checkasm.h>
#include <checkasm/test.h>
#include <checkasm/utils.h>

#include "config.h"
#include "cpu.h"
#include "feature/integer_adm.h"

#if ARCH_X86
#include "feature/x86/adm_avx2.h"
#if HAVE_AVX512
#include "feature/x86/adm_avx512.h"
#endif
#elif ARCH_AARCH64
#include "feature/arm64/adm_neon.h"
#endif

#include "adm_ref.c"

typedef void (*adm_dwt2_8_fn)(const uint8_t *src, const adm_dwt_band_t *dst,
                               AdmBuffer *buf, int w, int h, int src_stride,
                               int dst_stride);
typedef void (*adm_dwt2_16_fn)(const uint16_t *src, const adm_dwt_band_t *dst,
                                AdmBuffer *buf, int w, int h, int src_stride,
                                int dst_stride);
typedef void (*adm_decouple_fn)(AdmBuffer *buf, int w, int h, int stride,
                                 double adm_enhn_gain_limit,
                                 int32_t *adm_div_lookup);
typedef float (*adm_dwt_decouple_cm_fn)(AdmBuffer *buf, int w, int h, int src_stride,
                                 const AdmCsf *csf,
                                 float *aim_score);
typedef float (*i4_adm_dwt_decouple_cm_fn)(AdmBuffer *buf, int w, int h, int src_stride,
                                    int scale, const AdmCsf *csf,
                                    float *aim_score);
typedef void (*adm_dwt2_s123_fn)(const int32_t *i4_ref_scale,
                                  const int32_t *i4_curr_dis, AdmBuffer *buf,
                                  int w, int h, int ref_stride,
                                  int dis_stride, int dst_stride, int scale);
typedef float (*adm_csf_den_scale_fn)(const adm_dwt_band_t *src, int w,
                                       int h, int src_stride,
                                       double adm_norm_view_dist,
                                       int adm_ref_display_height,
                                       int adm_csf_mode, double adm_csf_scale,
                                       double adm_csf_diag_scale,
                                       double adm_noise_weight);
typedef float (*adm_csf_den_s123_fn)(const i4_adm_dwt_band_t *src, int scale,
                                      int w, int h, int src_stride,
                                      double adm_norm_view_dist,
                                      int adm_ref_display_height,
                                      int adm_csf_mode, double adm_csf_scale,
                                      double adm_csf_diag_scale,
                                      double adm_noise_weight);

#if ARCH_X86 || ARCH_AARCH64
static void dwt2_8_rows(adm_dwt2_row_fn row_fn, const uint8_t *src, const adm_dwt_band_t *dst, AdmBuffer *buf,
                        int w, int h, int src_stride, int dst_stride)
{
    const int row_begin = buf->dwt_row0 > 0 ? buf->dwt_row0 : 0;
    const int row_end = buf->dwt_row1 < (h + 1) / 2 ? buf->dwt_row1 : (h + 1) / 2;
    const int col_begin = buf->dwt_col0 > 0 ? buf->dwt_col0 : 0;
    const int col_end = buf->dwt_col1 < (w + 1) / 2 ? buf->dwt_col1 : (w + 1) / 2;
    int col_in0, col_in1;
    dwt2_tap_range(w, col_begin, col_end, &col_in0, &col_in1);
    for (int i = row_begin; i < row_end; ++i)
        row_fn(src, dst, buf, w, h, src_stride, dst_stride, i, i, col_in0, col_in1);
}

static void dwt2_16_rows(adm_dwt2_row_fn row_fn, const uint16_t *src, const adm_dwt_band_t *dst, AdmBuffer *buf,
                         int w, int h, int src_stride, int dst_stride)
{
    const int row_begin = buf->dwt_row0 > 0 ? buf->dwt_row0 : 0;
    const int row_end = buf->dwt_row1 < (h + 1) / 2 ? buf->dwt_row1 : (h + 1) / 2;
    const int col_begin = buf->dwt_col0 > 0 ? buf->dwt_col0 : 0;
    const int col_end = buf->dwt_col1 < (w + 1) / 2 ? buf->dwt_col1 : (w + 1) / 2;
    int col_in0, col_in1;
    dwt2_tap_range(w, col_begin, col_end, &col_in0, &col_in1);
    for (int i = row_begin; i < row_end; ++i)
        row_fn(src, dst, buf, w, h, src_stride, dst_stride, i, i, col_in0, col_in1);
}

static void dwt2_s123_rows(adm_dwt2_s123_row_fn row_fn, const int32_t *i4_ref_scale, const int32_t *i4_curr_dis,
                           AdmBuffer *buf, int w, int h, int ref_stride, int dis_stride, int dst_stride, int scale)
{
    const int row_begin = buf->dwt_row0 > 0 ? buf->dwt_row0 : 0;
    const int row_end = buf->dwt_row1 < (h + 1) / 2 ? buf->dwt_row1 : (h + 1) / 2;
    const int col_begin = buf->dwt_col0 > 0 ? buf->dwt_col0 : 0;
    const int col_end = buf->dwt_col1 < (w + 1) / 2 ? buf->dwt_col1 : (w + 1) / 2;
    int col_in0, col_in1;
    dwt2_tap_range(w, col_begin, col_end, &col_in0, &col_in1);
    for (int i = row_begin; i < row_end; ++i)
        row_fn(i4_ref_scale, i4_curr_dis, buf, w, h, ref_stride, dis_stride, dst_stride, scale, i, i,
               col_in0, col_in1);
}

#define DWT2_ROW_WRAPPERS(isa) \
static void adm_dwt2_8_##isa(const uint8_t *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h, \
                             int src_stride, int dst_stride) \
{ dwt2_8_rows(adm_dwt2_8_##isa##_row, src, dst, buf, w, h, src_stride, dst_stride); } \
static void adm_dwt2_16_##isa(const uint16_t *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h, \
                              int src_stride, int dst_stride) \
{ dwt2_16_rows(adm_dwt2_16_##isa##_row, src, dst, buf, w, h, src_stride, dst_stride); } \
static void adm_dwt2_s123_combined_##isa(const int32_t *i4_ref_scale, const int32_t *i4_curr_dis, AdmBuffer *buf, \
                                         int w, int h, int ref_stride, int dis_stride, int dst_stride, int scale) \
{ dwt2_s123_rows(adm_dwt2_s123_combined_##isa##_row, i4_ref_scale, i4_curr_dis, buf, w, h, ref_stride, \
                 dis_stride, dst_stride, scale); }

typedef void (*adm_decouple_row_fn)(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                                    double adm_enhn_gain_limit, int32_t *adm_div_lookup);
static void decouple_rows(adm_decouple_row_fn row_fn, AdmBuffer *buf, int w, int h, int stride,
                          double adm_enhn_gain_limit, int32_t *adm_div_lookup)
{
    int left = w * ADM_BORDER_FACTOR - 0.5 - 1; // -1 for filter tap
    int top = h * ADM_BORDER_FACTOR - 0.5 - 1;
    int right = w - left + 2; // +2 for filter tap
    int bottom = h - top + 2;
    if (left < 0) left = 0;
    if (right > w) right = w;
    if (top < 0) top = 0;
    if (bottom > h) bottom = h;
    for (int i = top; i < bottom; ++i)
        row_fn(buf, i, i, left, right, stride, adm_enhn_gain_limit, adm_div_lookup);
}

#define DECOUPLE_ROW_WRAPPERS(isa) \
static void adm_decouple_##isa(AdmBuffer *buf, int w, int h, int stride, double limit, int32_t *lookup) \
{ decouple_rows(adm_decouple_##isa##_row, buf, w, h, stride, limit, lookup); } \
static void adm_decouple_s123_##isa(AdmBuffer *buf, int w, int h, int stride, double limit, int32_t *lookup) \
{ decouple_rows(adm_decouple_s123_##isa##_row, buf, w, h, stride, limit, lookup); }
#endif

#if ARCH_X86
typedef void (*adm_den_row_fn)(const adm_dwt_band_t *src, int row, int left, int right, int src_stride,
                               uint64_t out[3]);
typedef void (*adm_den_s123_row_fn)(const i4_adm_dwt_band_t *src, int scale, int row, int left, int right,
                                    int src_stride, uint32_t shift_cub, uint64_t out[3]);

static float den_scale_rows(adm_den_row_fn row_fn, const adm_dwt_band_t *src, int w, int h, int src_stride,
                            double nvd, int display_height, int mode, double csf_scale, double csf_diag_scale,
                            double noise_weight)
{
    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left;
    const int bottom = h - top;
    int32_t shift_accum = (int32_t)ceil(log2((bottom - top) * (right - left)) - 20);
    shift_accum = shift_accum > 0 ? shift_accum : 0;
    const int32_t add = shift_accum > 0 ? (1 << (shift_accum - 1)) : 0;
    uint64_t accum[3] = { 0, 0, 0 };
    for (int i = top; i < bottom; ++i) {
        uint64_t row_sum[3];
        row_fn(src, i, left, right, src_stride, row_sum);
        for (int k = 0; k < 3; k++)
            accum[k] += (row_sum[k] + add) >> shift_accum;
    }
    AdmCsf csf[4];
    ref_csf_init(csf, nvd, display_height, mode, csf_scale, csf_diag_scale, noise_weight);
    return adm_csf_den_scale_finish(accum[0], accum[1], accum[2], shift_accum, w, h, &csf[0]);
}

static float den_s123_rows(adm_den_s123_row_fn row_fn, const i4_adm_dwt_band_t *src, int scale, int w, int h,
                           int src_stride, double nvd, int display_height, int mode, double csf_scale,
                           double csf_diag_scale, double noise_weight)
{
    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left;
    const int bottom = h - top;
    const uint32_t shift_cub = (uint32_t)ceil(log2(right - left));
    const uint32_t shift_accum = (uint32_t)ceil(log2(bottom - top));
    const uint64_t add = (uint64_t)1 << (shift_accum - 1);
    uint64_t accum[3] = { 0, 0, 0 };
    for (int i = top; i < bottom; ++i) {
        uint64_t row_sum[3];
        row_fn(src, scale, i, left, right, src_stride, shift_cub, row_sum);
        for (int k = 0; k < 3; k++)
            accum[k] += (row_sum[k] + add) >> shift_accum;
    }
    AdmCsf csf[4];
    ref_csf_init(csf, nvd, display_height, mode, csf_scale, csf_diag_scale, noise_weight);
    return adm_csf_den_s123_finish(accum[0], accum[1], accum[2], scale, shift_accum, shift_cub, w, h, &csf[scale]);
}

#define ROW_WRAPPERS(isa) \
DWT2_ROW_WRAPPERS(isa) \
DECOUPLE_ROW_WRAPPERS(isa) \
static float adm_csf_den_scale_##isa(const adm_dwt_band_t *src, int w, int h, int src_stride, double nvd, \
                                     int display_height, int mode, double csf_scale, double csf_diag_scale, \
                                     double noise_weight) \
{ return den_scale_rows(adm_csf_den_scale_##isa##_row, src, w, h, src_stride, nvd, display_height, mode, \
                        csf_scale, csf_diag_scale, noise_weight); } \
static float adm_csf_den_s123_##isa(const i4_adm_dwt_band_t *src, int scale, int w, int h, int src_stride, \
                                    double nvd, int display_height, int mode, double csf_scale, \
                                    double csf_diag_scale, double noise_weight) \
{ return den_s123_rows(adm_csf_den_s123_##isa##_row, src, scale, w, h, src_stride, nvd, display_height, mode, \
                       csf_scale, csf_diag_scale, noise_weight); }

ROW_WRAPPERS(avx2)
#if HAVE_AVX512
ROW_WRAPPERS(avx512)
#endif
#elif ARCH_AARCH64
DWT2_ROW_WRAPPERS(neon)
DECOUPLE_ROW_WRAPPERS(neon)
#endif

static adm_dwt2_8_fn get_dwt2_8(unsigned cpu_flags, int w)
{
    (void) w;
    adm_dwt2_8_fn fn = adm_dwt2_8;
#if ARCH_X86
    if ((cpu_flags & VMAF_X86_CPU_FLAG_AVX2))
        fn = adm_dwt2_8_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512)
        fn = adm_dwt2_8_avx512;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = adm_dwt2_8_neon;
#endif
    return fn;
}

static adm_dwt2_16_fn get_dwt2_16(unsigned cpu_flags)
{
    adm_dwt2_16_fn fn = adm_dwt2_16;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = adm_dwt2_16_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512)
        fn = adm_dwt2_16_avx512;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = adm_dwt2_16_neon;
#else
    (void) cpu_flags;
#endif
    return fn;
}

static adm_decouple_fn get_decouple(unsigned cpu_flags)
{
    adm_decouple_fn fn = adm_decouple;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = adm_decouple_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512)
        fn = adm_decouple_avx512;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = adm_decouple_neon;
#else
    (void) cpu_flags;
#endif
    return fn;
}

static AdmState dispatch_state(unsigned cpu_flags, bool approx, int bpc)
{
    const unsigned run_flags = checkasm_get_cpu_flags();
    AdmState s = { 0 };
    s.adm_approx_cube = approx;
    s.buf.bpc = bpc;
    vmaf_set_cpu_flags_mask(cpu_flags);
    adm_init_dispatch(&s);
    vmaf_set_cpu_flags_mask(run_flags);
    return s;
}

static adm_decouple_fn get_decouple_s123(unsigned cpu_flags)
{
    adm_decouple_fn fn = adm_decouple_s123;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = adm_decouple_s123_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512)
        fn = adm_decouple_s123_avx512;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = adm_decouple_s123_neon;
#else
    (void) cpu_flags;
#endif
    return fn;
}

static adm_dwt2_s123_fn get_dwt2_s123_combined(unsigned cpu_flags)
{
    adm_dwt2_s123_fn fn = adm_dwt2_s123_combined;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = adm_dwt2_s123_combined_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512)
        fn = adm_dwt2_s123_combined_avx512;
#endif
#elif ARCH_AARCH64
    if (cpu_flags & VMAF_ARM_CPU_FLAG_NEON)
        fn = adm_dwt2_s123_combined_neon;
#else
    (void) cpu_flags;
#endif
    return fn;
}

static adm_csf_den_scale_fn get_csf_den_scale(unsigned cpu_flags)
{
#if ARCH_X86
    adm_csf_den_scale_fn fn = adm_csf_den_scale;
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = adm_csf_den_scale_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512)
        fn = adm_csf_den_scale_avx512;
#endif
    return fn;
#else
    (void) cpu_flags;
    return 0;
#endif
}

static adm_csf_den_s123_fn get_csf_den_s123(unsigned cpu_flags)
{
#if ARCH_X86
    adm_csf_den_s123_fn fn = adm_csf_den_s123;
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = adm_csf_den_s123_avx2;
#if HAVE_AVX512
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX512)
        fn = adm_csf_den_s123_avx512;
#endif
    return fn;
#else
    (void) cpu_flags;
    return 0;
#endif
}

static void fill_band(int16_t *band, int rows, int stride)
{
    if (!band) return;
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < stride; j++)
            band[i * stride + j] =
                (int16_t) ((checkasm_rand_uint32() % 16001) - 8000);
}

static void copy_band(int16_t *dst, const int16_t *src, int rows, int stride)
{
    if (!dst || !src) return;
    memcpy(dst, src, (size_t) rows * stride * sizeof(int16_t));
}

static void check2d_band(const int16_t *a, const int16_t *b, int cols,
                          int rows, int stride, const char *name)
{
    if (!a || !b) return;
    checkasm_check2d(int16_t, a, stride * sizeof(int16_t), b, stride * sizeof(int16_t), cols, rows, name);
}

static void fill_band_i32(int32_t *band, int rows, int stride)
{
    if (!band) return;
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < stride; j++)
            band[i * stride + j] =
                (int32_t) ((checkasm_rand_uint32() % 16001) - 8000);
}

static void check2d_band_i32(const int32_t *a, const int32_t *b, int cols,
                              int rows, int stride, const char *name)
{
    if (!a || !b) return;
    checkasm_check2d(int32_t, a, stride * sizeof(int32_t), b, stride * sizeof(int32_t), cols, rows, name);
}

static const struct { int w, h; } dwt2_sizes[] = {
    { 16, 16 },
    { 32, 24 },
    { 64, 48 },
    { 20, 18 },
};

#define DWT2_BASE_SIZES (sizeof(dwt2_sizes) / sizeof(*dwt2_sizes))
#define DWT2_SWEEP_FIRST_W 34
#define DWT2_SWEEP_LAST_W 262
#define DWT2_SWEEP_SIZES (DWT2_SWEEP_LAST_W - DWT2_SWEEP_FIRST_W + 1)

static void dwt2_size_at(size_t i, int *w, int *h)
{
    if (i < DWT2_BASE_SIZES) {
        *w = dwt2_sizes[i].w;
        *h = dwt2_sizes[i].h;
    } else if (i < DWT2_BASE_SIZES + DWT2_SWEEP_SIZES) {
        *w = DWT2_SWEEP_FIRST_W + (int) (i - DWT2_BASE_SIZES);
        *h = 10;
    } else {
        *w = 1920;
        *h = 16;
    }
}

static void dwt_test_region(int w_half, int h_half, int *r0, int *r1, int *c0, int *c1)
{
    *r0 = h_half / 4;
    *r1 = h_half - h_half / 5;
    *c0 = w_half / 5;
    *c1 = w_half - w_half / 4;
    if (*r1 <= *r0) { *r0 = 0; *r1 = h_half; }
    if (*c1 <= *c0) { *c0 = 0; *c1 = w_half; }
}

static void dwt_set_region(AdmBuffer *buf, int r0, int r1, int c0, int c1)
{
    buf->dwt_row0 = r0;
    buf->dwt_row1 = r1;
    buf->dwt_col0 = c0;
    buf->dwt_col1 = c1;
}

static void dwt_clear_region(AdmBuffer *buf)
{
    buf->dwt_row0 = buf->dwt_col0 = 0;
    buf->dwt_row1 = buf->dwt_col1 = INT_MAX;
}

static void poison_band(int16_t *band, int rows, int stride)
{
    if (band) memset(band, 0x5a, (size_t) rows * stride * sizeof(int16_t));
}

static void poison_band_i32(int32_t *band, int rows, int stride)
{
    if (band) memset(band, 0x5a, (size_t) rows * stride * sizeof(int32_t));
}

static void check_region(const int16_t *a, const int16_t *b, int stride, int r0, int r1, int c0, int c1,
                         const char *name)
{
    if (!a || !b) return;
    checkasm_check2d(int16_t, a + r0 * stride + c0, stride * sizeof(int16_t), b + r0 * stride + c0,
                     stride * sizeof(int16_t), c1 - c0, r1 - r0, name);
}

static void check_region_i32(const int32_t *a, const int32_t *b, int stride, int r0, int r1, int c0, int c1,
                             const char *name)
{
    if (!a || !b) return;
    checkasm_check2d(int32_t, a + r0 * stride + c0, stride * sizeof(int32_t), b + r0 * stride + c0,
                     stride * sizeof(int32_t), c1 - c0, r1 - r0, name);
}

static void check_ll(const adm_dwt_band_t *a, const adm_dwt_band_t *b, int cols, int rows, int stride)
{
    check2d_band_i32(a->band_a32, b->band_a32, cols, rows, stride, "band_a");
}

static void poison_ll(const adm_dwt_band_t *b, int rows, int stride)
{
    poison_band_i32(b->band_a32, rows, stride);
}

static void check_ll_region(const adm_dwt_band_t *a, const adm_dwt_band_t *b, int stride, int r0, int r1, int c0,
                            int c1)
{
    check_region_i32(a->band_a32, b->band_a32, stride, r0, r1, c0, c1, "roi band_a");
}

static void check_adm_dwt2(void)
{
    for (size_t i = 0; i < DWT2_BASE_SIZES + DWT2_SWEEP_SIZES + 1; i++) {
        int w, h;
        dwt2_size_at(i, &w, &h);
        const int w_half = (w + 1) / 2, h_half = (h + 1) / 2;

        AdmBuffer buf;
        if (adm_ref_buffer_alloc(&buf, w, h)) continue;
        dwt2_src_indices_filt(buf.ind_y, buf.ind_x, w, h);
        const int dst_stride = buf.stride;

        {
            checkasm_declare(void, const uint8_t *, const adm_dwt_band_t *,
                              AdmBuffer *, int, int, int, int);
            uint8_t *src = malloc((size_t) h * w);
            for (int i2 = 0; i2 < h * w; i2++)
                src[i2] = (uint8_t) checkasm_rand_uint32();

            if (checkasm_check_func(get_dwt2_8(checkasm_get_cpu_flags(), w),
                                     "adm_dwt2_8_%dx%d", w, h))
            {
                checkasm_call_ref(src, &buf.ref_dwt2, &buf, w, h, w,
                                   dst_stride);
                checkasm_call_new(src, &buf.dis_dwt2, &buf, w, h, w,
                                   dst_stride);

                check_ll(&buf.ref_dwt2, &buf.dis_dwt2, w_half, h_half, dst_stride);
                check2d_band(buf.ref_dwt2.band_h, buf.dis_dwt2.band_h,
                             w_half, h_half, dst_stride, "band_h");
                check2d_band(buf.ref_dwt2.band_v, buf.dis_dwt2.band_v,
                             w_half, h_half, dst_stride, "band_v");
                check2d_band(buf.ref_dwt2.band_d, buf.dis_dwt2.band_d,
                             w_half, h_half, dst_stride, "band_d");

                {
                    int r0, r1, c0, c1;
                    dwt_test_region(w_half, h_half, &r0, &r1, &c0, &c1);
                    poison_ll(&buf.dis_dwt2, h_half, dst_stride);
                    poison_band(buf.dis_dwt2.band_h, h_half, dst_stride);
                    poison_band(buf.dis_dwt2.band_v, h_half, dst_stride);
                    poison_band(buf.dis_dwt2.band_d, h_half, dst_stride);
                    dwt_set_region(&buf, r0, r1, c0, c1);
                    checkasm_call_new(src, &buf.dis_dwt2, &buf, w, h, w,
                                       dst_stride);
                    dwt_clear_region(&buf);
                    check_ll_region(&buf.ref_dwt2, &buf.dis_dwt2, dst_stride, r0, r1, c0, c1);
                    check_region(buf.ref_dwt2.band_h, buf.dis_dwt2.band_h, dst_stride, r0, r1, c0, c1, "roi band_h");
                    check_region(buf.ref_dwt2.band_v, buf.dis_dwt2.band_v, dst_stride, r0, r1, c0, c1, "roi band_v");
                    check_region(buf.ref_dwt2.band_d, buf.dis_dwt2.band_d, dst_stride, r0, r1, c0, c1, "roi band_d");
                }

                checkasm_bench_new(src, &buf.dis_dwt2, &buf, w, h, w,
                                    dst_stride);
            }
            free(src);
        }

        static const int dwt16_depths[] = { 10, 12, 16 };
        for (size_t idp = 0; idp < sizeof(dwt16_depths) / sizeof(*dwt16_depths); idp++) {
            const int depth = dwt16_depths[idp];
            buf.bpc = depth;
            checkasm_declare(void, const uint8_t *, const adm_dwt_band_t *,
                              AdmBuffer *, int, int, int, int);
            uint16_t *src = malloc((size_t) h * w * sizeof(uint16_t));
            for (int i2 = 0; i2 < h * w; i2++)
                src[i2] = (uint16_t) checkasm_rand_uint32() & ((1u << depth) - 1);

            char dwt16_name[64];
            if (depth == 10)
                snprintf(dwt16_name, sizeof(dwt16_name), "adm_dwt2_16_%dx%d", w, h);
            else
                snprintf(dwt16_name, sizeof(dwt16_name), "adm_dwt2_16_%dx%d_b%d", w, h, depth);
            if (checkasm_check_func(get_dwt2_16(checkasm_get_cpu_flags()), "%s", dwt16_name))
            {
                checkasm_call_ref((const uint8_t *) src, &buf.ref_dwt2, &buf,
                                   w, h, w,
                                   dst_stride);
                checkasm_call_new((const uint8_t *) src, &buf.dis_dwt2, &buf,
                                   w, h, w,
                                   dst_stride);

                check_ll(&buf.ref_dwt2, &buf.dis_dwt2, w_half, h_half, dst_stride);
                check2d_band(buf.ref_dwt2.band_h, buf.dis_dwt2.band_h,
                             w_half, h_half, dst_stride, "band_h");
                check2d_band(buf.ref_dwt2.band_v, buf.dis_dwt2.band_v,
                             w_half, h_half, dst_stride, "band_v");
                check2d_band(buf.ref_dwt2.band_d, buf.dis_dwt2.band_d,
                             w_half, h_half, dst_stride, "band_d");

                {
                    int r0, r1, c0, c1;
                    dwt_test_region(w_half, h_half, &r0, &r1, &c0, &c1);
                    poison_ll(&buf.dis_dwt2, h_half, dst_stride);
                    poison_band(buf.dis_dwt2.band_h, h_half, dst_stride);
                    poison_band(buf.dis_dwt2.band_v, h_half, dst_stride);
                    poison_band(buf.dis_dwt2.band_d, h_half, dst_stride);
                    dwt_set_region(&buf, r0, r1, c0, c1);
                    checkasm_call_new((const uint8_t *) src, &buf.dis_dwt2, &buf,
                                       w, h, w,
                                       dst_stride);
                    dwt_clear_region(&buf);
                    check_ll_region(&buf.ref_dwt2, &buf.dis_dwt2, dst_stride, r0, r1, c0, c1);
                    check_region(buf.ref_dwt2.band_h, buf.dis_dwt2.band_h, dst_stride, r0, r1, c0, c1, "roi band_h");
                    check_region(buf.ref_dwt2.band_v, buf.dis_dwt2.band_v, dst_stride, r0, r1, c0, c1, "roi band_v");
                    check_region(buf.ref_dwt2.band_d, buf.dis_dwt2.band_d, dst_stride, r0, r1, c0, c1, "roi band_d");
                }

                checkasm_bench_new((const uint8_t *) src, &buf.dis_dwt2, &buf,
                                    w, h, w,
                                    dst_stride);
            }
            free(src);
        }

        adm_ref_buffer_free(&buf);
    }
}

static void dwt2_lo_via_rows(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h, int src_stride,
                             int dst_stride)
{
    if (buf->bpc == 8)
        adm_dwt2_8(src, dst, buf, w, h, src_stride, dst_stride);
    else
        adm_dwt2_16(src, dst, buf, w, h, src_stride, dst_stride);
}

static adm_dwt2_lo_fn get_dwt2_lo(unsigned cpu_flags, int bpc)
{
    adm_dwt2_lo_fn fn = dwt2_lo_via_rows;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = dispatch_state(0, false, bpc).dwt2_lo;
#endif
    return fn;
}

static void check_adm_dwt2_lo(void)
{
    static const int depths[] = { 8, 10, 12, 16 };
    for (size_t i = 0; i < DWT2_BASE_SIZES + DWT2_SWEEP_SIZES + 1; i++) {
        int w, h;
        dwt2_size_at(i, &w, &h);
        const int w_half = (w + 1) / 2, h_half = (h + 1) / 2;

        AdmBuffer buf;
        if (adm_ref_buffer_alloc(&buf, w, h)) continue;
        dwt2_src_indices_filt(buf.ind_y, buf.ind_x, w, h);
        const int dst_stride = buf.stride;

        for (size_t idp = 0; idp < sizeof(depths) / sizeof(*depths); idp++) {
            const int depth = depths[idp];
            buf.bpc = depth;
            checkasm_declare(void, const void *, const adm_dwt_band_t *, AdmBuffer *, int, int, int, int);

            const size_t sample_size = depth == 8 ? 1 : 2;
            uint8_t *src = malloc((size_t) h * w * sample_size);
            for (int k = 0; k < h * w; k++) {
                const uint32_t v = checkasm_rand_uint32() & ((1u << depth) - 1);
                if (depth == 8) src[k] = (uint8_t) v;
                else ((uint16_t *) src)[k] = (uint16_t) v;
            }

            if (checkasm_check_func(get_dwt2_lo(checkasm_get_cpu_flags(), depth), "adm_dwt2_lo_%dx%d_b%d", w, h, depth)) {
                poison_ll(&buf.dis_dwt2, h_half, dst_stride);
                checkasm_call_ref(src, &buf.ref_dwt2, &buf, w, h, w, dst_stride);
                checkasm_call_new(src, &buf.dis_dwt2, &buf, w, h, w, dst_stride);
                check_ll(&buf.ref_dwt2, &buf.dis_dwt2, w_half, h_half, dst_stride);
                checkasm_bench_new(src, &buf.dis_dwt2, &buf, w, h, w, dst_stride);
            }
            free(src);
        }

        adm_ref_buffer_free(&buf);
    }
}

static const struct adm_test_size { int w, h; } post_dwt_sizes[] = {
    { 16, 16 },
    { 33, 21 },
    { 65, 49 },
    { 32, 20 },
    { 64, 48 },
};

static void check_adm_decouple(void)
{
    static const struct { int w, h; } sizes[] = {
        { 10, 10 }, { 14, 14 },
        { 16, 16 },
        { 33, 21 }, { 65, 49 }, { 32, 20 }, { 64, 48 },
    };
#if ARCH_AARCH64
    const int patterns = 8;
#else
    const int patterns = 7;
#endif
    static const double gains[] = {
        1.0, 1.1, 1.5, 2.0, 3.0, DEFAULT_ADM_ENHN_GAIN_LIMIT,
    };
    for (int pattern = 0; pattern < patterns; pattern++)
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes);
         i++)
    {
        const int w = sizes[i].w, h = sizes[i].h;

        AdmBuffer buf_c, buf_a;
        if (adm_ref_buffer_alloc(&buf_c, w, h)) continue;
        if (adm_ref_buffer_alloc(&buf_a, w, h)) {
            adm_ref_buffer_free(&buf_c);
            continue;
        }
        const int stride = buf_c.stride;
        const int w_half = (w + 1) / 2, h_half = (h + 1) / 2;
        const int columns = w_half;

        fill_band(buf_c.ref_dwt2.band_h, h_half, stride);
        fill_band(buf_c.ref_dwt2.band_v, h_half, stride);
        fill_band(buf_c.ref_dwt2.band_d, h_half, stride);
        fill_band(buf_c.dis_dwt2.band_h, h_half, stride);
        fill_band(buf_c.dis_dwt2.band_v, h_half, stride);
        fill_band(buf_c.dis_dwt2.band_d, h_half, stride);

        if (pattern) {
            static const int16_t values[] = {
                0, 1, -1, 2, -2, 32767, -32768, 16384, -16384, 4095, -4095
            };
            int16_t *ref[] = { buf_c.ref_dwt2.band_h, buf_c.ref_dwt2.band_v,
                               buf_c.ref_dwt2.band_d };
            int16_t *dis[] = { buf_c.dis_dwt2.band_h, buf_c.dis_dwt2.band_v,
                               buf_c.dis_dwt2.band_d };
            for (int row = 0; row < h_half; row++)
                for (int col = 0; col < stride; col++)
                    for (int band = 0; band < 3; band++) {
                        const int off = row * stride + col;
                        if (pattern == 1) {
                            ref[band][off] = (int16_t) checkasm_rand_uint32();
                            dis[band][off] = ref[band][off] / 2;
                        } else if (pattern == 4) {
                            ref[band][off] = band == 0 ? 8192 : band == 1 ? 0 : 7;
                            dis[band][off] = band == 0 ? 8192 :
                                            band == 1 ? 142 + col % 3 : 21;
                        } else if (pattern == 3) {
                            const int value = (checkasm_rand_uint32() % 32001) - 16000;
                            ref[band][off] = value;
                            dis[band][off] = value * 3 / 2;
                        } else if (pattern == 6) {
                            const int sign = (checkasm_rand_uint32() & 1) ? 1 : -1;
                            const int value = 16384 + (int)(checkasm_rand_uint32() % 16384);
                            ref[band][off] = (int16_t)(sign * value);
                            dis[band][off] = (int16_t)(((checkasm_rand_uint32() & 1) ? 1 : -1) *
                                                       (16384 >> (checkasm_rand_uint32() % 3)));
                            if (col & 1) {
                                const uint32_t low = (uint32_t)(1073741824 / value) & 0xFFFF;
                                if (low & 1) {
                                    uint32_t inv = low;
                                    for (int it = 0; it < 4; it++) inv *= 2 - low * inv;
                                    const int th = (int)((16383u * inv) & 0x7FFF);
                                    dis[band][off] = (int16_t)(sign * th);
                                }
                            }
                        } else if (pattern == 7) {
                            /* the squared magnitude of the reference is 2^31 */
                            ref[band][off] = band < 2 ? INT16_MIN : 100;
                            dis[band][off] = band == 0 ? INT16_MIN : band == 1 ? 0 : 300;
                        } else if (pattern == 5) {
                            const int value = (checkasm_rand_uint32() % 1601) - 800;
                            const int mult = 2 + (int)(checkasm_rand_uint32() % 39);
                            ref[band][off] = value;
                            dis[band][off] = value * mult;
                        } else {
                            ref[band][off] = values[(col + band) % 11];
                            dis[band][off] = values[(row + col + band) % 11];
                        }
                    }
        }

        copy_band(buf_a.ref_dwt2.band_h, buf_c.ref_dwt2.band_h, h_half, stride);
        copy_band(buf_a.ref_dwt2.band_v, buf_c.ref_dwt2.band_v, h_half, stride);
        copy_band(buf_a.ref_dwt2.band_d, buf_c.ref_dwt2.band_d, h_half, stride);
        copy_band(buf_a.dis_dwt2.band_h, buf_c.dis_dwt2.band_h, h_half, stride);
        copy_band(buf_a.dis_dwt2.band_v, buf_c.dis_dwt2.band_v, h_half, stride);
        copy_band(buf_a.dis_dwt2.band_d, buf_c.dis_dwt2.band_d, h_half, stride);

        checkasm_declare(void, AdmBuffer *, int, int, int, double, int32_t *);

        for (size_t g = 0; g < sizeof(gains) / sizeof(*gains); g++)
        if (checkasm_check_func(get_decouple(checkasm_get_cpu_flags()),
                                 "adm_decouple_%dx%d_pattern%d_gain%g",
                                 w, h, pattern, gains[g]))
        {
            const size_t bytes = (size_t) h_half * stride * sizeof(int16_t);
            memset(buf_c.decouple_r.band_h, 0xa5, bytes);
            memset(buf_c.decouple_r.band_v, 0xa5, bytes);
            memset(buf_c.decouple_r.band_d, 0xa5, bytes);
            memset(buf_c.decouple_a.band_h, 0xa5, bytes);
            memset(buf_c.decouple_a.band_v, 0xa5, bytes);
            memset(buf_c.decouple_a.band_d, 0xa5, bytes);
            memset(buf_a.decouple_r.band_h, 0xa5, bytes);
            memset(buf_a.decouple_r.band_v, 0xa5, bytes);
            memset(buf_a.decouple_r.band_d, 0xa5, bytes);
            memset(buf_a.decouple_a.band_h, 0xa5, bytes);
            memset(buf_a.decouple_a.band_v, 0xa5, bytes);
            memset(buf_a.decouple_a.band_d, 0xa5, bytes);
            checkasm_call_ref(&buf_c, w_half, h_half, stride,
                               gains[g], div_lookup);
            checkasm_call_new(&buf_a, w_half, h_half, stride,
                               gains[g], div_lookup);

            check2d_band(buf_c.decouple_r.band_h, buf_a.decouple_r.band_h,
                         columns, h_half, stride, "decouple_r.band_h");
            check2d_band(buf_c.decouple_r.band_v, buf_a.decouple_r.band_v,
                         columns, h_half, stride, "decouple_r.band_v");
            check2d_band(buf_c.decouple_r.band_d, buf_a.decouple_r.band_d,
                         columns, h_half, stride, "decouple_r.band_d");
            check2d_band(buf_c.decouple_a.band_h, buf_a.decouple_a.band_h,
                         columns, h_half, stride, "decouple_a.band_h");
            check2d_band(buf_c.decouple_a.band_v, buf_a.decouple_a.band_v,
                         columns, h_half, stride, "decouple_a.band_v");
            check2d_band(buf_c.decouple_a.band_d, buf_a.decouple_a.band_d,
                         columns, h_half, stride, "decouple_a.band_d");

            checkasm_bench_new(&buf_a, w_half, h_half, stride,
                                gains[g], div_lookup);
        }

        adm_ref_buffer_free(&buf_c);
        adm_ref_buffer_free(&buf_a);
    }
}



static void check_adm_dwt2_s123(void)
{
    struct adm_test_size sizes[sizeof(post_dwt_sizes) / sizeof(*post_dwt_sizes) + 13];
    size_t nb_sizes = 0;
    for (size_t k = 0; k < sizeof(post_dwt_sizes) / sizeof(*post_dwt_sizes); k++)
        sizes[nb_sizes++] = post_dwt_sizes[k];
    sizes[nb_sizes++] = (struct adm_test_size) { 1920, 16 };
#if ARCH_AARCH64
    for (int w = 1; w <= 12; w++)
        sizes[nb_sizes++] = (struct adm_test_size) { w, 9 };
#endif
    for (size_t i = 0; i < nb_sizes; i++) {
        const int w = sizes[i].w, h = sizes[i].h;

        AdmBuffer buf_c, buf_a;
        if (adm_ref_buffer_alloc(&buf_c, 2 * w, 2 * h)) continue;
        if (adm_ref_buffer_alloc(&buf_a, 2 * w, 2 * h)) {
            adm_ref_buffer_free(&buf_c);
            continue;
        }
        dwt2_src_indices_filt(buf_c.ind_y, buf_c.ind_x, w, h);
        dwt2_src_indices_filt(buf_a.ind_y, buf_a.ind_x, w, h);
        const int stride = buf_c.stride;
        const int h_half = (h + 1) / 2;

        const int input_stride = stride;
        int32_t *i4_ref = malloc((size_t) h * input_stride * sizeof(int32_t));
        int32_t *i4_dis = malloc((size_t) h * input_stride * sizeof(int32_t));
        for (int r = 0; r < h; r++) {
            for (int c = 0; c < input_stride; c++) {
                i4_ref[r * input_stride + c] =
                    (int32_t) ((checkasm_rand_uint32() % 16001) - 8000);
                i4_dis[r * input_stride + c] =
                    (int32_t) ((checkasm_rand_uint32() % 16001) - 8000);
            }
        }

        const int check_cols = (w + 1) / 2;

        checkasm_declare(void, const int32_t *, const int32_t *, AdmBuffer *,
                          int, int, int, int, int, int);

        const int nb_data_patterns = 3;
        for (int data_pattern = 0; data_pattern < nb_data_patterns; data_pattern++)
        for (int scale = 1; scale <= 3; scale++) {
            const int ref_stride = stride, dis_stride = stride;
            if (data_pattern) {
                static const int32_t special[] = {
                    0, 1, -1, 32767, 32768, -32768, -32769, 65535, 65536, -65535, -65536, 65537,
                    (1 << 30), -(1 << 30), (1 << 30) - 1, INT32_MAX, INT32_MIN, INT32_MIN + 1, 0x7fff8000, -0x7fff8000
                };
                for (int k = 0; k < h * input_stride; k++) {
                    i4_ref[k] = data_pattern == 1 ? (int32_t) checkasm_rand_uint32() :
                                special[checkasm_rand_uint32() % (sizeof(special) / sizeof(*special))];
                    i4_dis[k] = data_pattern == 1 ? (int32_t) checkasm_rand_uint32() :
                                special[checkasm_rand_uint32() % (sizeof(special) / sizeof(*special))];
                }
            } else {
                for (int k = 0; k < h * input_stride; k++) {
                    i4_ref[k] = (int32_t) ((checkasm_rand_uint32() % 16001) - 8000);
                    i4_dis[k] = (int32_t) ((checkasm_rand_uint32() % 16001) - 8000);
                }
            }
            if (checkasm_check_func(
                    get_dwt2_s123_combined(checkasm_get_cpu_flags()),
                    data_pattern ? "adm_dwt2_s123_%dx%d_scale%d_p%d" : "adm_dwt2_s123_%dx%d_scale%d", w, h, scale, data_pattern))
            {
                checkasm_call_ref(i4_ref, i4_dis, &buf_c, w, h, ref_stride,
                                   dis_stride, stride, scale);
                checkasm_call_new(i4_ref, i4_dis, &buf_a, w, h, ref_stride,
                                   dis_stride, stride, scale);

                check2d_band_i32(buf_c.i4_ref_dwt2.band_a,
                                 buf_a.i4_ref_dwt2.band_a, check_cols, h_half,
                                 stride, "i4_ref_dwt2.band_a");
                check2d_band_i32(buf_c.i4_ref_dwt2.band_h,
                                 buf_a.i4_ref_dwt2.band_h, check_cols, h_half,
                                 stride, "i4_ref_dwt2.band_h");
                check2d_band_i32(buf_c.i4_ref_dwt2.band_v,
                                 buf_a.i4_ref_dwt2.band_v, check_cols, h_half,
                                 stride, "i4_ref_dwt2.band_v");
                check2d_band_i32(buf_c.i4_ref_dwt2.band_d,
                                 buf_a.i4_ref_dwt2.band_d, check_cols, h_half,
                                 stride, "i4_ref_dwt2.band_d");
                check2d_band_i32(buf_c.i4_dis_dwt2.band_a,
                                 buf_a.i4_dis_dwt2.band_a, check_cols, h_half,
                                 stride, "i4_dis_dwt2.band_a");
                check2d_band_i32(buf_c.i4_dis_dwt2.band_h,
                                 buf_a.i4_dis_dwt2.band_h, check_cols, h_half,
                                 stride, "i4_dis_dwt2.band_h");
                check2d_band_i32(buf_c.i4_dis_dwt2.band_v,
                                 buf_a.i4_dis_dwt2.band_v, check_cols, h_half,
                                 stride, "i4_dis_dwt2.band_v");
                check2d_band_i32(buf_c.i4_dis_dwt2.band_d,
                                 buf_a.i4_dis_dwt2.band_d, check_cols, h_half,
                                 stride, "i4_dis_dwt2.band_d");

                {
                    const int w_half = (w + 1) / 2;
                    int r0, r1, c0, c1;
                    dwt_test_region(w_half, h_half, &r0, &r1, &c0, &c1);
                    i4_adm_dwt_band_t *rb[2] = { &buf_a.i4_ref_dwt2, &buf_a.i4_dis_dwt2 };
                    i4_adm_dwt_band_t *cb[2] = { &buf_c.i4_ref_dwt2, &buf_c.i4_dis_dwt2 };
                    for (int q = 0; q < 2; q++) {
                        poison_band_i32(rb[q]->band_a, h_half, stride);
                        poison_band_i32(rb[q]->band_h, h_half, stride);
                        poison_band_i32(rb[q]->band_v, h_half, stride);
                        poison_band_i32(rb[q]->band_d, h_half, stride);
                    }
                    dwt_set_region(&buf_a, r0, r1, c0, c1);
                    checkasm_call_new(i4_ref, i4_dis, &buf_a, w, h, ref_stride,
                                       dis_stride, stride, scale);
                    dwt_clear_region(&buf_a);
                    for (int q = 0; q < 2; q++) {
                        check_region_i32(cb[q]->band_a, rb[q]->band_a, stride, r0, r1, c0, c1, "roi band_a");
                        check_region_i32(cb[q]->band_h, rb[q]->band_h, stride, r0, r1, c0, c1, "roi band_h");
                        check_region_i32(cb[q]->band_v, rb[q]->band_v, stride, r0, r1, c0, c1, "roi band_v");
                        check_region_i32(cb[q]->band_d, rb[q]->band_d, stride, r0, r1, c0, c1, "roi band_d");
                    }
                }

                checkasm_bench_new(i4_ref, i4_dis, &buf_a, w, h, ref_stride,
                                    dis_stride, stride, scale);
            }
        }

        free(i4_ref);
        free(i4_dis);
        adm_ref_buffer_free(&buf_c);
        adm_ref_buffer_free(&buf_a);
    }
}




static void check_adm_decouple_s123(void)
{
    div_lookup_generator();
    static const struct adm_test_size x86_sizes[] = {
        { 6, 6 }, { 7, 9 }, { 16, 16 }, { 33, 21 }, { 65, 49 }, { 32, 20 }, { 64, 48 },
    };
    const struct adm_test_size *sizes = x86_sizes;
    const size_t nb_sizes = sizeof(x86_sizes) / sizeof(*x86_sizes);
    for (size_t i = 0; i < nb_sizes; i++) {
        const int w = sizes[i].w, h = sizes[i].h;

        AdmBuffer buf_c, buf_a;
        if (adm_ref_buffer_alloc(&buf_c, 2 * w, 2 * h)) continue;
        if (adm_ref_buffer_alloc(&buf_a, 2 * w, 2 * h)) {
            adm_ref_buffer_free(&buf_c);
            continue;
        }
        const int stride = buf_c.stride;
        const int w_half = (w + 1) / 2, h_half = (h + 1) / 2;

        const int check_cols = w_half;

        checkasm_declare(void, AdmBuffer *, int, int, int, double, int32_t *);

        const double gains[] = { 1.0, 1.1, DEFAULT_ADM_ENHN_GAIN_LIMIT };
#if ARCH_AARCH64
        const int patterns = 13;
#else
        const int patterns = 12;
#endif
        for (int pattern = 0; pattern < patterns; pattern++) {
            int32_t *refs[] = { buf_c.i4_ref_dwt2.band_h,
                buf_c.i4_ref_dwt2.band_v, buf_c.i4_ref_dwt2.band_d };
            int32_t *dist[] = { buf_c.i4_dis_dwt2.band_h,
                buf_c.i4_dis_dwt2.band_v, buf_c.i4_dis_dwt2.band_d };
            int32_t *refs_a[] = { buf_a.i4_ref_dwt2.band_h,
                buf_a.i4_ref_dwt2.band_v, buf_a.i4_ref_dwt2.band_d };
            int32_t *dist_a[] = { buf_a.i4_dis_dwt2.band_h,
                buf_a.i4_dis_dwt2.band_v, buf_a.i4_dis_dwt2.band_d };
            for (int k = 0; k < h_half * stride; k++) {
                for (int band = 0; band < 3; band++) {
                    int32_t o = (int32_t)(checkasm_rand_uint32() % 16001) - 8000;
                    int32_t d = (int32_t)(checkasm_rand_uint32() % 16001) - 8000;
                    if (pattern == 1) {
                        o = (int32_t)(checkasm_rand_uint32() & 0x1ffffff) - 0x1000000;
                        d = o / 3;
                    } else if (pattern == 2) {
                        o = (int32_t)checkasm_rand_uint32();
                        if (o == INT32_MIN) o++;
                        d = o / 4 * 3;
                    } else if (pattern == 3) {
                        static const int32_t values[] = { 0, 1, -1, 32767, 32768, 32769,
                            -32768, -32769, (1 << 26) - 1, 1 << 26, (1 << 26) + 1,
                            (1 << 30) - 1, -(1 << 30) + 1, INT32_MAX, -INT32_MAX };
                        o = values[(k + band) % (sizeof(values) / sizeof(*values))];
                        d = o / 3;
                    }
                    if (pattern == 5) {
                        d = o * 3;
                    }
                    if (pattern == 6) {
                        if (band == 0) {
                            o = 20000 + (k % 7);
                            d = o * 3;
                        } else if (band == 1) {
                            o = 0;
                            d = (int32_t)(3 * (20000 + (k % 7)) * tan(M_PI / 180.0)) + (k % 5) - 2;
                        } else {
                            d = o * 3;
                        }
                    }
                    if (pattern == 7) {
                        d = band == 2 ? o * 3 : -o * 3;
                    }
                    if (pattern == 8) {
                        if (band != 2) o = 0;
                        else d = o * 3;
                    }
                    if (pattern == 10) {
                        if (band == 0) { o /= 64; d = -o * 3; }
                        else d = o * 3;
                    }
                    if (pattern == 11) {
                        if (band == 1) { o /= 64; d = -o * 3; }
                        else d = o * 3;
                    }
                    if (pattern == 9) {
                        d = band == 2 ? -o * 3 : o * 3;
                    }
                    if (pattern == 4) {
                        const int32_t base = (1 << (25 + (k % 5))) + 1;
                        o = band == 1 ? 0 : base;
                        d = band == 1 ? (int32_t)((base / 3) * tan(M_PI / 180.0)) +
                            (k % 5) - 2 : base / 3;
                    }
                    if (pattern == 12) {
                        /* sums that must not be rounded to double before float, and a ratio that overflows 32 bits */
                        static const int32_t edge[3][3][2] = {
                            { { 665414848, 656211878 }, { 849119775, 868167858 }, { 1000, 3000 } },
                            { { 1564802414, 807306392 }, { 1220981724, 652907915 }, { 1, 1 << 17 } },
                            { { 33554431, 13677785 }, { 88842240, 38219842 }, { 1000, 3000 } },
                        };
                        o = edge[k % 3][band][0];
                        d = edge[k % 3][band][1];
                    }
                    refs_a[band][k] = refs[band][k] = o;
                    dist_a[band][k] = dist[band][k] = d;
                }
            }
            for (size_t g = 0; g < sizeof(gains) / sizeof(*gains); g++) {
                if (pattern >= 2 && pattern <= 4 && g) continue;
                const double gain = gains[g];
                if (checkasm_check_func(get_decouple_s123(checkasm_get_cpu_flags()),
                                         "adm_decouple_s123_%dx%d_gain%g_pattern%d", w, h, gain, pattern))
                {
                    checkasm_call_ref(&buf_c, w_half, h_half, stride,
                                       gain, div_lookup);
                    checkasm_call_new(&buf_a, w_half, h_half, stride,
                                       gain, div_lookup);

                    check2d_band_i32(buf_c.i4_decouple_r.band_h,
                                     buf_a.i4_decouple_r.band_h, check_cols, h_half,
                                     stride, "i4_decouple_r.band_h");
                    check2d_band_i32(buf_c.i4_decouple_r.band_v,
                                     buf_a.i4_decouple_r.band_v, check_cols, h_half,
                                     stride, "i4_decouple_r.band_v");
                    check2d_band_i32(buf_c.i4_decouple_r.band_d,
                                     buf_a.i4_decouple_r.band_d, check_cols, h_half,
                                     stride, "i4_decouple_r.band_d");
                    check2d_band_i32(buf_c.i4_decouple_a.band_h,
                                     buf_a.i4_decouple_a.band_h, check_cols, h_half,
                                     stride, "i4_decouple_a.band_h");
                    check2d_band_i32(buf_c.i4_decouple_a.band_v,
                                     buf_a.i4_decouple_a.band_v, check_cols, h_half,
                                     stride, "i4_decouple_a.band_v");
                    check2d_band_i32(buf_c.i4_decouple_a.band_d,
                                     buf_a.i4_decouple_a.band_d, check_cols, h_half,
                                     stride, "i4_decouple_a.band_d");

                    checkasm_bench_new(&buf_a, w_half, h_half, stride,
                                        gain, div_lookup);
                }

            }
        }
        adm_ref_buffer_free(&buf_c);
        adm_ref_buffer_free(&buf_a);
    }
}

static void check_adm_csf_den(void)
{
    for (size_t i = 0; i < sizeof(post_dwt_sizes) / sizeof(*post_dwt_sizes);
         i++)
    {
        const int w = post_dwt_sizes[i].w, h = post_dwt_sizes[i].h;

        AdmBuffer buf;
        if (adm_ref_buffer_alloc(&buf, 2 * w, 2 * h)) continue;
        const int stride = buf.stride;
        const int h_half = (h + 1) / 2;

        fill_band(buf.ref_dwt2.band_h, h_half, stride);
        fill_band(buf.ref_dwt2.band_v, h_half, stride);
        fill_band(buf.ref_dwt2.band_d, h_half, stride);
        fill_band_i32(buf.i4_ref_dwt2.band_h, h_half, stride);
        fill_band_i32(buf.i4_ref_dwt2.band_v, h_half, stride);
        fill_band_i32(buf.i4_ref_dwt2.band_d, h_half, stride);

        {
            checkasm_declare(float, const adm_dwt_band_t *, int, int, int,
                              double, int, int, double, double, double);

            if (checkasm_check_func(
                    get_csf_den_scale(checkasm_get_cpu_flags()),
                    "adm_csf_den_scale_%dx%d", w, h))
            {
                const float ref = checkasm_call_ref(
                    &buf.ref_dwt2, w, h, stride, DEFAULT_ADM_NORM_VIEW_DIST,
                    DEFAULT_ADM_REF_DISPLAY_HEIGHT, DEFAULT_ADM_CSF_MODE,
                    DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE,
                    DEFAULT_ADM_NOISE_WEIGHT);
                const float new = checkasm_call_new(
                    &buf.ref_dwt2, w, h, stride, DEFAULT_ADM_NORM_VIEW_DIST,
                    DEFAULT_ADM_REF_DISPLAY_HEIGHT, DEFAULT_ADM_CSF_MODE,
                    DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE,
                    DEFAULT_ADM_NOISE_WEIGHT);

                const float tol = 1e-4f * (fabsf(ref) + 1.0f);
                if (fabsf(ref - new) > tol) {
                    if (checkasm_fail())
                        fprintf(stderr, "expected %f, got %f\n", ref, new);
                }

                checkasm_bench_new(&buf.ref_dwt2, w, h, stride,
                                    DEFAULT_ADM_NORM_VIEW_DIST,
                                    DEFAULT_ADM_REF_DISPLAY_HEIGHT,
                                    DEFAULT_ADM_CSF_MODE,
                                    DEFAULT_ADM_CSF_SCALE,
                                    DEFAULT_ADM_CSF_DIAG_SCALE,
                                    DEFAULT_ADM_NOISE_WEIGHT);
            }
        }

        checkasm_declare(float, const i4_adm_dwt_band_t *, int, int, int,
                          int, double, int, int, double, double, double);

        for (int scale = 1; scale <= 3; scale++) {
            if (checkasm_check_func(
                    get_csf_den_s123(checkasm_get_cpu_flags()),
                    "adm_csf_den_s123_%dx%d_scale%d", w, h, scale))
            {
                const float ref = checkasm_call_ref(
                    &buf.i4_ref_dwt2, scale, w, h, stride,
                    DEFAULT_ADM_NORM_VIEW_DIST,
                    DEFAULT_ADM_REF_DISPLAY_HEIGHT, DEFAULT_ADM_CSF_MODE,
                    DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE,
                    DEFAULT_ADM_NOISE_WEIGHT);
                const float new = checkasm_call_new(
                    &buf.i4_ref_dwt2, scale, w, h, stride,
                    DEFAULT_ADM_NORM_VIEW_DIST,
                    DEFAULT_ADM_REF_DISPLAY_HEIGHT, DEFAULT_ADM_CSF_MODE,
                    DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE,
                    DEFAULT_ADM_NOISE_WEIGHT);

                const float tol = 1e-4f * (fabsf(ref) + 1.0f);
                if (fabsf(ref - new) > tol) {
                    if (checkasm_fail())
                        fprintf(stderr, "expected %f, got %f\n", ref, new);
                }

                checkasm_bench_new(&buf.i4_ref_dwt2, scale, w, h, stride,
                                    DEFAULT_ADM_NORM_VIEW_DIST,
                                    DEFAULT_ADM_REF_DISPLAY_HEIGHT,
                                    DEFAULT_ADM_CSF_MODE,
                                    DEFAULT_ADM_CSF_SCALE,
                                    DEFAULT_ADM_CSF_DIAG_SCALE,
                                    DEFAULT_ADM_NOISE_WEIGHT);
            }
        }

        adm_ref_buffer_free(&buf);
    }
}

static void poison_i16_bands(AdmBuffer *b, int rows, int stride)
{
    adm_dwt_band_t *poison[4] = { &b->ref_dwt2, &b->dis_dwt2, &b->decouple_r, &b->decouple_a };
    for (int pb = 0; pb < 4; pb++) {
        poison_band(poison[pb]->band_h, rows, stride);
        poison_band(poison[pb]->band_v, rows, stride);
        poison_band(poison[pb]->band_d, rows, stride);
    }
}

static void poison_i32_bands(AdmBuffer *b, int rows, int stride)
{
    i4_adm_dwt_band_t *poison[4] = { &b->i4_ref_dwt2, &b->i4_dis_dwt2, &b->i4_decouple_r, &b->i4_decouple_a };
    for (int pb = 0; pb < 4; pb++) {
        poison_band_i32(poison[pb]->band_h, rows, stride);
        poison_band_i32(poison[pb]->band_v, rows, stride);
        poison_band_i32(poison[pb]->band_d, rows, stride);
    }
}

static bool close_enough(float a, float b, float tol)
{
    return fabsf(a - b) <= tol * (fabsf(a) + 1.0f);
}

static bool ll_band_equal(const int32_t *a, const int32_t *b, int stride, int r0, int r1, int c0, int c1)
{
    for (int r = r0; r < r1; r++)
        for (int c = c0; c < c1; c++)
            if (a[r * stride + c] != b[r * stride + c])
                return false;
    return true;
}

static void test_csf(AdmCsf csf[2][4])
{
    ref_csf_init(csf[0], DEFAULT_ADM_NORM_VIEW_DIST, DEFAULT_ADM_REF_DISPLAY_HEIGHT, DEFAULT_ADM_CSF_MODE,
                 DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE, DEFAULT_ADM_NOISE_WEIGHT);
    ref_csf_init(csf[1], 4.5, DEFAULT_ADM_REF_DISPLAY_HEIGHT, DEFAULT_ADM_CSF_MODE,
                 DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE, DEFAULT_ADM_NOISE_WEIGHT);
}

static void run_pipe0_vd(const AdmState *d, AdmBuffer *b, const void *ref, const void *dis, int src_stride, int w,
                         int h, int bpc, int stride, const AdmCsf *const csf[2], int n_vd, float num[2],
                         float aim[2], float den[2])
{
    const int w_half = (w + 1) / 2, h_half = (h + 1) / 2;
    poison_i16_bands(b, h_half, stride);
    b->enhn_gain_limit = DEFAULT_ADM_ENHN_GAIN_LIMIT;
    b->div_lookup = div_lookup;
    b->pipe_ref_src = ref;
    b->pipe_dis_src = dis;
    b->pipe_ref_stride = b->pipe_dis_stride = src_stride;
    b->pipe_w = w;
    b->pipe_h = h;
    b->bpc = bpc;
    b->dwt2_row = d->buf.dwt2_row;
    b->den_accum[0] = b->den_accum[1] = b->den_accum[2] = 0;
    b->den_shift_accum = adm_den_shift_accum_scale0(w_half, h_half);
    d->adm_dwt_decouple_cm(b, w_half, h_half, stride, csf, n_vd, num, aim);
    for (int v = 0; v < n_vd; v++)
        den[v] = adm_csf_den_scale_finish(b->den_accum[0], b->den_accum[1], b->den_accum[2],
                                          (int32_t)b->den_shift_accum, w_half, h_half, csf[v]);
}

static float run_pipe0(const AdmState *d, AdmBuffer *b, const void *ref, const void *dis,
                       int src_stride, int w, int h, int bpc, int stride, float *aim, float *den)
{
    AdmCsf csf[2][4];
    test_csf(csf);
    const AdmCsf *const one[2] = { &csf[0][0], &csf[0][0] };
    float num_v[2], aim_v[2], den_v[2];
    run_pipe0_vd(d, b, ref, dis, src_stride, w, h, bpc, stride, one, 1, num_v, aim_v, den_v);
    *aim = aim_v[0];
    *den = den_v[0];
    return num_v[0];
}

static bool pipe0_two_vd_equal(const AdmState *d, AdmBuffer *b, const void *ref, const void *dis, int src_stride,
                               int w, int h, int bpc, int stride)
{
    AdmCsf csf[2][4];
    test_csf(csf);
    const AdmCsf *const two[2] = { &csf[0][0], &csf[1][0] };
    float num2[2], aim2[2], den2[2];
    run_pipe0_vd(d, b, ref, dis, src_stride, w, h, bpc, stride, two, 2, num2, aim2, den2);
    for (int v = 0; v < 2; v++) {
        const AdmCsf *const one[2] = { &csf[v][0], &csf[v][0] };
        float num1[2], aim1[2], den1[2];
        run_pipe0_vd(d, b, ref, dis, src_stride, w, h, bpc, stride, one, 1, num1, aim1, den1);
        if (memcmp(&num1[0], &num2[v], sizeof(float)) || memcmp(&aim1[0], &aim2[v], sizeof(float)) ||
            memcmp(&den1[0], &den2[v], sizeof(float)))
            return false;
    }
    return true;
}

static void run_pipe123_vd(const AdmState *d, AdmBuffer *b, const int32_t *ref, const int32_t *dis, int in_stride,
                           int w, int h, int scale, int stride, const AdmCsf *const csf[2], int n_vd, float num[2],
                           float aim[2], float den[2])
{
    const int w_half = (w + 1) / 2, h_half = (h + 1) / 2;
    poison_i32_bands(b, h_half, stride);
    b->enhn_gain_limit = DEFAULT_ADM_ENHN_GAIN_LIMIT;
    b->div_lookup = div_lookup;
    b->pipe_ref_src = ref;
    b->pipe_dis_src = dis;
    b->pipe_ref_stride = b->pipe_dis_stride = in_stride;
    b->pipe_w = w;
    b->pipe_h = h;
    b->dwt2_row_s123 = d->buf.dwt2_row_s123;
    b->den_accum[0] = b->den_accum[1] = b->den_accum[2] = 0;
    adm_den_shifts_s123(w_half, h_half, &b->den_shift_accum, &b->den_shift_cub);
    d->i4_adm_dwt_decouple_cm(b, w_half, h_half, stride, scale, csf, n_vd, num, aim);
    for (int v = 0; v < n_vd; v++)
        den[v] = adm_csf_den_s123_finish(b->den_accum[0], b->den_accum[1], b->den_accum[2], scale,
                                         b->den_shift_accum, b->den_shift_cub, w_half, h_half, csf[v]);
}

static float run_pipe123(const AdmState *d, AdmBuffer *b, const int32_t *ref, const int32_t *dis, int in_stride,
                         int w, int h, int scale, int stride, float *aim, float *den)
{
    AdmCsf csf[2][4];
    test_csf(csf);
    const AdmCsf *const one[2] = { &csf[0][scale], &csf[0][scale] };
    float num_v[2], aim_v[2], den_v[2];
    run_pipe123_vd(d, b, ref, dis, in_stride, w, h, scale, stride, one, 1, num_v, aim_v, den_v);
    *aim = aim_v[0];
    *den = den_v[0];
    return num_v[0];
}

static bool pipe123_two_vd_equal(const AdmState *d, AdmBuffer *b, const int32_t *ref, const int32_t *dis,
                                 int in_stride, int w, int h, int scale, int stride)
{
    AdmCsf csf[2][4];
    test_csf(csf);
    const AdmCsf *const two[2] = { &csf[0][scale], &csf[1][scale] };
    float num2[2], aim2[2], den2[2];
    run_pipe123_vd(d, b, ref, dis, in_stride, w, h, scale, stride, two, 2, num2, aim2, den2);
    for (int v = 0; v < 2; v++) {
        const AdmCsf *const one[2] = { &csf[v][scale], &csf[v][scale] };
        float num1[2], aim1[2], den1[2];
        run_pipe123_vd(d, b, ref, dis, in_stride, w, h, scale, stride, one, 1, num1, aim1, den1);
        if (memcmp(&num1[0], &num2[v], sizeof(float)) || memcmp(&aim1[0], &aim2[v], sizeof(float)) ||
            memcmp(&den1[0], &den2[v], sizeof(float)))
            return false;
    }
    return true;
}

static void pipe_tight_region(int w_half, int h_half, int tight[4])
{
    int dl, dr;
    adm_decouple_cols(w_half, &dl, &dr);
    int dt = (int)(h_half * ADM_BORDER_FACTOR - 0.5 - 1);
    if (dt < 0) dt = 0;
    int db = h_half - dt + 2;
    if (db > h_half) db = h_half;
    tight[0] = dt > 2 ? dt - 2 : 0;
    tight[1] = db + 2 < h_half ? db + 2 : h_half;
    tight[2] = dl > 2 ? dl - 2 : 0;
    tight[3] = dr + 2 < w_half ? dr + 2 : w_half;
}

static void check_adm_cm_pipe(void)
{
    div_lookup_generator();
    static const int widths[] = { 20, 28, 29, 30, 31, 32, 33, 34, 35, 48, 64, 65, 97, 130, 200 };
    static const int heights[] = { 20, 28, 29, 30, 34, 40, 64, 71 };
    static const int depths[] = { 8, 10, 12, 16 };

    for (size_t iw = 0; iw < sizeof(widths) / sizeof(*widths); iw++) {
    for (size_t ih = 0; ih < sizeof(heights) / sizeof(*heights); ih++) {
        const int w = widths[iw], h = heights[ih];
        const int w_half = (w + 1) / 2, h_half = (h + 1) / 2;

        AdmBuffer buf_u, buf_p;
        if (adm_ref_buffer_alloc(&buf_u, w, h)) continue;
        if (adm_ref_buffer_alloc(&buf_p, w, h)) {
            adm_ref_buffer_free(&buf_u);
            continue;
        }
        dwt2_src_indices_filt(buf_u.ind_y, buf_u.ind_x, w, h);
        dwt2_src_indices_filt(buf_p.ind_y, buf_p.ind_x, w, h);
        const int stride = buf_u.stride;
        const int src_stride = w + 5;
        int tight[4];
        pipe_tight_region(w_half, h_half, tight);
        int32_t *ll_c[2] = { malloc((size_t) h_half * stride * sizeof(int32_t)),
                             malloc((size_t) h_half * stride * sizeof(int32_t)) };

        for (size_t id = 0; id < sizeof(depths) / sizeof(*depths); id++) {
            const int bpc = depths[id];
            buf_u.bpc = bpc;
            const size_t nsrc = (size_t) h * src_stride;
            uint8_t *ref8 = NULL, *dis8 = NULL;
            uint16_t *ref16 = NULL, *dis16 = NULL;
            if (bpc == 8) {
                ref8 = malloc(nsrc); dis8 = malloc(nsrc);
            } else {
                ref16 = malloc(nsrc * 2); dis16 = malloc(nsrc * 2);
            }
            const uint32_t maxv = (1u << bpc) - 1;

            for (int var = 0; var < 2; var++) {
                const uint32_t amp = var ? (maxv >> 6) + 1 : (maxv >> 2) + 1;
                const uint32_t base = (maxv >> 1) - (amp >> 1);
                for (size_t k = 0; k < nsrc; k++) {
                    const uint32_t o = base + checkasm_rand_uint32() % amp;
                    int64_t d = (int64_t) o + (int64_t) (checkasm_rand_uint32() % 9) - 4;
                    if (checkasm_rand_uint32() % 16 == 0) d = base + checkasm_rand_uint32() % amp;
                    if (d < 0) d = 0;
                    if (d > (int64_t) maxv) d = maxv;
                    if (bpc == 8) { ref8[k] = (uint8_t) o; dis8[k] = (uint8_t) d; }
                    else { ref16[k] = (uint16_t) o; dis16[k] = (uint16_t) d; }
                }
                const void *ref = bpc == 8 ? (const void *) ref8 : (const void *) ref16;
                const void *dis = bpc == 8 ? (const void *) dis8 : (const void *) dis16;

                for (int region = 0; region < 2; region++) {
                    const int r0 = region ? tight[0] : 0, r1 = region ? tight[1] : INT_MAX;
                    const int c0 = region ? tight[2] : 0, c1 = region ? tight[3] : INT_MAX;
                    dwt_set_region(&buf_u, r0, r1, c0, c1);
                    dwt_set_region(&buf_p, r0, r1, c0, c1);

                    if (checkasm_check_func(dispatch_state(checkasm_get_cpu_flags(), false, 8).adm_dwt_decouple_cm,
                                             "adm_cm_pipe_%dx%d_b%d_v%d_r%d", w, h, bpc, var, region))
                    {
                        const int mode = DEFAULT_ADM_CSF_MODE;
                        const double view_dist = DEFAULT_ADM_NORM_VIEW_DIST;
                        const int display_height = DEFAULT_ADM_REF_DISPLAY_HEIGHT;
                        const unsigned flags = checkasm_get_cpu_flags();
                        const int rr0 = r0 > 0 ? r0 : 0, rr1 = r1 < h_half ? r1 : h_half;
                        const int cc0 = c0 > 0 ? c0 : 0, cc1 = c1 < w_half ? c1 : w_half;

                        if (bpc == 8) {
                            adm_dwt2_8(ref8, &buf_u.ref_dwt2, &buf_u, w, h, src_stride, stride);
                            adm_dwt2_8(dis8, &buf_u.dis_dwt2, &buf_u, w, h, src_stride, stride);
                        } else {
                            adm_dwt2_16(ref16, &buf_u.ref_dwt2, &buf_u, w, h, src_stride, stride);
                            adm_dwt2_16(dis16, &buf_u.dis_dwt2, &buf_u, w, h, src_stride, stride);
                        }
                        adm_decouple(&buf_u, w_half, h_half, stride, DEFAULT_ADM_ENHN_GAIN_LIMIT, div_lookup);
                        adm_csf(&buf_u, w_half, h_half, stride, view_dist, display_height, mode,
                                DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE, false);
                        const float num_u = adm_cm(&buf_u, w_half, h_half, stride, stride, view_dist,
                                                   display_height, mode, DEFAULT_ADM_CSF_SCALE,
                                                   DEFAULT_ADM_CSF_DIAG_SCALE, DEFAULT_ADM_NOISE_WEIGHT, false);
                        adm_csf(&buf_u, w_half, h_half, stride, view_dist, display_height, mode,
                                DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE, true);
                        const float aim_u = adm_cm(&buf_u, w_half, h_half, stride, stride, view_dist,
                                                   display_height, mode, DEFAULT_ADM_CSF_SCALE,
                                                   DEFAULT_ADM_CSF_DIAG_SCALE, 0.0, true);
                        const float den_u = adm_csf_den_scale(&buf_u.ref_dwt2, w_half, h_half, stride, view_dist,
                                                              display_height, mode, DEFAULT_ADM_CSF_SCALE,
                                                              DEFAULT_ADM_CSF_DIAG_SCALE,
                                                              DEFAULT_ADM_NOISE_WEIGHT);

                        float aim_c, den_c;
                        const AdmState dispatch_c = dispatch_state(0, false, bpc);
                        const float num_c = run_pipe0(&dispatch_c, &buf_p, ref, dis, src_stride, w, h, bpc, stride,
                                                      &aim_c, &den_c);
                        memcpy(ll_c[0], buf_p.i4_ref_dwt2.band_a, (size_t) h_half * stride * sizeof(int32_t));
                        memcpy(ll_c[1], buf_p.i4_dis_dwt2.band_a, (size_t) h_half * stride * sizeof(int32_t));
                        if (!close_enough(num_u, num_c, 1e-6f) || !close_enough(aim_u, aim_c, 1e-6f) ||
                            !close_enough(den_u, den_c, 1e-6f) ||
                            !ll_band_equal(buf_u.i4_ref_dwt2.band_a, ll_c[0], stride, rr0, rr1, cc0, cc1) ||
                            !ll_band_equal(buf_u.i4_dis_dwt2.band_a, ll_c[1], stride, rr0, rr1, cc0, cc1)) {
                            checkasm_fail();
                                fprintf(stderr, "separate %.9g / %.9g / %.9g, pipelined %.9g / %.9g / %.9g\n",
                                        num_u, aim_u, den_u, num_c, aim_c, den_c);
                        }

#if ARCH_X86
                        if (w_half <= 16)
                            continue;
#endif

                        float aim_p, den_p;
                        const AdmState dispatch_p = dispatch_state(flags, false, bpc);
                        const float num_p = run_pipe0(&dispatch_p, &buf_p, ref, dis, src_stride, w, h, bpc,
                                                      stride, &aim_p, &den_p);
                        if (memcmp(&num_c, &num_p, sizeof(num_c)) != 0 || memcmp(&aim_c, &aim_p, sizeof(aim_c)) != 0 ||
                            memcmp(&den_c, &den_p, sizeof(den_c)) != 0 ||
                            !ll_band_equal(ll_c[0], buf_p.i4_ref_dwt2.band_a, stride, rr0, rr1, cc0, cc1) ||
                            !ll_band_equal(ll_c[1], buf_p.i4_dis_dwt2.band_a, stride, rr0, rr1, cc0, cc1)) {
                            checkasm_fail();
                                fprintf(stderr, "C %.9g / %.9g / %.9g, simd %.9g / %.9g / %.9g\n",
                                        num_c, aim_c, den_c, num_p, aim_p, den_p);
                        }

                        float aim_a, den_a;
                        const AdmState dispatch_a = dispatch_state(flags, true, bpc);
                        const float num_a = run_pipe0(&dispatch_a, &buf_p, ref, dis, src_stride, w, h,
                                                      bpc, stride, &aim_a, &den_a);
                        if (!close_enough(num_c, num_a, 1e-5f) ||
                            fabsf(aim_c - aim_a) > 3e-5f * (num_c + 1.0f) ||
                            memcmp(&den_c, &den_a, sizeof(den_c)) != 0) {
                            checkasm_fail();
                                fprintf(stderr, "C %.9g / %.9g, approximate %.9g / %.9g\n",
                                        num_c, aim_c, num_a, aim_a);
                        }

                        if (!pipe0_two_vd_equal(&dispatch_c, &buf_p, ref, dis, src_stride, w, h, bpc, stride) ||
                            !pipe0_two_vd_equal(&dispatch_p, &buf_p, ref, dis, src_stride, w, h, bpc, stride) ||
                            !pipe0_two_vd_equal(&dispatch_a, &buf_p, ref, dis, src_stride, w, h, bpc, stride)) {
                            checkasm_fail();
                            fprintf(stderr, "two viewing distances differ from two passes, scale 0, %dx%d\n", w, h);
                        }
                    }
                }
            }
            free(ref8); free(dis8); free(ref16); free(dis16);
        }

        free(ll_c[0]); free(ll_c[1]);
        adm_ref_buffer_free(&buf_u);
        adm_ref_buffer_free(&buf_p);
    }
    }
}

static void check_adm_i4_cm_pipe(void)
{
    div_lookup_generator();
    static const int widths[] = { 20, 28, 29, 30, 34, 35, 48, 64, 65, 97, 130, 200 };
    static const int heights[] = { 20, 28, 29, 30, 34, 40, 64, 71 };

    for (size_t iw = 0; iw < sizeof(widths) / sizeof(*widths); iw++) {
    for (size_t ih = 0; ih < sizeof(heights) / sizeof(*heights); ih++) {
        const int w = widths[iw], h = heights[ih];
        const int w_half = (w + 1) / 2, h_half = (h + 1) / 2;

        AdmBuffer buf_u, buf_p;
        if (adm_ref_buffer_alloc(&buf_u, 2 * w, 2 * h)) continue;
        if (adm_ref_buffer_alloc(&buf_p, 2 * w, 2 * h)) {
            adm_ref_buffer_free(&buf_u);
            continue;
        }
        dwt2_src_indices_filt(buf_u.ind_y, buf_u.ind_x, w, h);
        dwt2_src_indices_filt(buf_p.ind_y, buf_p.ind_x, w, h);
        const int stride = buf_u.stride;
        const int in_stride = stride + 3;
        int tight[4];
        pipe_tight_region(w_half, h_half, tight);
        int32_t *ll_c[2] = { malloc((size_t) h_half * stride * sizeof(int32_t)),
                             malloc((size_t) h_half * stride * sizeof(int32_t)) };

        const size_t nin = (size_t) h * in_stride;
        int32_t *ref = malloc(nin * sizeof(int32_t)), *dis = malloc(nin * sizeof(int32_t));

        for (int var = 0; var < 2; var++) {
            if (var && w_half < 32) continue;
            const int32_t range = var ? 0x100000 : 8000;
            for (size_t k = 0; k < nin; k++) {
                const int32_t o = (int32_t)(checkasm_rand_uint32() % (2 * (uint32_t)range + 1)) - range;
                int32_t d = o + (int32_t)(checkasm_rand_uint32() % 17) - 8;
                if (checkasm_rand_uint32() % 16 == 0)
                    d = (int32_t)(checkasm_rand_uint32() % (2 * (uint32_t)range + 1)) - range;
                ref[k] = o;
                dis[k] = d;
            }

            for (int scale = 1; scale <= 3; scale++) {
            for (int region = 0; region < 2; region++) {
                const int r0 = region ? tight[0] : 0, r1 = region ? tight[1] : INT_MAX;
                const int c0 = region ? tight[2] : 0, c1 = region ? tight[3] : INT_MAX;
                dwt_set_region(&buf_u, r0, r1, c0, c1);
                dwt_set_region(&buf_p, r0, r1, c0, c1);

                if (checkasm_check_func(dispatch_state(checkasm_get_cpu_flags(), false, 8).i4_adm_dwt_decouple_cm,
                                         "i4_adm_cm_pipe_%dx%d_scale%d_v%d_r%d", w, h, scale, var, region))
                {
                    const int mode = DEFAULT_ADM_CSF_MODE;
                    const double view_dist = DEFAULT_ADM_NORM_VIEW_DIST;
                    const int display_height = DEFAULT_ADM_REF_DISPLAY_HEIGHT;
                    const unsigned flags = checkasm_get_cpu_flags();
                    const int rr0 = r0 > 0 ? r0 : 0, rr1 = r1 < h_half ? r1 : h_half;
                    const int cc0 = c0 > 0 ? c0 : 0, cc1 = c1 < w_half ? c1 : w_half;

                    adm_dwt2_s123_combined(ref, dis, &buf_u, w, h, in_stride, in_stride, stride, scale);
                    adm_decouple_s123(&buf_u, w_half, h_half, stride, DEFAULT_ADM_ENHN_GAIN_LIMIT, div_lookup);
                    i4_adm_csf(&buf_u, scale, w_half, h_half, stride, view_dist, display_height, mode,
                               DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE, false);
                    const float num_u = i4_adm_cm(&buf_u, w_half, h_half, stride, stride, scale, view_dist,
                                                  display_height, mode, DEFAULT_ADM_CSF_SCALE,
                                                  DEFAULT_ADM_CSF_DIAG_SCALE, DEFAULT_ADM_NOISE_WEIGHT, false);
                    i4_adm_csf(&buf_u, scale, w_half, h_half, stride, view_dist, display_height, mode,
                               DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE, true);
                    const float aim_u = i4_adm_cm(&buf_u, w_half, h_half, stride, stride, scale, view_dist,
                                                  display_height, mode, DEFAULT_ADM_CSF_SCALE,
                                                  DEFAULT_ADM_CSF_DIAG_SCALE, 0.0, true);
                    const float den_u = adm_csf_den_s123(&buf_u.i4_ref_dwt2, scale, w_half, h_half, stride,
                                                         view_dist, display_height, mode, DEFAULT_ADM_CSF_SCALE,
                                                         DEFAULT_ADM_CSF_DIAG_SCALE, DEFAULT_ADM_NOISE_WEIGHT);

                    float aim_c, den_c;
                    const AdmState dispatch_c = dispatch_state(0, false, 8);
                    const float num_c = run_pipe123(&dispatch_c, &buf_p, ref, dis, in_stride, w, h, scale, stride,
                                                    &aim_c, &den_c);
                    memcpy(ll_c[0], buf_p.i4_ref_dwt2.band_a, (size_t) h_half * stride * sizeof(int32_t));
                    memcpy(ll_c[1], buf_p.i4_dis_dwt2.band_a, (size_t) h_half * stride * sizeof(int32_t));
                    if (!close_enough(num_u, num_c, 1e-6f) || !close_enough(aim_u, aim_c, 1e-6f) ||
                        !close_enough(den_u, den_c, 1e-6f) ||
                        !ll_band_equal(buf_u.i4_ref_dwt2.band_a, ll_c[0], stride, rr0, rr1, cc0, cc1) ||
                        !ll_band_equal(buf_u.i4_dis_dwt2.band_a, ll_c[1], stride, rr0, rr1, cc0, cc1)) {
                        checkasm_fail();
                            fprintf(stderr, "separate %.9g / %.9g / %.9g, pipelined %.9g / %.9g / %.9g\n",
                                    num_u, aim_u, den_u, num_c, aim_c, den_c);
                    }

                    float aim_p, den_p;
                    const AdmState dispatch_p = dispatch_state(flags, false, 8);
                    const float num_p = run_pipe123(&dispatch_p, &buf_p, ref, dis, in_stride, w, h,
                                                    scale, stride, &aim_p, &den_p);
                    if (memcmp(&num_c, &num_p, sizeof(num_c)) != 0 || memcmp(&aim_c, &aim_p, sizeof(aim_c)) != 0 ||
                        memcmp(&den_c, &den_p, sizeof(den_c)) != 0 ||
                        !ll_band_equal(ll_c[0], buf_p.i4_ref_dwt2.band_a, stride, rr0, rr1, cc0, cc1) ||
                        !ll_band_equal(ll_c[1], buf_p.i4_dis_dwt2.band_a, stride, rr0, rr1, cc0, cc1)) {
                        checkasm_fail();
                            fprintf(stderr, "C %.9g / %.9g / %.9g, simd %.9g / %.9g / %.9g\n",
                                    num_c, aim_c, den_c, num_p, aim_p, den_p);
                    }

                    const float tol_a = 1e-3f;
                    float aim_a, den_a;
                    const AdmState dispatch_a = dispatch_state(flags, true, 8);
                    const float num_a = run_pipe123(&dispatch_a, &buf_p, ref, dis, in_stride, w, h,
                                                    scale, stride, &aim_a, &den_a);
                    if (!close_enough(num_c, num_a, tol_a) ||
                        fabsf(aim_c - aim_a) > tol_a * (num_c + 1.0f) ||
                        memcmp(&den_c, &den_a, sizeof(den_c)) != 0) {
                        checkasm_fail();
                            fprintf(stderr, "C %.9g / %.9g, approximate %.9g / %.9g\n",
                                    num_c, aim_c, num_a, aim_a);
                    }

                    if (!pipe123_two_vd_equal(&dispatch_c, &buf_p, ref, dis, in_stride, w, h, scale, stride) ||
                        !pipe123_two_vd_equal(&dispatch_p, &buf_p, ref, dis, in_stride, w, h, scale, stride) ||
                        !pipe123_two_vd_equal(&dispatch_a, &buf_p, ref, dis, in_stride, w, h, scale, stride)) {
                        checkasm_fail();
                        fprintf(stderr, "two viewing distances differ from two passes, scale %d, %dx%d\n", scale, w, h);
                    }
                }
            }
            }
        }
        free(ref); free(dis);
        free(ll_c[0]); free(ll_c[1]);

        adm_ref_buffer_free(&buf_u);
        adm_ref_buffer_free(&buf_p);
    }
    }
}

#if ARCH_AARCH64
static void check_adm_cm_options(void)
{
    static const struct adm_test_size sizes[] = { { 20, 20 }, { 32, 40 }, { 34, 28 }, { 67, 45 }, { 130, 64 } };
    div_lookup_generator();
    const AdmState c = dispatch_state(0, false, 16);
    const AdmState simd = dispatch_state(checkasm_get_cpu_flags(), false, 16);
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); i++)
    for (int scale = 0; scale < 4; scale++)
    for (int mode = 0; mode < 4; mode++) {
        const int w = sizes[i].w, h = sizes[i].h;
        if (scale ? !checkasm_check_func(simd.i4_adm_dwt_decouple_cm, "i4_adm_cm_%dx%d_scale%d_csf%d", w, h, scale, mode)
                  : !checkasm_check_func(simd.adm_dwt_decouple_cm, "adm_cm_%dx%d_csf%d", w, h, mode))
            continue;

        AdmBuffer buf;
        if (adm_ref_buffer_alloc(&buf, 2 * w, 2 * h)) continue;
        dwt2_src_indices_filt(buf.ind_y, buf.ind_x, w, h);
        dwt_clear_region(&buf);
        const size_t n = (size_t) w * h;
        uint16_t *src16[2] = { malloc(n * sizeof(uint16_t)), malloc(n * sizeof(uint16_t)) };
        int32_t *src32[2] = { malloc(n * sizeof(int32_t)), malloc(n * sizeof(int32_t)) };
        for (int rep = 0; rep < 4; rep++) {
            for (size_t k = 0; k < n; k++) {
                const uint32_t o = checkasm_rand_uint32(), d = (rep & 1) ? checkasm_rand_uint32() : o / 2;
                const int shift = scale == 1 ? 17 : 7;
                src16[0][k] = rep & 1 ? -(o >> 31) : o >> 16;
                src16[1][k] = rep & 1 ? -(d >> 31) : d >> 16;
                src32[0][k] = (int32_t) o >> shift;
                src32[1][k] = (int32_t) d >> shift;
            }
            AdmCsf csf[2][4];
            ref_csf_init(csf[0], DEFAULT_ADM_NORM_VIEW_DIST, DEFAULT_ADM_REF_DISPLAY_HEIGHT, mode,
                         DEFAULT_ADM_CSF_SCALE, DEFAULT_ADM_CSF_DIAG_SCALE, DEFAULT_ADM_NOISE_WEIGHT);
            ref_csf_init(csf[1], 4.5, DEFAULT_ADM_REF_DISPLAY_HEIGHT, mode, DEFAULT_ADM_CSF_SCALE,
                         DEFAULT_ADM_CSF_DIAG_SCALE, 0.5);
            if (rep & 2) {
                csf[1][0].i_rfactor[0] = UINT16_MAX;    /* products that don't fit in 16 bits */
                csf[1][0].i_rfactor[2] = 32768;    /* products half way between two results */
                csf[1][scale].rfactor[2] = UINT32_MAX;
            }
            const AdmCsf *const two[2] = { &csf[0][scale], &csf[1][scale] };
            float out[2][3][2];
            for (int s = 0; s < 2; s++) {
                const AdmState *d = s ? &simd : &c;
                if (scale)
                    run_pipe123_vd(d, &buf, src32[0], src32[1], w, w, h, scale, buf.stride, two, 2, out[s][0],
                                   out[s][1], out[s][2]);
                else
                    run_pipe0_vd(d, &buf, src16[0], src16[1], w, w, h, 16, buf.stride, two, 2, out[s][0],
                                 out[s][1], out[s][2]);
            }
            if (memcmp(out[0], out[1], sizeof(out[0])) && checkasm_fail())
                for (int v = 0; v < 2; v++)
                    fprintf(stderr, "C %.9g / %.9g / %.9g, simd %.9g / %.9g / %.9g\n", out[0][0][v], out[0][1][v],
                            out[0][2][v], out[1][0][v], out[1][1][v], out[1][2][v]);
        }
        for (int k = 0; k < 2; k++) {
            free(src16[k]);
            free(src32[k]);
        }
        adm_ref_buffer_free(&buf);
    }
}
#endif

void checkasm_check_adm(void)
{
    check_adm_dwt2();
    checkasm_report("adm_dwt2");

    check_adm_dwt2_lo();
    checkasm_report("adm_dwt2_lo");

    check_adm_decouple();
    checkasm_report("adm_decouple");

    check_adm_dwt2_s123();
    checkasm_report("adm_dwt2_s123");

    check_adm_decouple_s123();
    checkasm_report("adm_decouple_s123");

    check_adm_csf_den();
    checkasm_report("adm_csf_den");

    check_adm_cm_pipe();
    checkasm_report("adm_cm_pipe");
    check_adm_i4_cm_pipe();
    checkasm_report("adm_i4_cm_pipe");

#if ARCH_AARCH64
    check_adm_cm_options();
    checkasm_report("adm_cm_options");
#endif
}
