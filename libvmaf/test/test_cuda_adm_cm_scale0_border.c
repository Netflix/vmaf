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

/*
 * Tests for the vertical border clamp in CUDA ADM scale-0 contrast masking:
 * frames >= 33 pixels wide with bottom-border signal (band heights 9..15) and
 * top-band signal on a 64x40 frame where 8-row tile reads go past row h - 1.
 * Right-border and corner cases need frames 17 to 28 pixels wide and are not
 * in this test.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "test.h"

#include "libvmaf/feature.h"
#include "libvmaf/libvmaf.h"
#include "libvmaf/libvmaf_cuda.h"
#include "libvmaf/picture.h"

#define SKIP_EXIT_CODE 77

/*
 * Both integer_adm.c and integer_adm_cuda.c accumulate scale 0 num_scale and
 * den_scale in IEEE-754 binary32 (FLT_EPSILON = 2^-23 ~ 1.19e-7) on the host
 * before widening to double. When the integer contrast-masking and CSF
 * denominator accumulators match, for 0 <= num_scale0 < 16 one binary32 ulp is
 * at most 2^-20 (~9.5e-7, equal to 8 * FLT_EPSILON), bounding binary32
 * rounding of num_scale0 and of scale0 in [0, 1]. Without the vertical clamp,
 * the cases below shift scale0 by 9.7e-5 to 2.0e-2 and num_scale0 by 1.1e-3 to
 * 1.8e-1, except 33x29 and 34x30 where the last row is not scored (shift 0).
 */
#define SCORE_TOLERANCE 1e-6

enum pattern_kind {
    PATTERN_BOTTOM_EDGE,
    PATTERN_TOP_BAND,
};

struct frame_case {
    unsigned w;
    unsigned h;
    enum VmafPixelFormat pix_fmt;
    enum pattern_kind pattern;
};

static int clamp_sample(int v, int max_val)
{
    return v < 0 ? 0 : (v > max_val ? max_val : v);
}

static void store_sample(VmafPicture *pic, unsigned plane, unsigned x,
                         unsigned y, int val)
{
    uint8_t *row = (uint8_t *)pic->data[plane] +
                   (size_t)y * (size_t)pic->stride[plane];
    if (pic->bpc == 8)
        row[x] = (uint8_t)val;
    else
        ((uint16_t *)row)[x] = (uint16_t)val;
}

static void fill_pair(VmafPicture *ref, VmafPicture *dis,
                      enum pattern_kind pattern)
{
    const int mid = 1 << (ref->bpc - 1);
    const int step = 1 << (ref->bpc - 8);
    const int max_val = (1 << ref->bpc) - 1;

    for (unsigned p = 0; p < 3; p++) {
        for (unsigned y = 0; y < ref->h[p]; y++) {
            for (unsigned x = 0; x < ref->w[p]; x++) {
                store_sample(ref, p, x, y, mid);
                store_sample(dis, p, x, y, mid);
            }
        }
    }

    const unsigned w = ref->w[0];
    const unsigned h = ref->h[0];

    switch (pattern) {
    case PATTERN_BOTTOM_EDGE:
        /*
         * Perturbing only luma row h - 1 leaves scale 0 DWT rows 0 .. h_0 - 2
         * identically zero on even heights (and at most one row per 8-row tile
         * non-zero at h = 17), so per-tile and per-row rounding are equal.
         */
        for (unsigned x = 0; x < w; x++) {
            const int rv = mid + ((x & 1u) ? 40 * step : -40 * step);
            const int dv = mid + (((int)((x * 3u + 1u) % 5u) - 2) * 35 * step);
            store_sample(ref, 0, x, h - 1, clamp_sample(rv, max_val));
            store_sample(dis, 0, x, h - 1, clamp_sample(dv, max_val));
        }
        break;
    case PATTERN_TOP_BAND:
        for (unsigned y = 0; y < 4; y++) {
            for (unsigned x = 0; x < w; x++) {
                const int rv = mid +
                    ((((x / 2u) + (y / 2u)) & 1u) ? 50 * step : -50 * step);
                const int dv = mid +
                    ((((int)((x / 2u) * 3u + (y / 2u)) % 5) - 2) * 40 * step);
                store_sample(ref, 0, x, y, clamp_sample(rv, max_val));
                store_sample(dis, 0, x, y, clamp_sample(dv, max_val));
            }
        }
        break;
    }
}

static int make_pair(VmafPicture *ref, VmafPicture *dis, unsigned w, unsigned h,
                     enum VmafPixelFormat pix_fmt, unsigned bpc,
                     enum pattern_kind pattern)
{
    int err = vmaf_picture_alloc(ref, pix_fmt, bpc, w, h);
    if (err)
        return err;
    err = vmaf_picture_alloc(dis, pix_fmt, bpc, w, h);
    if (err) {
        vmaf_picture_unref(ref);
        return err;
    }

    fill_pair(ref, dis, pattern);
    return 0;
}

static int run_adm_scale0(int use_cuda, unsigned w, unsigned h,
                          enum VmafPixelFormat pix_fmt, unsigned bpc,
                          enum pattern_kind pattern, double *num_scale0,
                          double *scale0)
{
    VmafConfiguration cfg = {
        .log_level = VMAF_LOG_LEVEL_NONE,
    };
    if (!use_cuda)
        cfg.cpumask = ~(uint64_t)0;

    VmafContext *vmaf = NULL;
    int err = vmaf_init(&vmaf, cfg);
    if (err)
        return err;

    VmafCudaState *cu_state = NULL;
    if (use_cuda) {
        VmafCudaConfiguration cu_cfg = { 0 };
        err = vmaf_cuda_state_init(&cu_state, cu_cfg);
        if (!err)
            err = vmaf_cuda_import_state(vmaf, cu_state);
    }

    VmafFeatureDictionary *opts = NULL;
    if (!err)
        err = vmaf_feature_dictionary_set(&opts, "debug", "true");
    if (!err) {
        err = vmaf_use_feature(vmaf, use_cuda ? "adm_cuda" : "adm", opts);
        opts = NULL;
    }
    if (opts)
        vmaf_feature_dictionary_free(&opts);

    if (!err) {
        VmafPicture ref, dis;
        err = make_pair(&ref, &dis, w, h, pix_fmt, bpc, pattern);
        if (!err)
            err = vmaf_read_pictures(vmaf, &ref, &dis, 0);
    }
    if (!err)
        err = vmaf_read_pictures(vmaf, NULL, NULL, 0);
    if (!err) {
        err = vmaf_feature_score_at_index(vmaf, "integer_adm_num_scale0",
                                          num_scale0, 0);
    }
    if (!err) {
        err = vmaf_feature_score_at_index(vmaf, "integer_adm_scale0",
                                          scale0, 0);
    }

    err |= vmaf_close(vmaf);
    free(cu_state);
    return err;
}

static int have_cuda_device(void)
{
    VmafContext *vmaf = NULL;
    VmafConfiguration cfg = {
        .log_level = VMAF_LOG_LEVEL_NONE,
    };
    if (vmaf_init(&vmaf, cfg))
        return 0;

    VmafCudaState *cu_state = NULL;
    VmafCudaConfiguration cu_cfg = { 0 };
    const int ok = !vmaf_cuda_state_init(&cu_state, cu_cfg);
    if (ok)
        vmaf_cuda_import_state(vmaf, cu_state);

    vmaf_close(vmaf);
    free(cu_state);
    return ok;
}

static char *check_cases(const struct frame_case *cases, size_t n_cases)
{
    for (size_t i = 0; i < n_cases; i++) {
        for (unsigned bpc = 8; bpc <= 10; bpc += 2) {
            double cuda_num = 0.0, cuda_s0 = 0.0;
            double cpu_num = 0.0, cpu_s0 = 0.0;

            int err = run_adm_scale0(1, cases[i].w, cases[i].h,
                                     cases[i].pix_fmt, bpc, cases[i].pattern,
                                     &cuda_num, &cuda_s0);
            mu_assert("adm_cuda feature extraction failed", !err);

            err = run_adm_scale0(0, cases[i].w, cases[i].h,
                                 cases[i].pix_fmt, bpc, cases[i].pattern,
                                 &cpu_num, &cpu_s0);
            mu_assert("scalar adm feature extraction failed", !err);

            if (!isfinite(cuda_num) || !isfinite(cuda_s0) ||
                fabs(cuda_num - cpu_num) > SCORE_TOLERANCE ||
                fabs(cuda_s0 - cpu_s0) > SCORE_TOLERANCE)
            {
                fprintf(stderr,
                        "%ux%u %u-bit pattern=%d: "
                        "num_scale0 cuda=%.9g cpu=%.9g, "
                        "scale0 cuda=%.9g cpu=%.9g\n",
                        cases[i].w, cases[i].h, bpc, (int)cases[i].pattern,
                        cuda_num, cpu_num, cuda_s0, cpu_s0);
            }
            mu_assert("non-finite CUDA ADM scale 0 score",
                      isfinite(cuda_num) && isfinite(cuda_s0));
            mu_assert("CUDA ADM integer_adm_num_scale0 differs from CPU",
                      fabs(cuda_num - cpu_num) <= SCORE_TOLERANCE);
            mu_assert("CUDA ADM integer_adm_scale0 differs from CPU",
                      fabs(cuda_s0 - cpu_s0) <= SCORE_TOLERANCE);
        }
    }
    return NULL;
}

static char *test_scale0_bottom_border_positive(void)
{
    /*
     * Frames >= 33 pixels wide (scale-0 shift_cub >= 1): interior scored
     * bottom-border band heights 10..13 (h = 20, 24) and the 64x40 top-band
     * case (band 32x20) where the 8-row tile tail reads past row h - 1.
     */
    static const struct frame_case positive_cases[] = {
        { 40, 20, VMAF_PIX_FMT_YUV420P, PATTERN_BOTTOM_EDGE },
        { 40, 24, VMAF_PIX_FMT_YUV420P, PATTERN_BOTTOM_EDGE },
        { 48, 24, VMAF_PIX_FMT_YUV420P, PATTERN_BOTTOM_EDGE },
        { 64, 40, VMAF_PIX_FMT_YUV420P, PATTERN_TOP_BAND },
    };

    return check_cases(positive_cases,
                       sizeof(positive_cases) / sizeof(positive_cases[0]));
}

static char *test_scale0_bottom_border_boundary(void)
{
    /*
     * Bottom-border band-height boundaries at widths >= 33 (odd and even):
     * narrowest scored height 9 (h = 17, 18), widest scored height 14 (h = 27,
     * 28), and height 15 (h = 29, 30), the first height where the border crop
     * excludes row h - 1.
     */
    static const struct frame_case boundary_cases[] = {
        { 33, 17, VMAF_PIX_FMT_YUV444P, PATTERN_BOTTOM_EDGE },
        { 34, 18, VMAF_PIX_FMT_YUV420P, PATTERN_BOTTOM_EDGE },
        { 33, 27, VMAF_PIX_FMT_YUV444P, PATTERN_BOTTOM_EDGE },
        { 34, 27, VMAF_PIX_FMT_YUV444P, PATTERN_BOTTOM_EDGE },
        { 33, 28, VMAF_PIX_FMT_YUV444P, PATTERN_BOTTOM_EDGE },
        { 34, 28, VMAF_PIX_FMT_YUV420P, PATTERN_BOTTOM_EDGE },
        { 64, 28, VMAF_PIX_FMT_YUV420P, PATTERN_BOTTOM_EDGE },
        { 33, 29, VMAF_PIX_FMT_YUV444P, PATTERN_BOTTOM_EDGE },
        { 34, 30, VMAF_PIX_FMT_YUV420P, PATTERN_BOTTOM_EDGE },
    };

    return check_cases(boundary_cases,
                       sizeof(boundary_cases) / sizeof(boundary_cases[0]));
}

char *run_tests(void)
{
    if (!have_cuda_device()) {
        fprintf(stderr, "no CUDA device available, skipping\n");
        exit(SKIP_EXIT_CODE);
    }

    mu_run_test(test_scale0_bottom_border_positive);
    mu_run_test(test_scale0_bottom_border_boundary);
    return NULL;
}
