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
#define SCORE_TOLERANCE 1e-4

enum pattern_kind {
    PATTERN_ZERO,
    PATTERN_FLAT,
    PATTERN_RIPPLE,
};

struct frame_case {
    unsigned w;
    unsigned h;
    enum VmafPixelFormat pix_fmt;
    enum pattern_kind pattern;
};

static void fill_plane(VmafPicture *pic, unsigned plane,
                       enum pattern_kind pattern)
{
    const unsigned w = pic->w[plane];
    const unsigned h = pic->h[plane];
    const int mid = 1 << (pic->bpc - 1);
    const int flat = 1 << (pic->bpc - 2);
    const int step = 1 << (pic->bpc - 8);
    const int max_val = (1 << pic->bpc) - 1;

    for (unsigned y = 0; y < h; y++) {
        uint8_t *row = (uint8_t *)pic->data[plane] + y * pic->stride[plane];
        for (unsigned x = 0; x < w; x++) {
            int val = mid;
            if (plane == 0) {
                if (pattern == PATTERN_ZERO) {
                    val = 0;
                } else if (pattern == PATTERN_FLAT) {
                    val = flat;
                } else {
                    const int delta = ((int)(x * 7u + y * 13u) % 7) - 3;
                    val = mid + delta * step;
                    if (val < 0)
                        val = 0;
                    if (val > max_val)
                        val = max_val;
                }
            }
            if (pic->bpc == 8)
                row[x] = (uint8_t)val;
            else
                ((uint16_t *)row)[x] = (uint16_t)val;
        }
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

    for (unsigned p = 0; p < 3; p++) {
        fill_plane(ref, p, pattern);
        fill_plane(dis, p, pattern);
    }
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
                        "num_scale0 cuda=%g cpu=%g, scale0 cuda=%g cpu=%g\n",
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

/* All frames are 176 rows tall so the CPU and CUDA paths differ only in the cube shift. */

static char *test_zero_cube_shift_positive(void)
{
    /*
     * Frame widths 29..32 produce scale 0 band widths w_0 = 15..16, where
     * ceil(log2(w_0)) - 4 == 0 for horizontal and vertical contrast masking.
     */
    static const struct frame_case positive_cases[] = {
        { 29, 176, VMAF_PIX_FMT_YUV444P, PATTERN_FLAT },
        { 29, 176, VMAF_PIX_FMT_YUV444P, PATTERN_RIPPLE },
        { 30, 176, VMAF_PIX_FMT_YUV420P, PATTERN_FLAT },
        { 30, 176, VMAF_PIX_FMT_YUV420P, PATTERN_RIPPLE },
        { 31, 176, VMAF_PIX_FMT_YUV444P, PATTERN_FLAT },
        { 31, 176, VMAF_PIX_FMT_YUV444P, PATTERN_RIPPLE },
        { 32, 176, VMAF_PIX_FMT_YUV420P, PATTERN_FLAT },
        { 32, 176, VMAF_PIX_FMT_YUV420P, PATTERN_RIPPLE },
    };

    return check_cases(positive_cases,
                       sizeof(positive_cases) / sizeof(positive_cases[0]));
}

static char *test_zero_cube_shift_boundary(void)
{
    /*
     * Smallest scale 0 band width where ADM is defined (17x176 4:4:4 and
     * 18x176 4:2:0, w_0 = 9, shift_cub = 0) and first widths where scale 0
     * horizontal and vertical shift_cub transitions from 0 to 1 (33 and 34,
     * w_0 = 17).
     */
    static const struct frame_case boundary_cases[] = {
        { 17, 176, VMAF_PIX_FMT_YUV444P, PATTERN_ZERO },
        { 18, 176, VMAF_PIX_FMT_YUV420P, PATTERN_ZERO },
        { 33, 176, VMAF_PIX_FMT_YUV444P, PATTERN_FLAT },
        { 33, 176, VMAF_PIX_FMT_YUV444P, PATTERN_RIPPLE },
        { 34, 176, VMAF_PIX_FMT_YUV420P, PATTERN_FLAT },
        { 34, 176, VMAF_PIX_FMT_YUV420P, PATTERN_RIPPLE },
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

    mu_run_test(test_zero_cube_shift_positive);
    mu_run_test(test_zero_cube_shift_boundary);
    return NULL;
}
