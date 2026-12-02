/**
 *
 *  Copyright 2016-2023 Netflix, Inc.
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

/* Compare integer_adm_scale0 of adm_cuda against scalar CPU adm on random
 * 8-bit frames and on 8-bit frames tiled with 4x4 patches whose scale-0 DWT2
 * vectors sit on the float-rounding and float-threshold boundaries of the
 * one-degree angle test in adm_decouple(). Skips when no CUDA device is
 * available. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test.h"

#include "libvmaf/feature.h"
#include "libvmaf/libvmaf.h"
#include "libvmaf/libvmaf_cuda.h"
#include "libvmaf/picture.h"

#define MAX_FRAMES 4
#define NUM_SCORES 5
#define TOLERANCE 1e-9

static const char *const score_name[NUM_SCORES] = {
    "VMAF_integer_feature_adm2_score",
    "integer_adm_scale0",
    "integer_adm_scale1",
    "integer_adm_scale2",
    "integer_adm_scale3",
};

static uint64_t rng_state;

static uint32_t rng_next(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 33);
}

static int clip_sample(int v, int max)
{
    return v < 0 ? 0 : (v > max ? max : v);
}

static void fill_random_reference(int *ref, unsigned w, unsigned h, int mx)
{
    for (unsigned y = 0; y < h; y++) {
        for (unsigned x = 0; x < w; x++) {
            ref[y * w + x] = (int)(rng_next() % (unsigned)(mx + 1));
        }
    }
}

static void fill_random_distorted(const int *ref, int *dis, unsigned w,
                                  unsigned h, int mx)
{
    for (unsigned y = 0; y < h; y++) {
        for (unsigned x = 0; x < w; x++) {
            const int v = ref[y * w + x] +
                          (int)(rng_next() % (unsigned)(mx / 4 + 1)) - mx / 8;
            dis[y * w + x] = clip_sample(v, mx);
        }
    }
}

static void store_plane(VmafPicture *pic, unsigned plane, const int *src)
{
    const unsigned w = pic->w[plane], h = pic->h[plane];
    for (unsigned y = 0; y < h; y++) {
        uint8_t *row = (uint8_t *)pic->data[plane] + y * pic->stride[plane];
        for (unsigned x = 0; x < w; x++) {
            if (pic->bpc == 8)
                row[x] = (uint8_t)src[y * w + x];
            else
                ((uint16_t *)row)[x] = (uint16_t)src[y * w + x];
        }
    }
}

static int make_random_pictures(VmafPicture *ref, VmafPicture *dis, unsigned w,
                                unsigned h, unsigned bpc)
{
    int err = vmaf_picture_alloc(ref, VMAF_PIX_FMT_YUV420P, bpc, w, h);
    if (err)
        return err;
    err = vmaf_picture_alloc(dis, VMAF_PIX_FMT_YUV420P, bpc, w, h);
    if (err) {
        vmaf_picture_unref(ref);
        return err;
    }

    const int mx = (1 << bpc) - 1;
    for (unsigned p = 0; p < 3; p++) {
        const unsigned n = ref->w[p] * ref->h[p];
        int *r = malloc(n * sizeof(*r));
        int *d = malloc(n * sizeof(*d));
        if (!r || !d) {
            free(r);
            free(d);
            vmaf_picture_unref(ref);
            vmaf_picture_unref(dis);
            return -1;
        }
        fill_random_reference(r, ref->w[p], ref->h[p], mx);
        fill_random_distorted(r, d, ref->w[p], ref->h[p], mx);
        store_plane(ref, p, r);
        store_plane(dis, p, d);
        free(r);
        free(d);
    }
    return 0;
}

/* Tile a 4x4 8-bit patch with phase (y + 1) & 3, (x + 1) & 3 so every interior
 * even-row, even-column scale-0 DWT2 tap window [2*i-1..2*i+2] x [2*j-1..2*j+2]
 * evaluates the exact 4x4 patch. */
static int make_patch_pictures(VmafPicture *ref, VmafPicture *dis, unsigned w,
                               unsigned h, const uint8_t ref_patch[4][4],
                               const uint8_t dis_patch[4][4])
{
    int err = vmaf_picture_alloc(ref, VMAF_PIX_FMT_YUV420P, 8, w, h);
    if (err)
        return err;
    err = vmaf_picture_alloc(dis, VMAF_PIX_FMT_YUV420P, 8, w, h);
    if (err) {
        vmaf_picture_unref(ref);
        return err;
    }

    for (unsigned y = 0; y < h; y++) {
        uint8_t *rrow = (uint8_t *)ref->data[0] + y * ref->stride[0];
        uint8_t *drow = (uint8_t *)dis->data[0] + y * dis->stride[0];
        const unsigned py = (y + 1U) & 3U;
        for (unsigned x = 0; x < w; x++) {
            const unsigned px = (x + 1U) & 3U;
            rrow[x] = ref_patch[py][px];
            drow[x] = dis_patch[py][px];
        }
    }
    for (unsigned p = 1; p < 3; p++) {
        memset(ref->data[p], 128, (size_t)ref->stride[p] * ref->h[p]);
        memset(dis->data[p], 128, (size_t)dis->stride[p] * dis->h[p]);
    }
    return 0;
}

static int open_adm_context(VmafContext **vmaf_out, int use_cuda)
{
    VmafConfiguration cfg = { 0 };
    if (!use_cuda)
        cfg.cpumask = ~(uint64_t)0; /* scalar C only */

    VmafContext *vmaf;
    if (vmaf_init(&vmaf, cfg))
        return -1;

    int err = 0;
    if (use_cuda) {
        VmafCudaState *cu_state = NULL;
        VmafCudaConfiguration cu_cfg = { 0 };
        err = vmaf_cuda_state_init(&cu_state, cu_cfg);
        if (!err)
            err = vmaf_cuda_import_state(vmaf, cu_state);
        free(cu_state);
    }
    if (!err)
        err = vmaf_use_feature(vmaf, use_cuda ? "adm_cuda" : "adm", NULL);
    if (err) {
        vmaf_close(vmaf);
        return err;
    }

    *vmaf_out = vmaf;
    return 0;
}

static int run_adm_random(int use_cuda, unsigned w, unsigned h, unsigned bpc,
                          unsigned seed, unsigned frames,
                          double scores[MAX_FRAMES][NUM_SCORES])
{
    VmafContext *vmaf;
    int err = open_adm_context(&vmaf, use_cuda);
    if (err)
        return err;

    rng_state = (uint64_t)seed * 7919ULL + w * 131ULL + h;
    for (unsigned i = 0; !err && i < frames; i++) {
        VmafPicture ref, dis;
        err = make_random_pictures(&ref, &dis, w, h, bpc);
        if (!err)
            err = vmaf_read_pictures(vmaf, &ref, &dis, i);
    }
    if (!err)
        err = vmaf_read_pictures(vmaf, NULL, NULL, 0);
    for (unsigned i = 0; !err && i < frames; i++) {
        for (unsigned s = 0; s < NUM_SCORES; s++)
            err |= vmaf_feature_score_at_index(vmaf, score_name[s],
                                               &scores[i][s], i);
    }
    err |= vmaf_close(vmaf);
    return err;
}

static int run_adm_patch(int use_cuda, unsigned w, unsigned h,
                         const uint8_t ref_patch[4][4],
                         const uint8_t dis_patch[4][4],
                         double scores[NUM_SCORES])
{
    VmafContext *vmaf;
    int err = open_adm_context(&vmaf, use_cuda);
    if (err)
        return err;

    VmafPicture ref, dis;
    err = make_patch_pictures(&ref, &dis, w, h, ref_patch, dis_patch);
    if (!err)
        err = vmaf_read_pictures(vmaf, &ref, &dis, 0);
    if (!err)
        err = vmaf_read_pictures(vmaf, NULL, NULL, 0);
    for (unsigned s = 0; !err && s < NUM_SCORES; s++)
        err |= vmaf_feature_score_at_index(vmaf, score_name[s], &scores[s], 0);
    err |= vmaf_close(vmaf);
    return err;
}

static int have_cuda_device(void)
{
    VmafContext *vmaf;
    VmafConfiguration cfg = { 0 };
    if (vmaf_init(&vmaf, cfg))
        return 0;
    VmafCudaState *cu_state = NULL;
    VmafCudaConfiguration cu_cfg = { 0 };
    const int ok = !vmaf_cuda_state_init(&cu_state, cu_cfg);
    if (ok)
        vmaf_cuda_import_state(vmaf, cu_state);
    free(cu_state);
    vmaf_close(vmaf);
    return ok;
}

static int max_random_difference(unsigned w, unsigned h, unsigned bpc,
                                 unsigned seed, unsigned frames,
                                 unsigned first, unsigned last, double *worst)
{
    double cuda[MAX_FRAMES][NUM_SCORES], cpu[MAX_FRAMES][NUM_SCORES];
    int err = run_adm_random(1, w, h, bpc, seed, frames, cuda);
    err |= run_adm_random(0, w, h, bpc, seed, frames, cpu);
    if (err)
        return err;

    *worst = 0.0;
    for (unsigned i = 0; i < frames; i++) {
        for (unsigned s = first; s <= last; s++) {
            const double d = fabs(cuda[i][s] - cpu[i][s]);
            if (!(d <= *worst))
                *worst = d; /* also records NaN */
        }
    }
    return 0;
}

static const struct {
    unsigned w, h, seed;
} random_cases[] = {
    { 55, 55, 1 },
    { 320, 180, 1 },
    { 320, 180, 2 },
    { 576, 324, 1 },
    { 576, 324, 2 },
};

static char *test_scale_0_decouple_matches_cpu(void)
{
    const size_t n = sizeof(random_cases) / sizeof(random_cases[0]);
    for (size_t i = 0; i < n; i++) {
        double worst;
        const int err = max_random_difference(random_cases[i].w,
                                              random_cases[i].h, 8,
                                              random_cases[i].seed, 4, 1, 1,
                                              &worst);
        mu_assert("problem during the CUDA / CPU comparison", !err);
        if (worst > TOLERANCE) {
            fprintf(stderr, "%ux%u seed %u: |cuda - cpu| = %g\n",
                    random_cases[i].w, random_cases[i].h,
                    random_cases[i].seed, worst);
        }
        mu_assert("integer_adm_scale0 of adm_cuda differs from the CPU",
                  worst <= TOLERANCE);
    }
    return NULL;
}

struct boundary_case {
    const char *name;
    uint8_t ref[4][4];
    uint8_t dis[4][4];
};

static const struct boundary_case boundary_cases[] = {
    /* oh=4794, ov=-6128, od=3680; th=5658, tv=-6978, td=1112:
     * exact integer ratio 0.99969550 > cos_1deg_sq (0.99969542), but
     * (float)69885636 rounds to 69885632.0f so CPU gives 291109178.07 <
     * 291109189.18 (angle_flag = 0). */
    {
        "float_round_down_4794_6128",
        { { 63, 143, 52, 120 }, { 255, 78, 74, 215 },
          { 183, 106, 170, 107 }, { 27, 61, 57, 36 } },
        { { 195, 71, 0, 181 }, { 77, 123, 105, 213 },
          { 82, 219, 131, 21 }, { 0, 141, 204, 98 } },
    },
    /* oh=-52, ov=-8285, od=657; th=-176, tv=-7415, td=2577:
     * exact integer test gives 0, float rounding of ot_dp gives 1. */
    {
        "float_round_up_neg52_neg8285",
        { { 104, 255, 115, 171 }, { 170, 255, 42, 146 },
          { 146, 220, 133, 140 }, { 232, 153, 210, 221 } },
        { { 238, 168, 203, 127 }, { 255, 252, 45, 233 },
          { 167, 67, 141, 133 }, { 35, 27, 163, 236 } },
    },
    /* oh=100, ov=1, od=-3305; th=1748, tv=48, td=-4388:
     * exact tie at the threshold in float (0x1.c78e4p+10f == 0x1.c78e4p+10f),
     * while CPU double evaluation gives 1822.22265625 < 1822.22267468 (0). */
    {
        "float_threshold_tie_below_double",
        { { 72, 90, 206, 0 }, { 193, 228, 109, 170 },
          { 141, 231, 138, 173 }, { 100, 255, 228, 180 } },
        { { 192, 159, 144, 86 }, { 8, 156, 158, 177 },
          { 78, 218, 164, 191 }, { 139, 123, 252, 119 } },
    },
    /* oh=200, ov=10, od=3632; th=1496, tv=101, td=-3301:
     * exact tie at the threshold in float (0x1.4fbee4p+12f == 0x1.4fbee4p+12f),
     * while CPU double evaluation gives 5371.93084359 >= 5371.93076434 (1). */
    {
        "float_threshold_tie_above_double",
        { { 126, 146, 111, 124 }, { 173, 28, 109, 145 },
          { 60, 219, 165, 100 }, { 165, 254, 64, 58 } },
        { { 137, 189, 111, 187 }, { 46, 148, 215, 187 },
          { 137, 101, 7, 82 }, { 9, 68, 83, 171 } },
    },
    /* oh=0, ov=0, od=2539; th=0, tv=0, td=6096:
     * exact 0.0 == 0.0 equality at the >= threshold in both float and double,
     * with overshooting diagonal band so >= vs > changes integer_adm_scale0. */
    {
        "zero_vector_exact_threshold_tie",
        { { 54, 66, 165, 24 }, { 132, 77, 99, 250 },
          { 144, 139, 107, 76 }, { 99, 255, 56, 100 } },
        { { 176, 63, 91, 141 }, { 255, 136, 112, 87 },
          { 32, 154, 212, 153 }, { 21, 170, 23, 104 } },
    },
};

static char *test_scale_0_decouple_boundary_vectors(void)
{
    const size_t n = sizeof(boundary_cases) / sizeof(boundary_cases[0]);
    for (size_t i = 0; i < n; i++) {
        double cuda[NUM_SCORES], cpu[NUM_SCORES];
        int err = run_adm_patch(1, 64, 64, boundary_cases[i].ref,
                                boundary_cases[i].dis, cuda);
        err |= run_adm_patch(0, 64, 64, boundary_cases[i].ref,
                             boundary_cases[i].dis, cpu);
        mu_assert("problem during boundary CUDA / CPU comparison", !err);
        const double d = fabs(cuda[1] - cpu[1]);
        if (!(d <= TOLERANCE)) {
            fprintf(stderr, "boundary %s: cuda=%0.12g cpu=%0.12g |diff|=%g\n",
                    boundary_cases[i].name, cuda[1], cpu[1], d);
        }
        mu_assert("boundary integer_adm_scale0 of adm_cuda differs from CPU",
                  d <= TOLERANCE);
    }
    return NULL;
}

char *run_tests(void)
{
    if (!have_cuda_device()) {
        fprintf(stderr, "no CUDA device: skipped\n");
        exit(77);
    }
    mu_run_test(test_scale_0_decouple_matches_cpu);
    mu_run_test(test_scale_0_decouple_boundary_vectors);
    return NULL;
}
