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

/*
 * Verify that adm_cuda rounds the contrast-masking row sum once per row with
 * shift_inner_accum, matching scalar CPU adm across scale 0 and scales 1 to 3.
 * Skips when no CUDA device is available.
 */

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
#define NUM_SCORES 8
#define TOLERANCE 1e-9

enum content_kind {
    CONTENT_RANDOM = 0,
    CONTENT_STRUCTURED = 1,
};

enum low_energy_kind {
    LOW_ENERGY_ZERO = 0,
    LOW_ENERGY_RIPPLE = 1,
};

enum score_index {
    SCORE_SCALE0 = 0,
    SCORE_SCALE1 = 1,
    SCORE_SCALE2 = 2,
    SCORE_SCALE3 = 3,
    SCORE_NUM_SCALE0 = 4,
    SCORE_NUM_SCALE1 = 5,
    SCORE_NUM_SCALE2 = 6,
    SCORE_NUM_SCALE3 = 7,
};

static const char *const score_name[NUM_SCORES] = {
    "integer_adm_scale0",
    "integer_adm_scale1",
    "integer_adm_scale2",
    "integer_adm_scale3",
    "integer_adm_num_scale0",
    "integer_adm_num_scale1",
    "integer_adm_num_scale2",
    "integer_adm_num_scale3",
};

struct sparse_pair_spec {
    unsigned w, h;
    unsigned bpc;
    unsigned n_rows;
    unsigned rows[6];
    unsigned cols[2];
    int ref_delta;
    unsigned dist_x_off;
    int dist_delta;
    enum score_index scale_idx;
    enum score_index num_idx;
};

static uint64_t rng_state;

static uint32_t rng_next(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 33);
}

static int clip_sample(int v, int max_val)
{
    return v < 0 ? 0 : (v > max_val ? max_val : v);
}

static void fill_reference(int *ref, unsigned w, unsigned h, int mx,
                           enum content_kind content)
{
    for (unsigned y = 0; y < h; y++) {
        for (unsigned x = 0; x < w; x++) {
            int v;
            if (content == CONTENT_RANDOM) {
                v = (int)(rng_next() % (unsigned)(mx + 1));
            } else {
                const int rx = (int)(x * (unsigned)mx / (w > 1 ? w - 1 : 1));
                const int ry = (int)(y * (unsigned)mx / (h > 1 ? h - 1 : 1));
                const int ramp = (rx + ry) / 2;
                const int check = (((x / 3) + (y / 3)) & 1) ? mx / 8 : 0;
                v = ramp / 2 + check + (int)(rng_next() % (unsigned)(mx / 32 + 1));
                if (x > w / 2 && y > h / 3)
                    v = mx - v;
            }
            ref[y * w + x] = clip_sample(v, mx);
        }
    }
}

static void fill_distorted(const int *ref, int *dis, unsigned w, unsigned h,
                           int mx, enum content_kind content)
{
    for (unsigned y = 0; y < h; y++) {
        for (unsigned x = 0; x < w; x++) {
            int v;
            if (content == CONTENT_RANDOM) {
                v = ref[y * w + x] +
                    (int)(rng_next() % (unsigned)(mx / 4 + 1)) - mx / 8;
            } else {
                int sum = 0;
                int n = 0;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        const int yy = (int)y + dy;
                        const int xx = (int)x + dx;
                        if (yy < 0 || xx < 0 || yy >= (int)h || xx >= (int)w)
                            continue;
                        sum += ref[(unsigned)yy * w + (unsigned)xx];
                        n++;
                    }
                }
                v = sum / n + (int)(rng_next() % (unsigned)(mx / 64 + 1));
            }
            dis[y * w + x] = clip_sample(v, mx);
        }
    }
}

static void store_plane(VmafPicture *pic, unsigned plane, const int *src)
{
    const unsigned w = pic->w[plane];
    const unsigned h = pic->h[plane];
    for (unsigned y = 0; y < h; y++) {
        uint8_t *row = (uint8_t *)pic->data[plane] + (size_t)y * (size_t)pic->stride[plane];
        for (unsigned x = 0; x < w; x++) {
            if (pic->bpc == 8)
                row[x] = (uint8_t)src[y * w + x];
            else
                ((uint16_t *)row)[x] = (uint16_t)src[y * w + x];
        }
    }
}

static int make_pictures(VmafPicture *ref, VmafPicture *dis, unsigned w,
                         unsigned h, unsigned bpc, enum content_kind content)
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
        const size_t n = (size_t)ref->w[p] * (size_t)ref->h[p];
        int *r = malloc(n * sizeof(*r));
        int *d = malloc(n * sizeof(*d));
        if (!r || !d) {
            free(r);
            free(d);
            vmaf_picture_unref(ref);
            vmaf_picture_unref(dis);
            return -1;
        }
        fill_reference(r, ref->w[p], ref->h[p], mx, content);
        fill_distorted(r, d, ref->w[p], ref->h[p], mx, content);
        store_plane(ref, p, r);
        store_plane(dis, p, d);
        free(r);
        free(d);
    }
    return 0;
}

static int make_low_energy_pictures(VmafPicture *ref, VmafPicture *dis,
                                    unsigned w, unsigned h, unsigned bpc,
                                    enum low_energy_kind kind)
{
    int err = vmaf_picture_alloc(ref, VMAF_PIX_FMT_YUV420P, bpc, w, h);
    if (err)
        return err;
    err = vmaf_picture_alloc(dis, VMAF_PIX_FMT_YUV420P, bpc, w, h);
    if (err) {
        vmaf_picture_unref(ref);
        return err;
    }

    const int mid = 1 << (bpc - 1);
    const int shift = (int)bpc - 8;
    for (unsigned p = 0; p < 3; p++) {
        for (unsigned r = 0; r < ref->h[p]; r++) {
            uint8_t *r_row =
                (uint8_t *)ref->data[p] + (size_t)r * (size_t)ref->stride[p];
            uint8_t *d_row =
                (uint8_t *)dis->data[p] + (size_t)r * (size_t)dis->stride[p];
            for (unsigned c = 0; c < ref->w[p]; c++) {
                int val = mid;
                if (p == 0) {
                    if (kind == LOW_ENERGY_ZERO) {
                        val = 0;
                    } else {
                        const int d = (int)((c * 7u + r * 13u) % 7u) - 3;
                        val = (128 + d) << shift;
                    }
                }
                if (bpc == 8) {
                    r_row[c] = (uint8_t)val;
                    d_row[c] = (uint8_t)val;
                } else {
                    ((uint16_t *)r_row)[c] = (uint16_t)val;
                    ((uint16_t *)d_row)[c] = (uint16_t)val;
                }
            }
        }
    }
    return 0;
}

static int make_sparse_pictures(VmafPicture *ref, VmafPicture *dis,
                                const struct sparse_pair_spec *spec)
{
    const unsigned bpc = spec->bpc ? spec->bpc : 8;
    const int mid = 1 << (bpc - 1);
    const int shift = (int)bpc - 8;
    int err = vmaf_picture_alloc(ref, VMAF_PIX_FMT_YUV420P, bpc,
                                 spec->w, spec->h);
    if (err)
        return err;
    err = vmaf_picture_alloc(dis, VMAF_PIX_FMT_YUV420P, bpc,
                             spec->w, spec->h);
    if (err) {
        vmaf_picture_unref(ref);
        return err;
    }

    for (unsigned p = 0; p < 3; p++) {
        for (unsigned y = 0; y < ref->h[p]; y++) {
            uint8_t *r_row =
                (uint8_t *)ref->data[p] + (size_t)y * (size_t)ref->stride[p];
            uint8_t *d_row =
                (uint8_t *)dis->data[p] + (size_t)y * (size_t)dis->stride[p];
            if (bpc == 8) {
                memset(r_row, 128, ref->w[p]);
                memset(d_row, 128, dis->w[p]);
            } else {
                for (unsigned x = 0; x < ref->w[p]; x++) {
                    ((uint16_t *)r_row)[x] = (uint16_t)mid;
                    ((uint16_t *)d_row)[x] = (uint16_t)mid;
                }
            }
        }
    }

    for (unsigned ri = 0; ri < spec->n_rows; ri++) {
        const unsigned y = spec->rows[ri];
        uint8_t *r_row =
            (uint8_t *)ref->data[0] + (size_t)y * (size_t)ref->stride[0];
        uint8_t *d_row =
            (uint8_t *)dis->data[0] + (size_t)y * (size_t)dis->stride[0];
        for (unsigned ci = 0; ci < 2; ci++) {
            const unsigned x = spec->cols[ci];
            const int rv = (128 + spec->ref_delta) << shift;
            const int dv = (128 + spec->dist_delta) << shift;
            if (bpc == 8) {
                r_row[x] = (uint8_t)rv;
                d_row[x] = (uint8_t)rv;
                d_row[x + spec->dist_x_off] = (uint8_t)dv;
            } else {
                ((uint16_t *)r_row)[x] = (uint16_t)rv;
                ((uint16_t *)d_row)[x] = (uint16_t)rv;
                ((uint16_t *)d_row)[x + spec->dist_x_off] = (uint16_t)dv;
            }
        }
    }
    return 0;
}

static int init_adm_context(VmafContext **out_vmaf, int use_cuda)
{
    VmafConfiguration cfg = { 0 };
    if (!use_cuda)
        cfg.cpumask = ~(uint64_t)0;

    VmafContext *vmaf = NULL;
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

    VmafFeatureDictionary *opts = NULL;
    if (!err)
        err = vmaf_feature_dictionary_set(&opts, "debug", "true");
    if (!err) {
        err = vmaf_use_feature(vmaf, use_cuda ? "adm_cuda" : "adm", opts);
        if (err)
            vmaf_feature_dictionary_free(&opts);
    } else {
        vmaf_feature_dictionary_free(&opts);
    }

    if (err) {
        vmaf_close(vmaf);
        return err;
    }
    *out_vmaf = vmaf;
    return 0;
}

static int run_adm(int use_cuda, unsigned w, unsigned h, unsigned bpc,
                   enum content_kind content, unsigned seed, unsigned frames,
                   double scores[MAX_FRAMES][NUM_SCORES])
{
    VmafContext *vmaf = NULL;
    int err = init_adm_context(&vmaf, use_cuda);
    if (err)
        return err;

    rng_state = (uint64_t)seed * 7919ULL + (uint64_t)w * 131ULL + (uint64_t)h;
    for (unsigned i = 0; !err && i < frames; i++) {
        VmafPicture ref, dis;
        err = make_pictures(&ref, &dis, w, h, bpc, content);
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

static int run_adm_low_energy(int use_cuda, unsigned w, unsigned h,
                              unsigned bpc, enum low_energy_kind kind,
                              double scores[NUM_SCORES])
{
    VmafContext *vmaf = NULL;
    int err = init_adm_context(&vmaf, use_cuda);
    if (err)
        return err;

    VmafPicture ref, dis;
    err = make_low_energy_pictures(&ref, &dis, w, h, bpc, kind);
    if (!err)
        err = vmaf_read_pictures(vmaf, &ref, &dis, 0);
    if (!err)
        err = vmaf_read_pictures(vmaf, NULL, NULL, 0);
    for (unsigned s = 0; !err && s < NUM_SCORES; s++)
        err |= vmaf_feature_score_at_index(vmaf, score_name[s], &scores[s], 0);
    err |= vmaf_close(vmaf);
    return err;
}

static int run_adm_sparse(int use_cuda, const struct sparse_pair_spec *spec,
                          double scores[NUM_SCORES])
{
    VmafContext *vmaf = NULL;
    int err = init_adm_context(&vmaf, use_cuda);
    if (err)
        return err;

    VmafPicture ref, dis;
    err = make_sparse_pictures(&ref, &dis, spec);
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
    VmafContext *vmaf = NULL;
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

static int compare_scale0(unsigned w, unsigned h, unsigned bpc,
                          enum content_kind content, unsigned seed,
                          unsigned frames, double *worst_score,
                          double *worst_num)
{
    double cuda[MAX_FRAMES][NUM_SCORES];
    double cpu[MAX_FRAMES][NUM_SCORES];
    int err = run_adm(1, w, h, bpc, content, seed, frames, cuda);
    err |= run_adm(0, w, h, bpc, content, seed, frames, cpu);
    if (err)
        return err;

    *worst_score = 0.0;
    *worst_num = 0.0;
    for (unsigned i = 0; i < frames; i++) {
        const double ds = fabs(cuda[i][SCORE_SCALE0] - cpu[i][SCORE_SCALE0]);
        const double dn = fabs(cuda[i][SCORE_NUM_SCALE0] -
                               cpu[i][SCORE_NUM_SCALE0]);
        if (!(ds <= *worst_score))
            *worst_score = ds;
        if (!(dn <= *worst_num))
            *worst_num = dn;
    }
    return 0;
}

static char *test_scale_0_small_frames(void)
{
    static const struct {
        unsigned w, h;
    } small_sizes[] = {
        { 29, 29 }, { 30, 30 }, { 32, 32 }, { 33, 33 },
        { 38, 38 }, { 48, 48 }, { 64, 64 },
    };

    for (size_t i = 0; i < sizeof(small_sizes) / sizeof(small_sizes[0]); i++) {
        for (unsigned bpc = 8; bpc <= 10; bpc += 2) {
            for (int c = CONTENT_RANDOM; c <= CONTENT_STRUCTURED; c++) {
                double worst_score = 0.0;
                double worst_num = 0.0;
                const int err = compare_scale0(small_sizes[i].w,
                                               small_sizes[i].h, bpc,
                                               (enum content_kind)c, 1, 2,
                                               &worst_score, &worst_num);
                mu_assert("problem during small-frame CUDA/CPU ADM run", !err);
                if (worst_score > TOLERANCE || worst_num > TOLERANCE) {
                    fprintf(stderr,
                            "%ux%u %u-bit content %d: |scale0|=%g |num0|=%g\n",
                            small_sizes[i].w, small_sizes[i].h, bpc, c,
                            worst_score, worst_num);
                }
                mu_assert("integer_adm_num_scale0 differs from CPU",
                          worst_num <= TOLERANCE);
                mu_assert("integer_adm_scale0 differs from CPU",
                          worst_score <= TOLERANCE);
            }
        }
    }
    return NULL;
}

static char *test_scale_0_tile_and_block_edges(void)
{
    /*
     * Frame widths 32/33 and 128/129; scale-0 warp-tile width edges
     * buffer_stride = 32/33 (w = 76/78) and reduction CTA width edges
     * buffer_stride = 128/129 (w = 316/318); thread-tile height edges
     * buffer_h = 16/17 (h = 36/38), CTA height edges buffer_h = 32/33
     * (h = 76/78), and scale-1 height edges buffer_h = 8/9 (32x32, 32x36).
     */
    static const struct {
        unsigned w, h;
    } edge_sizes[] = {
        { 32, 36 },  { 33, 36 },  { 32, 38 },  { 33, 38 },
        { 128, 36 }, { 129, 36 }, { 128, 38 }, { 129, 38 },
        { 76, 36 },  { 78, 36 },  { 76, 38 },  { 78, 38 },
        { 76, 76 },  { 78, 78 },  { 316, 36 }, { 318, 38 },
    };

    for (size_t i = 0; i < sizeof(edge_sizes) / sizeof(edge_sizes[0]); i++) {
        for (int c = CONTENT_RANDOM; c <= CONTENT_STRUCTURED; c++) {
            double worst_score = 0.0;
            double worst_num = 0.0;
            const int err = compare_scale0(edge_sizes[i].w, edge_sizes[i].h, 8,
                                           (enum content_kind)c, 2, 2,
                                           &worst_score, &worst_num);
            mu_assert("problem during edge-size CUDA/CPU ADM run", !err);
            if (worst_score > TOLERANCE || worst_num > TOLERANCE) {
                fprintf(stderr,
                        "edge %ux%u content %d: |scale0|=%g |num0|=%g\n",
                        edge_sizes[i].w, edge_sizes[i].h, c, worst_score,
                        worst_num);
            }
            mu_assert("edge integer_adm_num_scale0 differs from CPU",
                      worst_num <= TOLERANCE);
            mu_assert("edge integer_adm_scale0 differs from CPU",
                      worst_score <= TOLERANCE);
        }
    }
    return NULL;
}

static char *test_scale_0_low_energy(void)
{
    /*
     * Low-energy reference == distorted frames with non-multiple-of-8 scale-0
     * band height (buffer_h = 15 on h = 33) and w >= 34 (shift_cub >= 1), plus
     * two-warp sparse rows at scale 0 (buffer_h = 64, buffer_stride = 66 > 32)
     * where per-tile and per-warp rounding diverge from per-row rounding.
     */
    static const struct {
        unsigned w, h;
    } low_sizes[] = {
        { 64, 33 },
        { 80, 33 },
    };

    for (size_t i = 0; i < sizeof(low_sizes) / sizeof(low_sizes[0]); i++) {
        for (unsigned bpc = 8; bpc <= 10; bpc += 2) {
            for (int k = LOW_ENERGY_ZERO; k <= LOW_ENERGY_RIPPLE; k++) {
                double cuda[NUM_SCORES];
                double cpu[NUM_SCORES];
                int err = run_adm_low_energy(1, low_sizes[i].w, low_sizes[i].h,
                                             bpc, (enum low_energy_kind)k,
                                             cuda);
                err |= run_adm_low_energy(0, low_sizes[i].w, low_sizes[i].h,
                                          bpc, (enum low_energy_kind)k, cpu);
                mu_assert("problem during low-energy CUDA/CPU ADM run", !err);

                const double ds = fabs(cuda[SCORE_SCALE0] - cpu[SCORE_SCALE0]);
                const double dn = fabs(cuda[SCORE_NUM_SCALE0] -
                                       cpu[SCORE_NUM_SCALE0]);
                if (ds > TOLERANCE || dn > TOLERANCE) {
                    fprintf(stderr,
                            "low-energy %ux%u %u-bit kind %d: |scale0|=%g |num0|=%g\n",
                            low_sizes[i].w, low_sizes[i].h, bpc, k, ds, dn);
                }
                mu_assert("low-energy integer_adm_num_scale0 differs from CPU",
                          dn <= TOLERANCE);
                mu_assert("low-energy integer_adm_scale0 differs from CPU",
                          ds <= TOLERANCE);
            }
        }
    }

    for (unsigned bpc = 8; bpc <= 10; bpc += 2) {
        const struct sparse_pair_spec spec = {
            .w = 160, .h = 156, .bpc = bpc,
            .n_rows = 6, .rows = { 20, 36, 52, 68, 84, 100 },
            .cols = { 24, 92 },
            .ref_delta = 2, .dist_x_off = 2, .dist_delta = 7,
            .scale_idx = SCORE_SCALE0, .num_idx = SCORE_NUM_SCALE0,
        };
        double cuda[NUM_SCORES];
        double cpu[NUM_SCORES];
        int err = run_adm_sparse(1, &spec, cuda);
        err |= run_adm_sparse(0, &spec, cpu);
        mu_assert("problem during scale-0 sparse CUDA/CPU ADM run", !err);

        const double ds = fabs(cuda[SCORE_SCALE0] - cpu[SCORE_SCALE0]);
        const double dn = fabs(cuda[SCORE_NUM_SCALE0] - cpu[SCORE_NUM_SCALE0]);
        if (ds > TOLERANCE || dn > TOLERANCE) {
            fprintf(stderr,
                    "scale 0 sparse %ux%u %u-bit: |scale0|=%g |num0|=%g\n",
                    spec.w, spec.h, bpc, ds, dn);
        }
        mu_assert("scale-0 sparse integer_adm_num_scale0 differs from CPU",
                  dn <= TOLERANCE);
        mu_assert("scale-0 sparse integer_adm_scale0 differs from CPU",
                  ds <= TOLERANCE);
    }

    return NULL;
}

static char *test_scales_1_to_3_row_rounding(void)
{
    /*
     * Multi-warp rows where partial-row rounding (128-column groups or
     * 32-column warps) has half-unit carries across warps, exposing per-warp
     * rounding in scales 1 to 3.
     */
    static const struct sparse_pair_spec specs[] = {
        {
            .w = 640, .h = 40,
            .n_rows = 6, .rows = { 8, 12, 16, 20, 24, 28 },
            .cols = { 160, 576 },
            .ref_delta = 2, .dist_x_off = 4, .dist_delta = 10,
            .scale_idx = SCORE_SCALE1, .num_idx = SCORE_NUM_SCALE1,
        },
        {
            .w = 1280, .h = 40,
            .n_rows = 3, .rows = { 8, 16, 24 },
            .cols = { 320, 1152 },
            .ref_delta = 2, .dist_x_off = 8, .dist_delta = 17,
            .scale_idx = SCORE_SCALE2, .num_idx = SCORE_NUM_SCALE2,
        },
        {
            .w = 2560, .h = 64,
            .n_rows = 2, .rows = { 16, 32 },
            .cols = { 640, 2304 },
            .ref_delta = 4, .dist_x_off = 16, .dist_delta = 17,
            .scale_idx = SCORE_SCALE3, .num_idx = SCORE_NUM_SCALE3,
        },
        {
            .w = 832, .h = 40,
            .n_rows = 3, .rows = { 8, 16, 24 },
            .cols = { 120, 728 },
            .ref_delta = 11, .dist_x_off = 4, .dist_delta = 40,
            .scale_idx = SCORE_SCALE1, .num_idx = SCORE_NUM_SCALE1,
        },
    };

    for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); i++) {
        double cuda[NUM_SCORES];
        double cpu[NUM_SCORES];
        int err = run_adm_sparse(1, &specs[i], cuda);
        err |= run_adm_sparse(0, &specs[i], cpu);
        mu_assert("problem during scale 1..3 CUDA/CPU ADM run", !err);

        const double ds = fabs(cuda[specs[i].scale_idx] -
                               cpu[specs[i].scale_idx]);
        const double dn = fabs(cuda[specs[i].num_idx] -
                               cpu[specs[i].num_idx]);
        if (ds > TOLERANCE || dn > TOLERANCE) {
            fprintf(stderr, "scale %u (%ux%u): |scale|=%g |num|=%g\n",
                    (unsigned)specs[i].scale_idx, specs[i].w, specs[i].h,
                    ds, dn);
        }
        mu_assert("integer_adm_num_scale1..3 differs from CPU",
                  dn <= TOLERANCE);
        mu_assert("integer_adm_scale1..3 differs from CPU",
                  ds <= TOLERANCE);
    }
    return NULL;
}

char *run_tests(void)
{
    if (!have_cuda_device()) {
        fprintf(stderr, "no CUDA device: skipped\n");
        return NULL;
    }
    mu_run_test(test_scale_0_small_frames);
    mu_run_test(test_scale_0_tile_and_block_edges);
    mu_run_test(test_scale_0_low_energy);
    mu_run_test(test_scales_1_to_3_row_rounding);
    return NULL;
}
