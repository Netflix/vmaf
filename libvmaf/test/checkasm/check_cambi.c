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

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <checkasm/checkasm.h>
#include <checkasm/test.h>
#include <checkasm/utils.h>

#include "config.h"
#include "cpu.h"
#include "mem.h"
#include "picture.h"
#include "feature/cambi.h"

#if ARCH_X86
#include "feature/x86/cambi_avx2.h"
#endif

typedef void (*calculate_c_values_fn)(VmafPicture *, const VmafPicture *, const CambiCValueParams *, int, int,
                         const CambiMaskArgs *, CambiKernelOut *);
typedef void (*high_res_speedup_scale0_fn)(const CambiMaskArgs *, VmafPicture *, VmafPicture *, VmafPicture *,
                                           int, int, unsigned, unsigned);

static calculate_c_values_fn get_calculate_c_values(unsigned cpu_flags)
{
    calculate_c_values_fn fn = calculate_c_values;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = calculate_c_values_avx2;
#else
    (void) cpu_flags;
#endif
    return fn;
}

static high_res_speedup_scale0_fn get_high_res_speedup_scale0(unsigned cpu_flags)
{
    high_res_speedup_scale0_fn fn = high_res_speedup_scale0;
#if ARCH_X86
    if (cpu_flags & VMAF_X86_CPU_FLAG_AVX2)
        fn = high_res_speedup_scale0_avx2;
#else
    (void) cpu_flags;
#endif
    return fn;
}

static void fill_source(VmafPicture *src, const uint16_t *v10, unsigned w, unsigned h)
{
    const int bpc = src->bpc;
    for (unsigned r = 0; r < h; r++)
        for (unsigned c = 0; c < w; c++) {
            const uint16_t v = v10[r * w + c];
            if (bpc == 8)
                ((uint8_t *) src->data[0])[r * src->stride[0] + c] = (uint8_t) (v >> 2);
            else
                ((uint16_t *) src->data[0])[r * (src->stride[0] / 2) + c] = (uint16_t) (bpc >= 10 ?
                    (v << (bpc - 10)) | (bpc > 10 ? checkasm_rand_uint32() & ((1u << (bpc - 10)) - 1) : 0) : v);
        }
}

static void alloc_pic(VmafPicture *pic, unsigned w, unsigned h)
{
    if (vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV400P, 10, w, h)) {
        fprintf(stderr, "picture allocation failed\n");
        exit(1);
    }
    memset(pic->data[0], 0xAB, (size_t) pic->stride[0] * h);
}

static void check_pic(const VmafPicture *expected, const VmafPicture *got, unsigned w, unsigned rows,
                      const char *what, unsigned width, unsigned height, int mode)
{
    const uint16_t *e = expected->data[0], *g = got->data[0];
    const ptrdiff_t es = expected->stride[0] / sizeof(uint16_t), gs = got->stride[0] / sizeof(uint16_t);
    for (unsigned r = 0; r < rows; r++)
        for (unsigned c = 0; c < w; c++)
            if (e[r * es + c] != g[r * gs + c] && checkasm_fail())
                fprintf(stderr, "%ux%u mode %d %s (%u,%u): expected %u, got %u\n",
                        width, height, mode, what, r, c, e[r * es + c], g[r * gs + c]);
}

typedef struct Run {
    VmafPicture pic, mask, out_img, out_mask;
    uint32_t *dp;
    uint16_t *src_buffer, *hist, *fbuf;
    CambiCList list;
    uint16_t source_max;
} Run;

static void run_alloc(Run *r, unsigned w, unsigned h, unsigned pic_rows, unsigned mask_rows,
                      unsigned out_w, unsigned out_h, uint16_t v_band_size)
{
    alloc_pic(&r->pic, w, pic_rows);
    alloc_pic(&r->mask, w, mask_rows);
    alloc_pic(&r->out_img, out_w, out_h);
    alloc_pic(&r->out_mask, out_w, out_h);
    r->dp = malloc((size_t) (w + 2 * MASK_FILTER_SIZE) * (MASK_FILTER_SIZE + 2) * sizeof(uint32_t));
    r->src_buffer = malloc(CAMBI_SOURCE_BUFFER_ROWS * (size_t) ((w + 31) & ~31) * sizeof(uint16_t));
    r->hist = malloc((size_t) w * (v_band_size + 1) * sizeof(uint16_t));
    r->fbuf = malloc(3 * (size_t) w * sizeof(uint16_t));
    r->list.idx = malloc((w * h + 8) * sizeof(uint32_t));
    r->list.val = malloc((w * h + 8) * sizeof(float));
    r->list.count = 0;
    r->source_max = 0;
}

static void run_free(Run *r)
{
    vmaf_picture_unref(&r->pic);
    vmaf_picture_unref(&r->mask);
    vmaf_picture_unref(&r->out_img);
    vmaf_picture_unref(&r->out_mask);
    free(r->dp);
    free(r->src_buffer);
    free(r->hist);
    free(r->fbuf);
    free(r->list.idx);
    free(r->list.val);
}

static void check_calculate_c_values(void)
{
    checkasm_declare(void, VmafPicture *, const VmafPicture *, const CambiCValueParams *, int, int,
                      const CambiMaskArgs *, CambiKernelOut *);

    if (!checkasm_check_func(get_calculate_c_values(checkasm_get_cpu_flags()),
                              "calculate_c_values"))
        return;

    const uint16_t num_diffs = 4;
    uint16_t *diffs_to_consider = NULL;
    int *diff_weights = NULL, *all_diffs = NULL;
    if (init_contrast_arrays(num_diffs, &diffs_to_consider, &diff_weights,
                             &all_diffs))
        return;

    VmafLumaRange luma_range;
    VmafEOTF eotf;
    vmaf_luminance_init_luma_range(&luma_range, 10, VMAF_PIXEL_RANGE_LIMITED);
    vmaf_luminance_init_eotf(&eotf, "bt1886");

    uint16_t tvi_variants[3][4];
    uint16_t vlt_variants[3];
    uint16_t base_variants[3], size_variants[3];
    for (int d = 0; d < num_diffs; d++) {
        tvi_variants[0][d] = (uint16_t) (get_tvi_for_diff(diffs_to_consider[d], 0.019, 10, luma_range,
                                                          eotf) + num_diffs);
        tvi_variants[1][d] = tvi_variants[0][d];
        tvi_variants[2][d] = (uint16_t) (70 + d);
    }
    vlt_variants[0] = vlt_variants[2] = (uint16_t) get_vlt_luma(0.0, luma_range, eotf);
    vlt_variants[1] = 72;
    for (int v = 0; v < 3; v++) {
        const int v_lo_signed = (int) vlt_variants[v] - 3 * (int) num_diffs + 1;
        base_variants[v] = v_lo_signed > 0 ? (uint16_t) v_lo_signed : 0;
        size_variants[v] = tvi_variants[v][num_diffs - 1] + 1 - base_variants[v];
    }
    const uint16_t v_band_size = size_variants[0];

    static const struct { unsigned w, h; uint16_t window; } cfgs[] = {
        { 32, 32, 15 }, { 64, 48, 15 }, { 173, 65, 15 }, { 40, 16, 15 },
        { 40, 17, 15 }, { 97, 70, 33 }, { 130, 37, 5 }, { 61, 4, 3 },
        { 8, 20, 5 },
        { 200, 40, 15 }, { 131, 50, 9 }, { 257, 33, 15 }, { 1920, 72, 15 },
    };
    const uint32_t mask_index = 14;

    for (int mode = 0; mode < 3; mode++) {
    const int src_mode = mode == 2;
    const int with_dec = mode >= 1;
    for (size_t i = 0; i < sizeof(cfgs) / sizeof(*cfgs); i++) {
        const unsigned w = cfgs[i].w, h = cfgs[i].h;
        const uint16_t window_size = cfgs[i].window;
        const unsigned out_w = (w + 1) >> 1, out_h = (h + 1) >> 1;

        unsigned ring_rows = 1;
        while (ring_rows < (unsigned) window_size + 8) ring_rows <<= 1;

        Run c, a;
        run_alloc(&c, w, h, src_mode ? ring_rows : h, src_mode ? ring_rows : h, out_w, out_h, v_band_size);
        run_alloc(&a, w, h, src_mode ? ring_rows : h, src_mode ? ring_rows : h, out_w, out_h, v_band_size);

        uint16_t *v10 = malloc((size_t) w * h * sizeof(uint16_t));
        for (unsigned r = 0; r < h; r++)
            for (unsigned x = 0; x < w; x++) {
                uint16_t v = (uint16_t) (64 + ((r / 3 + x / 4) % 5));
                if (checkasm_rand_uint32() % 10 == 0)
                    v = (uint16_t) (64 + checkasm_rand_uint32() % 6);
                v10[r * w + x] = v;
            }

        VmafPicture src_pic = { 0 };
        const int src_bpc = (int[]){ 8, 10, 12, 16 }[i & 3];
        const int src_dither = (i >> 2) & 1;
        if (src_mode) {
            if (vmaf_picture_alloc(&src_pic, VMAF_PIX_FMT_YUV400P, src_bpc, w, h)) exit(1);
            fill_source(&src_pic, v10, w, h);
        } else {
            const ptrdiff_t stride = c.pic.stride[0] / sizeof(uint16_t);
            for (unsigned r = 0; r < h; r++)
                for (unsigned x = 0; x < w; x++) {
                    ((uint16_t *) c.pic.data[0])[r * stride + x] = v10[r * w + x];
                    ((uint16_t *) c.mask.data[0])[r * stride + x] = (i & 1) ?
                        (uint16_t) (checkasm_rand_uint32() % 100 < 4) :
                        (uint16_t) ((checkasm_rand_uint32() & 3) != 0);
                }
            memcpy(a.pic.data[0], c.pic.data[0], (size_t) c.pic.stride[0] * h);
            memcpy(a.mask.data[0], c.mask.data[0], (size_t) c.mask.stride[0] * h);
        }

        const int variant = (int) ((i + mode) % 3);
        const CambiCValueParams params = {
            .window_size = window_size, .num_diffs = num_diffs, .vlt_luma = vlt_variants[variant],
            .v_band_base = base_variants[variant], .v_band_size = size_variants[variant],
            .tvi_for_diff = tvi_variants[variant], .diff_weights = diff_weights, .all_diffs = all_diffs,
            .reciprocal_lut = reciprocal_lut,
        };
        Run *runs[2] = { &c, &a };
        CambiCValueParams prm[2];
        CambiMaskArgs mask_args[2];
        CambiDecimateOut dec_out[2];
        CambiKernelOut kernel_out[2];
        for (int k = 0; k < 2; k++) {
            prm[k] = params;
            prm[k].histograms = runs[k]->hist;
            prm[k].filter_mode_buffer = runs[k]->fbuf;
            mask_args[k] = (CambiMaskArgs) {
                .dp = runs[k]->dp, .mask_index = mask_index,
                .source = src_mode ? &src_pic : NULL, .source_dither = src_dither,
                .source_buffer = runs[k]->src_buffer, .source_max = &runs[k]->source_max,
            };
            dec_out[k] = (CambiDecimateOut) {
                .image = &runs[k]->out_img, .mask = &runs[k]->out_mask, .width = out_w, .height = out_h,
            };
            kernel_out[k] = (CambiKernelOut) { .decimate = with_dec ? &dec_out[k] : NULL, .list = &runs[k]->list };
        }

        checkasm_call_ref(&c.pic, &c.mask, &prm[0], (int) w, (int) h, src_mode ? &mask_args[0] : NULL, &kernel_out[0]);
        checkasm_call_new(&a.pic, &a.mask, &prm[1], (int) w, (int) h, src_mode ? &mask_args[1] : NULL, &kernel_out[1]);
        if (src_mode && w == 1920)
            checkasm_bench_new(&a.pic, &a.mask, &prm[1], (int) w, (int) h, &mask_args[1],
                               (a.list.count = 0, &kernel_out[1]));

        if (c.list.count != a.list.count && checkasm_fail())
            fprintf(stderr, "%ux%u mode %d window %u: %u c-values expected, got %u\n", w, h, mode,
                    window_size, c.list.count, a.list.count);
        for (uint32_t k = 0; k < c.list.count && k < a.list.count; k++) {
            if ((c.list.idx[k] != a.list.idx[k] || c.list.val[k] != a.list.val[k]) && checkasm_fail())
                fprintf(stderr, "%ux%u mode %d window %u c-value %u: expected (%u, %f), got (%u, %f)\n",
                        w, h, mode, window_size, k, c.list.idx[k], c.list.val[k], a.list.idx[k], a.list.val[k]);
        }
        if (src_mode && src_bpc != 8 && c.source_max != a.source_max && checkasm_fail())
            fprintf(stderr, "%ux%u mode %d source_max: expected %u, got %u\n",
                    w, h, mode, c.source_max, a.source_max);

        check_pic(&c.pic, &a.pic, w, src_mode ? ring_rows : h, "picture", w, h, mode);
        check_pic(&c.mask, &a.mask, w, src_mode ? ring_rows : h, "mask", w, h, mode);
        if (with_dec) {
            check_pic(&c.out_img, &a.out_img, out_w, out_h, "next picture", w, h, mode);
            check_pic(&c.out_mask, &a.out_mask, out_w, out_h, "next mask", w, h, mode);
        }

        if (src_mode) vmaf_picture_unref(&src_pic);
        free(v10);
        run_free(&c);
        run_free(&a);
    }
    }

    aligned_free(diffs_to_consider);
    aligned_free(diff_weights);
    aligned_free(all_diffs);
}

static void check_high_res_speedup_scale0(void)
{
    checkasm_declare(void, const CambiMaskArgs *, VmafPicture *, VmafPicture *, VmafPicture *,
                      int, int, unsigned, unsigned);

    if (!checkasm_check_func(get_high_res_speedup_scale0(checkasm_get_cpu_flags()), "high_res_speedup_scale0"))
        return;

    static const struct { unsigned w, h; } cfgs[] = {
        { 32, 32 }, { 33, 35 }, { 64, 48 }, { 173, 65 }, { 97, 70 }, { 130, 37 },
        { 257, 33 }, { 40, 17 }, { 200, 40 }, { 61, 5 }, { 8, 20 }, { 121, 63 }, { 1920, 72 },
    };
    const uint32_t mask_index = 14;

    for (size_t i = 0; i < sizeof(cfgs) / sizeof(*cfgs); i++) {
    for (int rep = 0; rep < 2; rep++) {
        const unsigned w = cfgs[i].w, h = cfgs[i].h;
        const unsigned ow = (w + 1) >> 1, oh = (h + 1) >> 1;
        const int src_bpc = (int[]){ 8, 10, 12, 16 }[(i + rep) & 3];
        const int dither = rep;

        VmafPicture src;
        if (vmaf_picture_alloc(&src, VMAF_PIX_FMT_YUV400P, src_bpc, w, h)) exit(1);

        uint16_t *v10 = malloc((size_t) w * h * sizeof(uint16_t));
        for (unsigned r = 0; r < h; r++)
            for (unsigned x = 0; x < w; x++) {
                uint16_t v = (uint16_t) (64 + ((r / 6 + x / 9) % 4) * 3);
                if (checkasm_rand_uint32() % 100 < 8)
                    v = (uint16_t) (64 + checkasm_rand_uint32() % 6);
                v10[r * w + x] = v;
            }
        fill_source(&src, v10, w, h);

        Run c, a;
        run_alloc(&c, w, h, 1, 1, ow, oh, 1);
        run_alloc(&a, w, h, 1, 1, ow, oh, 1);
        const CambiMaskArgs args_c = {
            .dp = c.dp, .mask_index = mask_index, .source = &src, .source_dither = dither,
            .source_buffer = c.src_buffer, .source_max = &c.source_max,
        };
        const CambiMaskArgs args_a = {
            .dp = a.dp, .mask_index = mask_index, .source = &src, .source_dither = dither,
            .source_buffer = a.src_buffer, .source_max = &a.source_max,
        };
        checkasm_call_ref(&args_c, &c.mask, &c.out_img, &c.out_mask, (int) w, (int) h, ow, oh);
        checkasm_call_new(&args_a, &a.mask, &a.out_img, &a.out_mask, (int) w, (int) h, ow, oh);
        if (w == 1920)
            checkasm_bench_new(&args_a, &a.mask, &a.out_img, &a.out_mask, (int) w, (int) h, ow, oh);

        check_pic(&c.out_img, &a.out_img, ow, oh, "image", w, h, dither);
        check_pic(&c.out_mask, &a.out_mask, ow, oh, "mask", w, h, dither);
        if (src_bpc != 8 && c.source_max != a.source_max && checkasm_fail())
            fprintf(stderr, "%ux%u bpc %d source_max: expected %u, got %u\n",
                    w, h, src_bpc, c.source_max, a.source_max);

        free(v10);
        vmaf_picture_unref(&src);
        run_free(&c);
        run_free(&a);
    }
    }
}

void checkasm_check_cambi(void)
{
    check_calculate_c_values();
    checkasm_report("calculate_c_values");

    check_high_res_speedup_scale0();
    checkasm_report("high_res_speedup_scale0");
}
