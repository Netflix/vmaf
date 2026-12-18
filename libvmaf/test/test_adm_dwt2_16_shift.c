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

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "test.h"
#include "feature/integer_adm.h"
#include "feature/x86/adm_avx2.h"
#if TEST_ADM_DWT2_16_AVX512
#include "feature/x86/adm_avx512.h"
#endif

/*
 * The 16-bit DWT packs two int16_t filter taps into each 32-bit lane.
 * This test links its own copy of the kernels, built with
 * -fsanitize=shift -fno-sanitize-recover=shift, so shifting a negative
 * tap left aborts it instead of passing silently.
 */

#define W 64
#define H 32
#define PAD 256

typedef void (*dwt2_16_fn)(const uint16_t *src, const adm_dwt_band_t *dst,
                           AdmBuffer *buf, int w, int h, int src_stride,
                           int dst_stride, int inp_size_bits);

static void *alloc_zeroed(size_t size)
{
    const size_t padded = (size + PAD + 63) & ~(size_t)63;
    void *p = aligned_alloc(64, padded);
    if (p)
        memset(p, 0, padded);
    return p;
}

/* Same indices as dwt2_src_indices_filt(): 2i - 1 .. 2i + 2, mirrored at
 * both edges. */
static void fill_indices(int *ind[4], int n)
{
    const int half = (n + 1) / 2;
    for (int i = 0; i < half; i++) {
        for (int k = 0; k < 4; k++) {
            int idx = 2 * i - 1 + k;
            if (idx < 0)
                idx = -idx;
            if (idx >= n)
                idx = 2 * n - idx - 1;
            ind[k][i] = idx;
        }
    }
}

static char *run_dwt2_16(dwt2_16_fn fn)
{
    const int w_half = (W + 1) / 2;
    const int h_half = (H + 1) / 2;
    AdmBuffer buf;
    memset(&buf, 0, sizeof(buf));
    buf.ind_size_x = ALIGN_CEIL(w_half * sizeof(int32_t));
    buf.ind_size_y = ALIGN_CEIL(h_half * sizeof(int32_t));
    const int dst_stride = (int)(buf.ind_size_x >> 2);
    const size_t band_len = (size_t)dst_stride * h_half;

    uint16_t *src = alloc_zeroed(W * H * sizeof(uint16_t));
    int *ind_mem = alloc_zeroed(4 * (w_half + h_half) * sizeof(int));
    buf.tmp_ref = alloc_zeroed(ALIGN_CEIL(W * sizeof(int32_t)) * 4);
    adm_dwt_band_t dst = {
        .band_a = alloc_zeroed(band_len * sizeof(int16_t)),
        .band_v = alloc_zeroed(band_len * sizeof(int16_t)),
        .band_h = alloc_zeroed(band_len * sizeof(int16_t)),
        .band_d = alloc_zeroed(band_len * sizeof(int16_t)),
    };

    char *msg = NULL;
    if (!src || !ind_mem || !buf.tmp_ref || !dst.band_a || !dst.band_v ||
        !dst.band_h || !dst.band_d) {
        msg = "dwt2_16: allocation failed";
    } else {
        for (int k = 0; k < 4; k++) {
            buf.ind_y[k] = ind_mem + k * h_half;
            buf.ind_x[k] = ind_mem + 4 * h_half + k * w_half;
        }
        fill_indices(buf.ind_y, H);
        fill_indices(buf.ind_x, W);
        for (int i = 0; i < W * H; i++)
            src[i] = (uint16_t)((i * 37 + 11) & 0x3ff);
        for (size_t i = 0; i < band_len; i++)
            dst.band_a[i] = INT16_MIN;

        fn(src, &dst, &buf, W, H, W * (int)sizeof(uint16_t), dst_stride, 10);

        if (dst.band_a[0] == INT16_MIN)
            msg = "dwt2_16: the kernel did not write band_a";
    }

    free(src);
    free(ind_mem);
    free(buf.tmp_ref);
    free(dst.band_a);
    free(dst.band_v);
    free(dst.band_h);
    free(dst.band_d);
    return msg;
}

static char *test_adm_dwt2_16_avx2_shift()
{
    if (!__builtin_cpu_supports("avx2"))
        return NULL;
    return run_dwt2_16(adm_dwt2_16_avx2);
}

#if TEST_ADM_DWT2_16_AVX512
static char *test_adm_dwt2_16_avx512_shift()
{
    if (!__builtin_cpu_supports("avx512f") ||
        !__builtin_cpu_supports("avx512dq") ||
        !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512cd") ||
        !__builtin_cpu_supports("avx512vl"))
        return NULL;
    return run_dwt2_16(adm_dwt2_16_avx512);
}
#endif

char *run_tests()
{
    mu_run_test(test_adm_dwt2_16_avx2_shift);
#if TEST_ADM_DWT2_16_AVX512
    mu_run_test(test_adm_dwt2_16_avx512_shift);
#endif
    return NULL;
}
