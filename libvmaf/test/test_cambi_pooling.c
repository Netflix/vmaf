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

/* Tests for the mostly-zero top-k pooling fast path in cambi.c. */

#include <math.h>

#include "test.h"
#include "ref.h"
#include "feature/cambi.c"

/* Reference: the original quick_select-based pooling on a copy of the array. */
static double reference_pooling(const float *c_values, double topk, unsigned width, unsigned height)
{
    int n = height * width;
    float *copy = malloc(sizeof(*copy) * n);
    memcpy(copy, c_values, sizeof(*copy) * n);
    double r = spatial_pooling(copy, topk, width, height);
    free(copy);
    return r;
}

static int close_rel(double a, double b)
{
    double scale = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    return fabs(a - b) <= 1e-12 * (scale > 1.0 ? scale : 1.0);
}

static char *test_sparse_matches_reference()
{
    enum { W = 61, H = 47 }; /* not a multiple of 8, exercises the tail loop */
    static const double topks[] = { 0.0, 0.1, 0.6, 1.0 };
    float arr[W * H];
    unsigned state = 12345u;

    for (unsigned t = 0; t < sizeof(topks) / sizeof(*topks); t++) {
        for (int density_pct = 0; density_pct <= 60; density_pct += 5) {
            for (int i = 0; i < W * H; i++) {
                state = state * 1664525u + 1013904223u;
                int roll = (int)((state >> 8) % 100);
                state = state * 1664525u + 1013904223u;
                arr[i] = roll < density_pct ? (float)((state >> 8) % 100000) / 7.0f + 0.01f : 0.0f;
            }
            double ref = reference_pooling(arr, topks[t], W, H);
            double got = -1.0;
            int k = clip(topks[t] * W * H, 1, W * H);
            int nonzero = 0;
            for (int i = 0; i < W * H; i++) nonzero += arr[i] != 0.0f;
            int applies = spatial_pooling_sparse(arr, topks[t], W, H, &got);
            mu_assert("sparse path applies iff non-zero count <= k", applies == (nonzero <= k));
            if (applies)
                mu_assert("sparse pooling matches the quick_select reference", close_rel(got, ref));
        }
    }
    return NULL;
}

static char *test_sparse_boundary_count()
{
    enum { N = 64 };
    float arr[N];

    /* k = 10 (topk 0.15625 of 64): exactly k non-zero values applies, k + 1 does not. */
    const double topk = 10.0 / N;
    for (int nz = 8; nz <= 12; nz++) {
        for (int i = 0; i < N; i++) arr[i] = i < nz ? (float)(i + 1) * 1.5f : 0.0f;
        double got = -1.0;
        int applies = spatial_pooling_sparse(arr, topk, 8, 8, &got);
        mu_assert("boundary: applies iff non-zero count <= k", applies == (nz <= 10));
        if (applies)
            mu_assert("boundary: matches reference", close_rel(got, reference_pooling(arr, topk, 8, 8)));
    }
    return NULL;
}

static char *test_sparse_declines_invalid_values()
{
    enum { N = 64 };
    float arr[N];
    double got = -1.0;

    for (int i = 0; i < N; i++) arr[i] = 0.0f;
    arr[3] = 2.0f;
    arr[17] = -1.0f;
    mu_assert("declines on a negative value", !spatial_pooling_sparse(arr, 0.6, 8, 8, &got));

    arr[17] = NAN;
    mu_assert("declines on NaN", !spatial_pooling_sparse(arr, 0.6, 8, 8, &got));

    arr[17] = -0.0f; /* negative zero is a valid zero */
    mu_assert("accepts negative zero", spatial_pooling_sparse(arr, 0.6, 8, 8, &got));
    mu_assert("negative zero result", close_rel(got, reference_pooling(arr, 0.6, 8, 8)));
    return NULL;
}

static char *test_sparse_all_zero()
{
    enum { N = 100 };
    float arr[N];
    double got = -1.0;
    for (int i = 0; i < N; i++) arr[i] = 0.0f;
    mu_assert("all-zero array applies", spatial_pooling_sparse(arr, 0.6, 10, 10, &got));
    mu_assert("all-zero array pools to 0", got == 0.0);
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_sparse_matches_reference);
    mu_run_test(test_sparse_boundary_count);
    mu_run_test(test_sparse_declines_invalid_values);
    mu_run_test(test_sparse_all_zero);
    return NULL;
}
