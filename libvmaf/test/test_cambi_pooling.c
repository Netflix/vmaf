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

static int descending(const void *a, const void *b)
{
    const float x = *(const float *) a, y = *(const float *) b;
    return (x < y) - (x > y);
}

static double reference_pooling(const float *c_values, double topk, unsigned width, unsigned height)
{
    const int n = height * width;
    const int k = clip(topk * n, 1, n);
    float *sorted = malloc(sizeof(*sorted) * n);
    memcpy(sorted, c_values, sizeof(*sorted) * n);
    qsort(sorted, n, sizeof(*sorted), descending);
    double sum = 0;
    for (int i = 0; i < k; i++) sum += sorted[i];
    free(sorted);
    return sum / k;
}

static int close_rel(double a, double b)
{
    double scale = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    return fabs(a - b) <= 1e-12 * (scale > 1.0 ? scale : 1.0);
}

static char *test_list_matches_reference()
{
    enum { W = 61, H = 47 };
    static const double topks[] = { 0.0, 0.1, 0.6, 1.0 };
    float arr[W * H];
    uint32_t idx[W * H];
    float val[W * H];
    unsigned state = 777u;

    for (unsigned t = 0; t < sizeof(topks) / sizeof(*topks); t++) {
        for (int density_pct = 0; density_pct <= 60; density_pct += 5) {
            CambiCList list = { .idx = idx, .val = val };
            for (int i = 0; i < W * H; i++) {
                state = state * 1664525u + 1013904223u;
                int roll = (int)((state >> 8) % 100);
                state = state * 1664525u + 1013904223u;
                arr[i] = roll < density_pct ? (float)((state >> 8) % 100000) / 7.0f + 0.01f : 0.0f;
                if (arr[i] != 0.0f) { idx[list.count] = i; val[list.count++] = arr[i]; }
            }
            const double ref = reference_pooling(arr, topks[t], W, H);
            const double b = spatial_pooling_list(&list, topks[t], W, H);
            mu_assert("list pooling matches the sorted reference", close_rel(b, ref));
        }
    }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_list_matches_reference);
    return NULL;
}
