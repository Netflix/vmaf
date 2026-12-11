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

#include <stddef.h>

#include "test.h"
#include "feature/adm_tools.h"

#define W 3

/*
 * For each pair below, t / o is exact in float, so the restored band must be
 * t and the additive impairment band 0. Division by the refined reciprocal
 * estimate left the restored band one unit in the last place below t
 * (0.99999994 instead of 1 for t = 1, o = 2).
 */
static char *test_adm_decouple_s_divides()
{
    volatile float t_in[W] = { 1.0f, 1.0f, 3.0f };
    volatile float o_in[W] = { 2.0f, 4.0f, 4.0f };
    float ref_h[W], ref_v[W], ref_d[W];
    float dis_h[W], dis_v[W], dis_d[W];
    float r_h[W], r_v[W], r_d[W];
    float a_h[W], a_v[W], a_d[W];

    for (int j = 0; j < W; j++) {
        const float t = t_in[j];
        const float o = o_in[j];
        /* (o, 0) against (t, o): far more than 1 degree apart, so the
         * enhancement gain limit does not apply. */
        ref_h[j] = o;
        ref_v[j] = 0.0f;
        ref_d[j] = o;
        dis_h[j] = t;
        dis_v[j] = o;
        dis_d[j] = t;
    }

    const adm_dwt_band_t_s ref = {
        .band_a = NULL, .band_v = ref_v, .band_h = ref_h, .band_d = ref_d,
    };
    const adm_dwt_band_t_s dis = {
        .band_a = NULL, .band_v = dis_v, .band_h = dis_h, .band_d = dis_d,
    };
    const adm_dwt_band_t_s r = {
        .band_a = NULL, .band_v = r_v, .band_h = r_h, .band_d = r_d,
    };
    const adm_dwt_band_t_s a = {
        .band_a = NULL, .band_v = a_v, .band_h = a_h, .band_d = a_d,
    };
    const int stride = W * sizeof(float);

    adm_decouple_s(&ref, &dis, &r, &a, W, 1, stride, stride, stride, stride,
                   0.0, 100.0);

    for (int j = 0; j < W; j++) {
        mu_assert("adm_decouple_s: restored h band is not t", r_h[j] == t_in[j]);
        mu_assert("adm_decouple_s: restored d band is not t", r_d[j] == t_in[j]);
        mu_assert("adm_decouple_s: additive h band is not 0", a_h[j] == 0.0f);
        mu_assert("adm_decouple_s: additive d band is not 0", a_d[j] == 0.0f);
    }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_adm_decouple_s_divides);
    return NULL;
}
