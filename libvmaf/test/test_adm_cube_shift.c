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

#include "test.h"
#include "feature/integer_adm.h"

/* The expression adm_cm() used before, for widths where it is defined. */
static uint32_t old_shift(int w, int sub)
{
    return (uint32_t)ceil(log2(w) - sub);
}

static uint32_t old_round(uint32_t shift)
{
    return (uint32_t)pow(2, (shift - 1));
}

static char *test_adm_cm_cube_shift_unchanged_where_positive()
{
    for (int w = 17; w <= 8192; w++) {
        const uint32_t s = adm_cm_cube_shift(w, 4);
        mu_assert("h/v cube shift changed for w >= 17", s == old_shift(w, 4));
        mu_assert("h/v rounding term changed for w >= 17",
                  adm_cm_round_term(s) == old_round(s));
    }
    for (int w = 9; w <= 8192; w++) {
        const uint32_t s = adm_cm_cube_shift(w, 3);
        mu_assert("d cube shift changed for w >= 9", s == old_shift(w, 3));
        mu_assert("d rounding term changed for w >= 9",
                  adm_cm_round_term(s) == old_round(s));
    }
    mu_assert("1920 / 2 for sub 4", adm_cm_cube_shift(960, 4) == 6);
    mu_assert("1920 / 2 for sub 3", adm_cm_cube_shift(960, 3) == 7);
    mu_assert("round term of 31", adm_cm_round_term(31) == 1u << 30);
    return NULL;
}

static char *test_adm_cm_cube_shift_zero_at_the_boundary()
{
    mu_assert("w 16, sub 4 gives shift 0", adm_cm_cube_shift(16, 4) == 0);
    mu_assert("w 9, sub 4 gives shift 0", adm_cm_cube_shift(9, 4) == 0);
    mu_assert("w 8, sub 3 gives shift 0", adm_cm_cube_shift(8, 3) == 0);
    mu_assert("w 5, sub 3 gives shift 0", adm_cm_cube_shift(5, 3) == 0);
    mu_assert("round term of 0 is 0", adm_cm_round_term(0) == 0);
    mu_assert("round term of 1 is 1", adm_cm_round_term(1) == 1);
    return NULL;
}

static char *test_adm_cm_cube_shift_zero_below_the_boundary()
{
    const int widths[] = {1, 2, 3, 4, 7, 8};
    for (unsigned i = 0; i < sizeof(widths) / sizeof(widths[0]); i++)
        mu_assert("negative h/v cube shift not clamped to 0",
                  adm_cm_cube_shift(widths[i], 4) == 0);
    mu_assert("w 4, sub 3 not clamped to 0", adm_cm_cube_shift(4, 3) == 0);
    mu_assert("w 1, sub 3 not clamped to 0", adm_cm_cube_shift(1, 3) == 0);
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_adm_cm_cube_shift_unchanged_where_positive);
    mu_run_test(test_adm_cm_cube_shift_zero_at_the_boundary);
    mu_run_test(test_adm_cm_cube_shift_zero_below_the_boundary);
    return NULL;
}
