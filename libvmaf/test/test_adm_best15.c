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

#include "test.h"
#include "feature/integer_adm.h"

/* Read through a volatile so the compiler cannot fold the call. */
static uint16_t best15(uint32_t value, int *shift)
{
    volatile uint32_t v = value;
    return adm_best15_from32(v, shift);
}

/* Independent reference for magnitudes of 32768 or more: shift down to 15
 * significant bits, rounding half up. */
static uint16_t ref_best15(uint32_t value, int *shift)
{
    int bits = 0;
    for (uint32_t v = value; v && bits < 32; v >>= 1)
        bits++;
    *shift = bits - 15;
    return (uint16_t)((value + (1u << (*shift - 1))) >> *shift);
}

static char *test_adm_best15_large_values_match_the_reference()
{
    const uint32_t values[] = {32768u, 32769u, 65535u, 65536u, 1u << 20, 0x7fffffffu};
    for (unsigned i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
        int shift = -1, ref_shift = -1;
        const uint16_t got = best15(values[i], &shift);
        const uint16_t want = ref_best15(values[i], &ref_shift);
        mu_assert("best15 value differs from the reference", got == want);
        mu_assert("best15 shift differs from the reference", shift == ref_shift);
    }
    return NULL;
}

static char *test_adm_best15_boundary()
{
    int shift = -1;
    mu_assert("32767 is its own 15-bit value", best15(32767u, &shift) == 32767u);
    mu_assert("32767 has shift 0", shift == 0);
    shift = -1;
    mu_assert("32768 rounds to 16384", best15(32768u, &shift) == 16384u);
    mu_assert("32768 has shift 1", shift == 1);
    return NULL;
}

static char *test_adm_best15_small_values_pass_through()
{
    const uint32_t values[] = {0u, 1u, 100u};
    for (unsigned i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
        int shift = -1;
        mu_assert("a small value is returned unchanged", best15(values[i], &shift) == values[i]);
        mu_assert("a small value has shift 0", shift == 0);
    }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_adm_best15_large_values_match_the_reference);
    mu_run_test(test_adm_best15_boundary);
    mu_run_test(test_adm_best15_small_values_pass_through);
    return NULL;
}
