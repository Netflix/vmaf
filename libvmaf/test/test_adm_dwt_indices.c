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

#include <stdlib.h>

#include "test.h"
#include "feature/integer_adm.h"

/* Same mirroring as the float ADM (dwt2_src_indices_filt_s in adm_tools.c). */
static int reference_index(int x, int n)
{
    if (x < 0)
        return -x;
    if (x >= n)
        return 2 * n - x - 1;
    return x;
}

/* For every plane size, all indices must lie inside the plane, and for planes
 * of 3 or more pixels they must equal the float ADM's indices. The index
 * arrays are allocated with exactly (n + 1) / 2 entries, so a write past the
 * end is caught by AddressSanitizer. */
static char *test_dwt2_src_indices_filt()
{
    for (int n = 1; n <= 64; n++) {
        const int half = (n + 1) / 2;
        int *ind_y[4], *ind_x[4];
        for (int k = 0; k < 4; k++) {
            ind_y[k] = malloc(half * sizeof(int));
            ind_x[k] = malloc(half * sizeof(int));
        }
        dwt2_src_indices_filt(ind_y, ind_x, n, n);

        int ok = 1;
        for (int k = 0; k < 4; k++) {
            for (int i = 0; i < half; i++) {
                const int y = ind_y[k][i], x = ind_x[k][i];
                if (y < 0 || y >= n || x < 0 || x >= n)
                    ok = 0;
                if (n >= 3 && (y != reference_index(2 * i - 1 + k, n) ||
                               x != reference_index(2 * i - 1 + k, n)))
                    ok = 0;
            }
        }
        for (int k = 0; k < 4; k++) {
            free(ind_y[k]);
            free(ind_x[k]);
        }
        mu_assert("dwt2 source index out of range or wrong", ok);
    }
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_dwt2_src_indices_filt);
    return NULL;
}
