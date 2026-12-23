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

#include <string.h>

#include "test.h"
#include "libvmaf/libvmaf.h"
#include "libvmaf/picture.h"

static char *test_context_init_and_close()
{
    int err = 0;
    VmafContext *vmaf;
    VmafConfiguration cfg = { 0 };

    err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);
    err = vmaf_close(vmaf);
    mu_assert("problem during vmaf_close", !err);

    return NULL;
}

static char *test_get_feature_score()
{
    int err = 0;
    VmafContext *vmaf;
    VmafConfiguration cfg = { 0 };

    err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);

    err = vmaf_import_feature_score(vmaf, "feature_a", 100., 0);
    err |= vmaf_import_feature_score(vmaf, "feature_a", 200., 1);
    err |= vmaf_import_feature_score(vmaf, "feature_a", 300., 2);
    mu_assert("problem during vmaf_import_feature_score", !err);

    double score;
    err = vmaf_feature_score_at_index(vmaf, "feature_a", &score, 0);
    mu_assert("problem during vmaf_feature_score_at_index", !err);
    mu_assert("retrieved feature score does not match", score == 100.);
    err = vmaf_feature_score_at_index(vmaf, "feature_a", &score, 1);
    mu_assert("problem during vmaf_feature_score_at_index", !err);
    mu_assert("retrieved feature score does not match", score == 200.);
    err = vmaf_feature_score_at_index(vmaf, "feature_a", &score, 2);
    mu_assert("problem during vmaf_feature_score_at_index", !err);
    mu_assert("retrieved feature score does not match", score == 300.);

    err = vmaf_feature_score_pooled(vmaf, "feature_a", VMAF_POOL_METHOD_MEAN,
                                    &score, 0, 2);
    mu_assert("problem during vmaf_feature_score_pooled", !err);
    mu_assert("pooled feature score does not match expected value",
              score == 200.);

    err = vmaf_close(vmaf);
    mu_assert("problem during vmaf_close", !err);

    return NULL;
}

static int read_pictures_and_flush(unsigned n_threads, const char *feature,
                                   unsigned w, unsigned h, int *err)
{
    VmafContext *vmaf;
    VmafConfiguration cfg = { .n_threads = n_threads };
    *err = 0;

    int setup_err = vmaf_init(&vmaf, cfg);
    if (setup_err) return setup_err;
    setup_err = vmaf_use_feature(vmaf, feature, NULL);

    for (unsigned i = 0; i < 3 && !setup_err && !*err; i++) {
        VmafPicture pic[2];
        for (unsigned j = 0; j < 2; j++) {
            setup_err |= vmaf_picture_alloc(&pic[j], VMAF_PIX_FMT_YUV420P, 8,
                                            w, h);
            if (setup_err) return setup_err;
            for (unsigned p = 0; p < 3; p++)
                memset(pic[j].data[p], 128, pic[j].stride[p] * pic[j].h[p]);
        }
        *err = vmaf_read_pictures(vmaf, &pic[0], &pic[1], i);
        if (*err) {
            vmaf_picture_unref(&pic[0]);
            vmaf_picture_unref(&pic[1]);
        }
    }
    if (!setup_err && !*err)
        *err = vmaf_read_pictures(vmaf, NULL, NULL, 0);

    return setup_err | vmaf_close(vmaf);
}

static char *test_extraction_error_is_reported()
{
    // cambi does not support a 32x32 picture. The error must be reported by
    // vmaf_read_pictures(), at the latest when flushing, for any n_threads.
    for (unsigned n_threads = 0; n_threads < 3; n_threads++) {
        int err;
        int setup_err = read_pictures_and_flush(n_threads, "cambi", 32, 32, &err);
        mu_assert("problem during test setup", !setup_err);
        mu_assert("extraction error was not reported", err);

        setup_err = read_pictures_and_flush(n_threads, "psnr", 32, 32, &err);
        mu_assert("problem during test setup", !setup_err);
        mu_assert("unexpected extraction error", !err);
    }

    return NULL;
}

char *run_tests()
{
    mu_run_test(test_context_init_and_close);
    mu_run_test(test_get_feature_score);
    mu_run_test(test_extraction_error_is_reported);
    return NULL;
}
