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

static char *test_vif_rejects_small_pictures()
{
    VmafContext *vmaf;
    VmafConfiguration cfg = { .log_level = VMAF_LOG_LEVEL_NONE };
    int err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);
    err = vmaf_use_feature(vmaf, "vif", NULL);
    mu_assert("problem during vmaf_use_feature", !err);

    VmafPicture ref, dist;
    err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8, 4, 4);
    mu_assert("problem during vmaf_picture_alloc", !err);
    err = vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8, 4, 4);
    mu_assert("problem during vmaf_picture_alloc", !err);

    err = vmaf_read_pictures(vmaf, &ref, &dist, 0);
    mu_assert("vmaf_read_pictures should fail for a picture that is too small for vif", err);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dist);

    err = vmaf_close(vmaf);
    mu_assert("problem during vmaf_close", !err);
    return NULL;
}

static char *test_adm_rejects_small_pictures()
{
    VmafContext *vmaf;
    VmafConfiguration cfg = { .log_level = VMAF_LOG_LEVEL_NONE };
    int err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);
    err = vmaf_use_feature(vmaf, "adm", NULL);
    mu_assert("problem during vmaf_use_feature", !err);

    VmafPicture ref, dist;
    err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8, 4, 4);
    mu_assert("problem during vmaf_picture_alloc", !err);
    err = vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8, 4, 4);
    mu_assert("problem during vmaf_picture_alloc", !err);

    err = vmaf_read_pictures(vmaf, &ref, &dist, 0);
    mu_assert("vmaf_read_pictures should fail for a picture that is too small for adm", err);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dist);

    err = vmaf_close(vmaf);
    mu_assert("problem during vmaf_close", !err);
    return NULL;
}

static char *test_float_vif_rejects_small_pictures()
{
    VmafContext *vmaf;
    VmafConfiguration cfg = { .log_level = VMAF_LOG_LEVEL_NONE };
    int err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);
    err = vmaf_use_feature(vmaf, "float_vif", NULL);
    mu_assert("problem during vmaf_use_feature", !err);

    VmafPicture ref, dist;
    err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8, 8, 8);
    mu_assert("problem during vmaf_picture_alloc", !err);
    err = vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8, 8, 8);
    mu_assert("problem during vmaf_picture_alloc", !err);

    err = vmaf_read_pictures(vmaf, &ref, &dist, 0);
    mu_assert("vmaf_read_pictures should fail for a picture that is too small for float_vif", err);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dist);

    err = vmaf_close(vmaf);
    mu_assert("problem during vmaf_close", !err);
    return NULL;
}

static char *test_motion_rejects_small_pictures()
{
    VmafContext *vmaf;
    VmafConfiguration cfg = { .log_level = VMAF_LOG_LEVEL_NONE };
    int err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);
    err = vmaf_use_feature(vmaf, "motion", NULL);
    mu_assert("problem during vmaf_use_feature", !err);

    VmafPicture ref, dist;
    err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8, 2, 2);
    mu_assert("problem during vmaf_picture_alloc", !err);
    err = vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8, 2, 2);
    mu_assert("problem during vmaf_picture_alloc", !err);

    err = vmaf_read_pictures(vmaf, &ref, &dist, 0);
    mu_assert("vmaf_read_pictures should fail for a picture that is too small for motion", err);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dist);

    err = vmaf_close(vmaf);
    mu_assert("problem during vmaf_close", !err);
    return NULL;
}

char *run_tests()
{
    mu_run_test(test_context_init_and_close);
    mu_run_test(test_get_feature_score);
    mu_run_test(test_vif_rejects_small_pictures);
    mu_run_test(test_adm_rejects_small_pictures);
    mu_run_test(test_float_vif_rejects_small_pictures);
    mu_run_test(test_motion_rejects_small_pictures);
    return NULL;
}
