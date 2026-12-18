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

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "test.h"
#include "libvmaf/libvmaf.h"
#include "libvmaf/picture.h"

#define W 64
#define H 64
#define N_FRAMES 5

static char *read_file(const char *path)
{
    /* text mode: vmaf_write_output() writes in text mode, so CRLF folds */
    FILE *f = fopen(path, "r");
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END)) {
        fclose(f);
        return NULL;
    }
    long size = ftell(f);
    if (size < 0 || fseek(f, 0, SEEK_SET)) {
        fclose(f);
        return NULL;
    }
    char *buf = calloc((size_t) size + 1, 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    /* a text-mode read may return fewer bytes than ftell() reports */
    size_t n = fread(buf, 1, (size_t) size, f);
    if (ferror(f)) {
        fclose(f);
        free(buf);
        return NULL;
    }
    buf[n] = '\0';
    fclose(f);
    return buf;
}

static int write_and_read_output(VmafContext *vmaf, const char *path,
                                 enum VmafOutputFormat fmt, char **out)
{
    *out = NULL;
    int err = vmaf_write_output(vmaf, path, fmt);
    if (err) {
        remove(path);
        return err;
    }
    char *buf = read_file(path);
    remove(path);
    if (!buf)
        return -ENOMEM;
    *out = buf;
    return 0;
}

static void fill_picture(VmafPicture *pic, uint8_t base)
{
    for (unsigned p = 0; p < 3; p++) {
        uint8_t *row = pic->data[p];
        for (unsigned y = 0; y < pic->h[p]; y++) {
            for (unsigned x = 0; x < pic->w[p]; x++)
                row[x] = (uint8_t) (base + ((x + y + p) & 15));
            row += pic->stride[p];
        }
    }
}

static int alloc_pair(VmafPicture *ref, VmafPicture *dist,
                      unsigned ref_w, unsigned ref_h,
                      unsigned dist_w, unsigned dist_h, unsigned index)
{
    int err = vmaf_picture_alloc(ref, VMAF_PIX_FMT_YUV420P, 8, ref_w, ref_h);
    if (err)
        return err;
    err = vmaf_picture_alloc(dist, VMAF_PIX_FMT_YUV420P, 8, dist_w, dist_h);
    if (err) {
        vmaf_picture_unref(ref);
        return err;
    }
    fill_picture(ref, (uint8_t) (64 + index * 4));
    fill_picture(dist, (uint8_t) (68 + index * 5));
    return 0;
}

static void burn_cpu_ticks(void)
{
    const clock_t target = CLOCKS_PER_SEC / 20 > 0 ? CLOCKS_PER_SEC / 20 : 1;
    const clock_t start = clock();
    volatile unsigned acc = 0;
    while (clock() - start < target)
        acc++;
    (void) acc;
}

static int read_timed_sequence(VmafContext *vmaf, const char *sync_feature,
                               clock_t *t0_out,
                               double *elapsed_min, double *elapsed_max)
{
    clock_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    double score = 0.0;

    /*
     * Windows clock() starts at 0 and the feature collector treats a zero
     * start stamp as unset, so advance past tick 0 before timing.
     */
    if (clock() == 0)
        burn_cpu_ticks();

    for (unsigned i = 0; i < N_FRAMES; i++) {
        VmafPicture ref, dist;
        int err = alloc_pair(&ref, &dist, W, H, W, H, i);
        if (err)
            return err;

        if (i == 0)
            t0 = clock();
        else if (i == N_FRAMES - 1)
            t2 = clock();

        err = vmaf_read_pictures(vmaf, &ref, &dist, i);
        if (err) {
            vmaf_picture_unref(&ref);
            vmaf_picture_unref(&dist);
            return err;
        }

        if (sync_feature) {
            while (vmaf_feature_score_at_index(vmaf, sync_feature, &score, i)) {
            }
        }

        if (i == 0) {
            t1 = clock();
            burn_cpu_ticks();
        } else if (i == N_FRAMES - 1) {
            t3 = clock();
        }
    }

    if (t0_out)
        *t0_out = t0;
    *elapsed_min = (double) (t2 - t1) / CLOCKS_PER_SEC;
    *elapsed_max = (double) (t3 - t0) / CLOCKS_PER_SEC;
    return 0;
}

static bool parse_fps_after(const char *text, const char *key, double *fps)
{
    const char *p = strstr(text, key);
    if (!p)
        return false;
    p += strlen(key);
    char *end = NULL;
    double val = strtod(p, &end);
    if (end == p)
        return false;
    *fps = val;
    return true;
}

static bool fps_matches_frames(double fps, unsigned frames,
                               double elapsed_min, double elapsed_max)
{
    if (elapsed_min <= 0.0 || elapsed_max < elapsed_min)
        return false;
    const double lo = (double) frames / elapsed_max - 0.05;
    const double hi = (double) frames / elapsed_min + 0.05;
    return fps >= lo && fps <= hi;
}

static char *test_valid_sequence_pooled_output_and_fps(void)
{
    const char *json_path = "test_read_pictures_output.json";
    const char *xml_path = "test_read_pictures_output.xml";
    VmafContext *vmaf = NULL;
    VmafConfiguration cfg = { .log_level = VMAF_LOG_LEVEL_NONE };
    int err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);

    err = vmaf_use_feature(vmaf, "psnr", NULL);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during vmaf_use_feature", false);
    }

    double elapsed_min = 0.0, elapsed_max = 0.0;
    err = read_timed_sequence(vmaf, NULL, NULL, &elapsed_min, &elapsed_max);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during vmaf_read_pictures", false);
    }

    err = vmaf_read_pictures(vmaf, NULL, NULL, 0);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem flushing pictures", false);
    }

    char *json = NULL, *xml = NULL;
    int json_err = write_and_read_output(vmaf, json_path,
                                         VMAF_OUTPUT_FORMAT_JSON, &json);
    int xml_err = write_and_read_output(vmaf, xml_path,
                                        VMAF_OUTPUT_FORMAT_XML, &xml);
    vmaf_close(vmaf);

    bool json_pooled = json &&
        strstr(json, "\"psnr_y\": {\n      \"min\":") != NULL &&
        strstr(json, "\"harmonic_mean\":") != NULL;
    bool json_frames = json &&
        strstr(json, "\"frameNum\": 0") != NULL &&
        strstr(json, "\"frameNum\": 4") != NULL &&
        strstr(json, "\"frameNum\": 5") == NULL;
    double json_fps = 0.0;
    bool json_fps_ok = json &&
        parse_fps_after(json, "\"fps\": ", &json_fps) &&
        fps_matches_frames(json_fps, N_FRAMES, elapsed_min, elapsed_max);

    bool xml_pooled = xml &&
        strstr(xml, "<metric name=\"psnr_y\" min=\"") != NULL &&
        strstr(xml, "harmonic_mean=\"") != NULL;
    double xml_fps = 0.0;
    bool xml_fps_ok = xml &&
        parse_fps_after(xml, "<fyi fps=\"", &xml_fps) &&
        fps_matches_frames(xml_fps, N_FRAMES, elapsed_min, elapsed_max);

    free(json);
    free(xml);

    mu_assert("problem writing or reading JSON output", !json_err);
    mu_assert("problem writing or reading XML output", !xml_err);
    mu_assert("pooled psnr metrics should be populated in JSON", json_pooled);
    mu_assert("pooled psnr metrics should be populated in XML", xml_pooled);
    mu_assert("expected 5 frames in JSON output", json_frames);
    mu_assert("JSON fps should be computed from 5 frames", json_fps_ok);
    mu_assert("XML fps should be computed from 5 frames", xml_fps_ok);

    return NULL;
}

static char *test_rejected_picture_does_not_empty_pooled_output(void)
{
    const char *json_path = "test_read_pictures_output.json";
    const char *xml_path = "test_read_pictures_output.xml";
    VmafContext *vmaf = NULL;
    VmafConfiguration cfg = { .log_level = VMAF_LOG_LEVEL_NONE };
    int err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);

    err = vmaf_use_feature(vmaf, "psnr", NULL);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during vmaf_use_feature", false);
    }

    double elapsed_min = 0.0, elapsed_max = 0.0;
    err = read_timed_sequence(vmaf, NULL, NULL, &elapsed_min, &elapsed_max);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during vmaf_read_pictures", false);
    }

    VmafPicture rejected_ref, rejected_dist;
    err = alloc_pair(&rejected_ref, &rejected_dist, 96, H, 96, H, N_FRAMES);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during vmaf_picture_alloc", false);
    }
    int reject_err = vmaf_read_pictures(vmaf, &rejected_ref, &rejected_dist,
                                        N_FRAMES);
    if (reject_err) {
        vmaf_picture_unref(&rejected_ref);
        vmaf_picture_unref(&rejected_dist);
    }
    if (reject_err != -EINVAL) {
        vmaf_close(vmaf);
        mu_assert("mismatched picture size should be rejected with -EINVAL",
                  false);
    }

    err = vmaf_read_pictures(vmaf, NULL, NULL, 0);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem flushing pictures", false);
    }

    char *json = NULL, *xml = NULL;
    int json_err = write_and_read_output(vmaf, json_path,
                                         VMAF_OUTPUT_FORMAT_JSON, &json);
    int xml_err = write_and_read_output(vmaf, xml_path,
                                        VMAF_OUTPUT_FORMAT_XML, &xml);
    vmaf_close(vmaf);

    bool json_pooled = json &&
        strstr(json, "\"psnr_y\": {\n      \"min\":") != NULL;
    bool xml_pooled = xml &&
        strstr(xml, "<metric name=\"psnr_y\" min=\"") != NULL;
    bool no_sixth_frame = json && strstr(json, "\"frameNum\": 5") == NULL;
    double json_fps = 0.0, xml_fps = 0.0;
    bool json_count_five = json &&
        parse_fps_after(json, "\"fps\": ", &json_fps) &&
        fps_matches_frames(json_fps, N_FRAMES, elapsed_min, elapsed_max);
    bool xml_count_five = xml &&
        parse_fps_after(xml, "<fyi fps=\"", &xml_fps) &&
        fps_matches_frames(xml_fps, N_FRAMES, elapsed_min, elapsed_max);

    free(json);
    free(xml);

    mu_assert("problem writing or reading JSON output", !json_err);
    mu_assert("problem writing or reading XML output", !xml_err);
    mu_assert("pooled psnr metrics should be populated after a rejected pair",
              json_pooled);
    mu_assert("XML pooled psnr metrics should be populated after a rejected pair",
              xml_pooled);
    mu_assert("rejected pair should not appear in frames", no_sixth_frame);
    mu_assert("JSON fps should reflect count 5 after a rejected pair",
              json_count_five);
    mu_assert("XML fps should reflect count 5 after a rejected pair",
              xml_count_five);

    return NULL;
}

static char *test_rejected_first_picture_leaves_zero_count_and_scores_from_zero(void)
{
    const char *json_path = "test_read_pictures_output.json";
    const char *xml_path = "test_read_pictures_output.xml";
    VmafContext *vmaf = NULL;
    VmafConfiguration cfg = { .log_level = VMAF_LOG_LEVEL_NONE };
    int err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);

    err = vmaf_use_feature(vmaf, "psnr", NULL);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during vmaf_use_feature", false);
    }

    VmafPicture rejected_ref, rejected_dist;
    err = alloc_pair(&rejected_ref, &rejected_dist, W, H, 96, H, 0);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during vmaf_picture_alloc", false);
    }
    int reject_err = vmaf_read_pictures(vmaf, &rejected_ref, &rejected_dist, 0);
    if (reject_err) {
        vmaf_picture_unref(&rejected_ref);
        vmaf_picture_unref(&rejected_dist);
    }
    if (reject_err != -EINVAL) {
        vmaf_close(vmaf);
        mu_assert("mismatched first pair should be rejected with -EINVAL",
                  false);
    }

    double score0 = 0.0;
    int pre_score_err = vmaf_feature_score_at_index(vmaf, "psnr_y", &score0, 0);
    char *xml_zero = NULL;
    int xml_zero_err = write_and_read_output(vmaf, xml_path,
                                             VMAF_OUTPUT_FORMAT_XML, &xml_zero);
    bool zero_count_ok = xml_zero &&
        strstr(xml_zero, "<frames>\n  </frames>") != NULL &&
        strstr(xml_zero, "inf") == NULL &&
        strstr(xml_zero, "INF") == NULL;
    free(xml_zero);

    if (pre_score_err != -EINVAL || xml_zero_err || !zero_count_ok) {
        vmaf_close(vmaf);
        mu_assert("no score should exist at index 0 after rejected first pair",
                  pre_score_err == -EINVAL);
        mu_assert("problem writing XML after rejected first pair",
                  !xml_zero_err);
        mu_assert("picture count should stay 0 after rejected first pair",
                  zero_count_ok);
    }

    double elapsed_min = 0.0, elapsed_max = 0.0;
    err = read_timed_sequence(vmaf, NULL, NULL, &elapsed_min, &elapsed_max);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("valid sequence after rejected first pair should succeed",
                  false);
    }

    err = vmaf_read_pictures(vmaf, NULL, NULL, 0);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem flushing pictures", false);
    }

    int score0_err = vmaf_feature_score_at_index(vmaf, "psnr_y", &score0, 0);
    char *json = NULL, *xml = NULL;
    int json_err = write_and_read_output(vmaf, json_path,
                                         VMAF_OUTPUT_FORMAT_JSON, &json);
    int xml_err = write_and_read_output(vmaf, xml_path,
                                        VMAF_OUTPUT_FORMAT_XML, &xml);
    vmaf_close(vmaf);

    bool json_pooled = json &&
        strstr(json, "\"psnr_y\": {\n      \"min\":") != NULL;
    bool xml_pooled = xml &&
        strstr(xml, "<metric name=\"psnr_y\" min=\"") != NULL;
    bool starts_at_zero = json &&
        strstr(json, "\"frameNum\": 0") != NULL &&
        strstr(json, "\"frameNum\": 5") == NULL;
    double json_fps = 0.0;
    bool json_count_five = json &&
        parse_fps_after(json, "\"fps\": ", &json_fps) &&
        fps_matches_frames(json_fps, N_FRAMES, elapsed_min, elapsed_max);

    free(json);
    free(xml);

    mu_assert("valid sequence should score at index 0", !score0_err);
    mu_assert("problem writing or reading JSON output", !json_err);
    mu_assert("problem writing or reading XML output", !xml_err);
    mu_assert("JSON pooled psnr should be populated from index 0", json_pooled);
    mu_assert("XML pooled psnr should be populated from index 0", xml_pooled);
    mu_assert("frames should start at index 0 with count 5", starts_at_zero);
    mu_assert("fps should reflect 5 accepted frames", json_count_five);

    return NULL;
}

static char *test_rejected_picture_threaded(void)
{
    const char *json_path = "test_read_pictures_output.json";
    const char *xml_path = "test_read_pictures_output.xml";
    VmafContext *vmaf = NULL;
    VmafConfiguration cfg = {
        .log_level = VMAF_LOG_LEVEL_NONE,
        .n_threads = 2,
    };
    int err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);

    err = vmaf_use_feature(vmaf, "psnr", NULL);
    err |= vmaf_use_feature(vmaf, "ciede", NULL);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during vmaf_use_feature", false);
    }

    clock_t t0 = 0;
    double elapsed_min = 0.0, elapsed_max = 0.0;
    err = read_timed_sequence(vmaf, "ciede2000", &t0,
                              &elapsed_min, &elapsed_max);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during threaded vmaf_read_pictures", false);
    }

    VmafPicture rejected_ref, rejected_dist;
    err = alloc_pair(&rejected_ref, &rejected_dist, 96, H, 96, H, N_FRAMES);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during vmaf_picture_alloc", false);
    }
    int size_err = vmaf_read_pictures(vmaf, &rejected_ref, &rejected_dist,
                                      N_FRAMES);
    if (size_err) {
        vmaf_picture_unref(&rejected_ref);
        vmaf_picture_unref(&rejected_dist);
    }

    err = alloc_pair(&rejected_ref, &rejected_dist, W, H, W, H, 0);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem during vmaf_picture_alloc", false);
    }
    int dup_err = vmaf_read_pictures(vmaf, &rejected_ref, &rejected_dist, 0);
    /*
     * The duplicate-index check fails inside vmaf_feature_collector_append(),
     * whose unlock path still updates timer.end.
     */
    elapsed_max = (double) (clock() - t0) / CLOCKS_PER_SEC;
    if (dup_err) {
        vmaf_picture_unref(&rejected_ref);
        vmaf_picture_unref(&rejected_dist);
    }

    if (size_err != -EINVAL || dup_err != -EINVAL) {
        vmaf_close(vmaf);
        mu_assert("threaded mismatched size should be rejected with -EINVAL",
                  size_err == -EINVAL);
        mu_assert("threaded duplicate index should be rejected with -EINVAL",
                  dup_err == -EINVAL);
    }

    err = vmaf_read_pictures(vmaf, NULL, NULL, 0);
    if (err) {
        vmaf_close(vmaf);
        mu_assert("problem flushing threaded pictures", false);
    }

    char *json = NULL, *xml = NULL;
    int json_err = write_and_read_output(vmaf, json_path,
                                         VMAF_OUTPUT_FORMAT_JSON, &json);
    int xml_err = write_and_read_output(vmaf, xml_path,
                                        VMAF_OUTPUT_FORMAT_XML, &xml);
    vmaf_close(vmaf);

    bool json_pooled = json &&
        strstr(json, "\"psnr_y\": {\n      \"min\":") != NULL &&
        strstr(json, "\"ciede2000\": {\n      \"min\":") != NULL;
    bool xml_pooled = xml &&
        strstr(xml, "<metric name=\"psnr_y\" min=\"") != NULL &&
        strstr(xml, "<metric name=\"ciede2000\" min=\"") != NULL;
    double json_fps = 0.0;
    bool json_count_five = json &&
        parse_fps_after(json, "\"fps\": ", &json_fps) &&
        fps_matches_frames(json_fps, N_FRAMES, elapsed_min, elapsed_max);

    free(json);
    free(xml);

    mu_assert("problem writing or reading JSON output", !json_err);
    mu_assert("problem writing or reading XML output", !xml_err);
    mu_assert("threaded JSON pooled metrics should be populated", json_pooled);
    mu_assert("threaded XML pooled metrics should be populated", xml_pooled);
    mu_assert("threaded fps should reflect count 5", json_count_five);

    return NULL;
}

char *run_tests(void)
{
    mu_run_test(test_valid_sequence_pooled_output_and_fps);
    mu_run_test(test_rejected_picture_does_not_empty_pooled_output);
    mu_run_test(test_rejected_first_picture_leaves_zero_count_and_scores_from_zero);
    mu_run_test(test_rejected_picture_threaded);
    return NULL;
}
