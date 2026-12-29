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
#include <stdio.h>

#include "test.h"
#include "vidinput.h"

#define N_FRAMES 3
#define TMP_PATH "vmaf_test_video_input.tmp"

static unsigned sample(unsigned frame, unsigned p, unsigned y, unsigned x)
{
    return (101 * frame + 53 * p + 31 * y + 7 * x) & 0xff;
}

/* chroma planes are stored with their dimensions rounded up */
static void write_frame(FILE *f, enum VmafPixelFormat pix_fmt, unsigned bpc,
                        unsigned w, unsigned h, unsigned frame)
{
    for (unsigned p = 0; p < 3; p++) {
        const int ss_hor = p && pix_fmt != VMAF_PIX_FMT_YUV444P;
        const int ss_ver = p && pix_fmt == VMAF_PIX_FMT_YUV420P;
        for (unsigned y = 0; y < (h + ss_ver) >> ss_ver; y++) {
            for (unsigned x = 0; x < (w + ss_hor) >> ss_hor; x++) {
                if (bpc > 8) {
                    uint16_t v = (uint16_t)(sample(frame, p, y, x) + 256);
                    fwrite(&v, sizeof(v), 1, f);
                } else {
                    fputc(sample(frame, p, y, x), f);
                }
            }
        }
    }
}

static char *check_frame(const VmafPicture *pic, unsigned bpc, unsigned frame)
{
    for (unsigned p = 0; p < 3; p++) {
        for (unsigned y = 0; y < pic->h[p]; y++) {
            const uint8_t *row =
                (const uint8_t *) pic->data[p] + y * pic->stride[p];
            for (unsigned x = 0; x < pic->w[p]; x++) {
                const unsigned expected =
                    (sample(frame, p, y, x) + (bpc > 8 ? 256 : 0)) <<
                    (pic->bpc - bpc);
                const unsigned actual =
                    pic->bpc > 8 ? ((const uint16_t *) row)[x] : row[x];
                mu_assert("picture does not match the file",
                          actual == expected);
            }
        }
    }
    return NULL;
}

/* y4m_chroma is NULL for raw yuv */
static char *check_read(const char *y4m_chroma, enum VmafPixelFormat pix_fmt,
                        unsigned bpc, unsigned pic_bpc, unsigned w, unsigned h)
{
    FILE *f = fopen(TMP_PATH, "wb+");
    mu_assert("could not create temporary file", f);
    if (y4m_chroma)
        fprintf(f, "YUV4MPEG2 W%u H%u F25:1 Ip A1:1 C%s\n", w, h, y4m_chroma);
    for (unsigned i = 0; i < N_FRAMES; i++) {
        if (y4m_chroma) fputs("FRAME\n", f);
        write_frame(f, pix_fmt, bpc, w, h, i);
    }
    rewind(f);

    video_input vid;
    int err = y4m_chroma ? video_input_open(&vid, f) :
                           raw_input_open(&vid, f, w, h, pix_fmt, bpc);
    if (err) {
        fclose(f);
        remove(TMP_PATH);
        return "problem opening video input";
    }

    VmafPicture pic;
    err = vmaf_picture_alloc(&pic, pix_fmt, pic_bpc, w, h);
    if (err) {
        video_input_close(&vid);
        remove(TMP_PATH);
        return "problem during vmaf_picture_alloc";
    }

    char *msg = NULL;
    for (unsigned i = 0; i < N_FRAMES; i++) {
        if (video_input_fetch_into_vmaf_picture(&vid, &pic) != 1) {
            msg = "problem reading frame";
            break;
        }
        msg = check_frame(&pic, bpc, i);
        if (msg) break;
    }
    if (!msg && video_input_fetch_into_vmaf_picture(&vid, &pic) != 0)
        msg = "input should end after the last frame";

    vmaf_picture_unref(&pic);
    video_input_close(&vid);
    remove(TMP_PATH);
    return msg;
}

static char *check_truncated(const char *y4m_chroma, unsigned w, unsigned h)
{
    FILE *f = fopen(TMP_PATH, "wb+");
    mu_assert("could not create temporary file", f);
    if (y4m_chroma) {
        fprintf(f, "YUV4MPEG2 W%u H%u F25:1 Ip A1:1 C%s\nFRAME\n",
                w, h, y4m_chroma);
    }
    /* Write luma + U + V minus 1 byte so the final chroma discard fails. */
    const unsigned cw = (w + 1) / 2;
    const unsigned ch = (h + 1) / 2;
    const size_t total = (size_t)w * h + 2 * (size_t)cw * ch;
    for (size_t i = 0; i < total - 1; i++)
        fputc(0, f);
    rewind(f);

    video_input vid;
    int err = y4m_chroma ? video_input_open(&vid, f) :
                           raw_input_open(&vid, f, w, h, VMAF_PIX_FMT_YUV420P, 8);
    if (err) {
        fclose(f);
        remove(TMP_PATH);
        return "problem opening truncated video input";
    }

    VmafPicture pic;
    err = vmaf_picture_alloc(&pic, VMAF_PIX_FMT_YUV420P, 8, w, h);
    if (err) {
        video_input_close(&vid);
        remove(TMP_PATH);
        return "problem during vmaf_picture_alloc";
    }

    int ret = video_input_fetch_into_vmaf_picture(&vid, &pic);
    vmaf_picture_unref(&pic);
    video_input_close(&vid);
    remove(TMP_PATH);
    mu_assert("truncated odd frame should fail", ret == -1);
    return NULL;
}

/* 64 and 65 give a chroma row which fills the picture stride */
static const unsigned dims[][2] = {
    { 20, 20 }, { 19, 20 }, { 20, 19 }, { 19, 19 },
    { 64, 19 }, { 65, 20 }, { 65, 19 }, { 1, 1 }, { 1, 2 }, { 2, 1 },
};
#define N_DIMS (sizeof(dims) / sizeof(dims[0]))

static char *test_yuv()
{
    for (unsigned i = 0; i < N_DIMS; i++) {
        for (unsigned bpc = 8; bpc <= 10; bpc += 2) {
            const unsigned w = dims[i][0], h = dims[i][1];
            char *msg = check_read(NULL, VMAF_PIX_FMT_YUV420P, bpc, bpc, w, h);
            if (msg) return msg;
            msg = check_read(NULL, VMAF_PIX_FMT_YUV422P, bpc, bpc, w, h);
            if (msg) return msg;
            msg = check_read(NULL, VMAF_PIX_FMT_YUV444P, bpc, bpc, w, h);
            if (msg) return msg;
        }
    }
    char *msg = check_truncated(NULL, 19, 19);
    if (msg) return msg;
    return check_truncated(NULL, 19, 20);
}

static char *test_y4m()
{
    for (unsigned i = 0; i < N_DIMS; i++) {
        const unsigned w = dims[i][0], h = dims[i][1];
        char *msg = check_read("420jpeg", VMAF_PIX_FMT_YUV420P, 8, 8, w, h);
        if (msg) return msg;
        msg = check_read("420jpeg", VMAF_PIX_FMT_YUV420P, 8, 10, w, h);
        if (msg) return msg;
        msg = check_read("420p10", VMAF_PIX_FMT_YUV420P, 10, 10, w, h);
        if (msg) return msg;
        msg = check_read("422p10", VMAF_PIX_FMT_YUV422P, 10, 10, w, h);
        if (msg) return msg;
        msg = check_read("444", VMAF_PIX_FMT_YUV444P, 8, 8, w, h);
        if (msg) return msg;
    }
    char *msg = check_truncated("420jpeg", 19, 19);
    if (msg) return msg;
    return check_truncated("420jpeg", 19, 20);
}

char *run_tests()
{
    mu_run_test(test_yuv);
    mu_run_test(test_y4m);
    return NULL;
}
