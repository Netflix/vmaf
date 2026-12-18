#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "libvmaf/picture.h"
#include "vidinput.h"

static int pix_fmt_map(video_input_pixel_format pf)
{
    switch (pf) {
    case PF_420: return VMAF_PIX_FMT_YUV420P;
    case PF_422: return VMAF_PIX_FMT_YUV422P;
    case PF_444: return VMAF_PIX_FMT_YUV444P;
    default: return VMAF_PIX_FMT_UNKNOWN;
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    if (size < 6 || size > (1 << 22))
        return 0;

    const unsigned mode = data[0] % 4;
    const unsigned bpc = 8 + 2 * (data[1] % 5);
    const unsigned width = 1 + (data[2] | data[3] << 8) % 256;
    const unsigned height = 1 + (data[4] | data[5] << 8) % 256;
    data += 6;
    size -= 6;
    if (!size)
        return 0;

    uint8_t *copy = malloc(size);
    if (!copy)
        return 0;
    memcpy(copy, data, size);
    FILE *f = fmemopen(copy, size, "rb");
    if (!f) {
        free(copy);
        return 0;
    }

    video_input vid;
    int err;
    if (mode == 0) {
        err = video_input_open(&vid, f);
    } else {
        const int fmt = mode == 1 ? VMAF_PIX_FMT_YUV420P : mode == 2 ? VMAF_PIX_FMT_YUV422P : VMAF_PIX_FMT_YUV444P;
        err = raw_input_open(&vid, f, width, height, fmt, bpc);
    }

    if (err) {
        fclose(f);
        free(copy);
        return 0;
    }

    video_input_info info;
    video_input_get_info(&vid, &info);
    const int pix_fmt = pix_fmt_map(info.pixel_fmt);
    if (pix_fmt && info.pic_w > 0 && info.pic_h > 0 && info.pic_w <= 4096 && info.pic_h <= 4096 &&
        info.depth >= 8 && info.depth <= 16) {
        for (unsigned i = 0; i < 4; i++) {
            VmafPicture pic;
            if (vmaf_picture_alloc(&pic, pix_fmt, info.depth, info.pic_w, info.pic_h))
                break;
            const int ret = video_input_fetch_into_vmaf_picture(&vid, &pic);
            vmaf_picture_unref(&pic);
            if (ret < 1)
                break;
        }
    }

    video_input_close(&vid);
    free(copy);
    return 0;
}
