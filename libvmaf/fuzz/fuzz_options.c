#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "libvmaf/feature.h"
#include "libvmaf/libvmaf.h"
#include "libvmaf/picture.h"

static const char *const feature_names[] = {
    "psnr", "adm", "vif", "motion", "cambi", "ciede", "float_psnr", "float_ssim",
    "float_ms_ssim", "float_adm", "float_vif", "float_motion", "float_ansnr", "psnr_hvs",
    "speed_chroma", "speed_temporal",
};
#define N_NAMES (sizeof(feature_names) / sizeof(*feature_names))
#define MAX_STR 256
#define MAX_PAIRS 8

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    if (size < 2)
        return 0;
    const char *name = feature_names[data[0] % N_NAMES];
    const unsigned threads = data[1] % 3;
    data += 2;
    size -= 2;

    char *copy = malloc(size + 1);
    if (!copy)
        return 0;
    memcpy(copy, data, size);
    copy[size] = '\0';

    VmafFeatureDictionary *dict = NULL;
    char *p = copy, *end = copy + size;
    for (unsigned i = 0; i < MAX_PAIRS && p < end; i++) {
        char *key = p;
        char *val = key + strnlen(key, MAX_STR) + 1;
        if (val > end)
            break;
        char *next = val + strnlen(val, MAX_STR) + 1;
        key[strnlen(key, MAX_STR)] = '\0';
        if (val < end)
            val[strnlen(val, MAX_STR)] = '\0';
        vmaf_feature_dictionary_set(&dict, key, val < end ? val : "");
        p = next;
    }

    VmafConfiguration cfg = { .log_level = VMAF_LOG_LEVEL_NONE, .n_threads = threads };
    VmafContext *vmaf = NULL;
    if (vmaf_init(&vmaf, cfg)) {
        vmaf_feature_dictionary_free(&dict);
        free(copy);
        return 0;
    }

    if (!vmaf_use_feature(vmaf, name, dict)) {
        for (unsigned i = 0; i < 2; i++) {
            VmafPicture ref, dist;
            if (vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8, 64, 64))
                break;
            if (vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8, 64, 64)) {
                vmaf_picture_unref(&ref);
                break;
            }
            for (unsigned y = 0; y < 64; y++) {
                memset((uint8_t *) ref.data[0] + y * ref.stride[0], 16 + (y * 3) % 200, 64);
                memset((uint8_t *) dist.data[0] + y * dist.stride[0], 20 + (y * 3 + i) % 200, 64);
            }
            memset(ref.data[1], 128, ref.stride[1] * ref.h[1]);
            memset(ref.data[2], 128, ref.stride[2] * ref.h[2]);
            memset(dist.data[1], 128, dist.stride[1] * dist.h[1]);
            memset(dist.data[2], 128, dist.stride[2] * dist.h[2]);
            if (vmaf_read_pictures(vmaf, &ref, &dist, i)) {
                vmaf_picture_unref(&ref);
                vmaf_picture_unref(&dist);
                break;
            }
        }
        vmaf_read_pictures(vmaf, NULL, NULL, 0);
    }
    vmaf_close(vmaf);
    free(copy);
    return 0;
}
