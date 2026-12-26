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

#define CAMBI_KERNELS

#include <limits.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

#include "common/macros.h"
#include "cpu.h"
#include "feature_collector.h"
#include "feature_extractor.h"
#include "feature_name.h"
#include "log.h"
#include "luminance_tools.h"
#include "mem.h"
#include "mkdirp.h"
#include "picture.h"

#if ARCH_X86
#include "x86/cambi_avx2.h"
#endif

/* Ratio of pixels for computation, must be 0 < topk <= 1.0 */
#define DEFAULT_CAMBI_TOPK_POOLING (0.6)

/* Window size to compute CAMBI: 65 corresponds to approximately 1 degree at 4k scale */
#define DEFAULT_CAMBI_WINDOW_SIZE (65)

/* Visibility threshold for luminance ΔL < tvi_threshold*L_mean for BT.1886 */
#define DEFAULT_CAMBI_TVI (0.019)

/* Luminance value below which we assume any banding is not visible */
#define DEFAULT_CAMBI_VLT (0.0)

/* Max log contrast luma levels */
#define DEFAULT_CAMBI_MAX_LOG_CONTRAST (2)

/* If true, CAMBI will be run in full-reference mode and will use both the reference and distorted inputs */
#define DEFAULT_CAMBI_FULL_REF_FLAG (false)

/* EOTF to use for the visibility threshold calculations. One of ['bt1886', 'pq']. Default: 'bt1886'. */
#define DEFAULT_CAMBI_EOTF ("bt1886")

/* CAMBI speed-up for resolutions >=1080p by down-scaling right after the sptial mask */
#define DEFAULT_CAMBI_HIGH_RES_SPEEDUP (0)
#define CAMBI_HIGH_RES_SPEEDUP_THRESHOLD_1080p (1920 * 1080)
#define CAMBI_HIGH_RES_SPEEDUP_THRESHOLD_1440p (2560 * 1440)
#define CAMBI_HIGH_RES_SPEEDUP_THRESHOLD_2160p (3840 * 2160)

#define CAMBI_MIN_WIDTH_HEIGHT (216)
#define CAMBI_4K_WIDTH (3840)
#define CAMBI_4K_HEIGHT (2160)

/* Default maximum value allowed for CAMBI */
#define DEFAULT_CAMBI_MAX_VAL (1000.0)

#define NUM_SCALES 5
static const int g_scale_weights[NUM_SCALES] = {16, 8, 4, 2, 1};

/* Suprathreshold contrast response */
static const int g_contrast_weights[32] = {1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8,
                                           8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9};

#define MAX(x, y) (((x) > (y)) ? (x) : (y))
#define CLAMP(x, low, high) (((x) > (high)) ? (high) : (((x) < (low)) ? (low) : (x)))
#define SWAP_FLOATS(x, y) \
    {                     \
        float temp = x;   \
        x = y;            \
        y = temp;         \
    }

#define PICS_BUFFER_SIZE 2

#include "cambi.h"

typedef struct CambiBuffers {
    uint32_t *mask_dp;
    uint16_t *c_values_histograms;
    uint16_t *filter_mode_buffer;
    uint16_t *diffs_to_consider;
    uint16_t *tvi_for_diff;
    int *diff_weights;
    int *all_diffs;
    uint16_t v_band_base;
    uint16_t v_band_size;
} CambiBuffers;

typedef void (*VmafHighResSpeedupScale0)(const CambiMaskArgs *mask_args, VmafPicture *mask_ring,
                                         VmafPicture *out_image, VmafPicture *out_mask,
                                         int width, int height, unsigned out_width, unsigned out_height);
typedef void (*VmafCalcCValues)(VmafPicture *pic, const VmafPicture *mask_pic,
                                     const CambiCValueParams *prm, int width, int height,
                                     const CambiMaskArgs *mask_args, CambiKernelOut *out);

typedef struct CambiState {
    VmafPicture pics[PICS_BUFFER_SIZE];
    VmafPicture mask_ring;
    VmafHighResSpeedupScale0 high_res_speedup_scale0;
    CambiCList clist;
    VmafPicture image_ring;
    VmafPicture resampled;
    bool use_resampled;
    uint16_t *source_buffer;
    unsigned enc_width;
    unsigned enc_height;
    unsigned enc_bitdepth;
    unsigned src_width;
    unsigned src_height;
    uint16_t window_size;
    uint16_t src_window_size;
    double topk;
    double cambi_topk;
    double tvi_threshold;
    double cambi_max_val;
    double cambi_vis_lum_threshold;
    uint16_t vlt_luma;
    uint16_t max_log_contrast;
    char *heatmaps_path;
    char *eotf;
    char *cambi_eotf;
    bool full_ref;
    int high_res_speedup;

    FILE *heatmaps_files[NUM_SCALES];
    bool heatmaps_path_held;
    uint16_t *heatmap_row;
    VmafCalcCValues calculate_c_values;
    CambiBuffers buffers;
    CambiCValueParams prm[2];
    CambiMaskArgs mask_args[2];
    uint16_t source_max;
    double pooling_topk;
    VmafDictionary *feature_name_dict;
} CambiState;

static const VmafOption options[] = {
    {
        .name = "cambi_max_val",
        .help = "maximum value allowed; larger values will be clipped to this value",
        .offset = offsetof(CambiState, cambi_max_val),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_CAMBI_MAX_VAL,
        .min = 0.0,
        .max = 1000.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "cmxv",
    },
    {
        .name = "enc_width",
        .help = "Encoding width",
        .offset = offsetof(CambiState, enc_width),
        .type = VMAF_OPT_TYPE_INT,
        .default_val.i = 0,
        .min = 144,
        .max = 7680,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "encw",
    },
    {
        .name = "enc_height",
        .help = "Encoding height",
        .offset = offsetof(CambiState, enc_height),
        .type = VMAF_OPT_TYPE_INT,
        .default_val.i = 0,
        .min = 144,
        .max = 7680,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "ench",
    },
    {
        .name = "enc_bitdepth",
        .help = "Encoding bitdepth",
        .offset = offsetof(CambiState, enc_bitdepth),
        .type = VMAF_OPT_TYPE_INT,
        .default_val.i = 0,
        .min = 6,
        .max = 16,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "encbd",
    },
    {
        .name = "src_width",
        .help = "Source width. Only used when full_ref=true.",
        .offset = offsetof(CambiState, src_width),
        .type = VMAF_OPT_TYPE_INT,
        .default_val.i = 0,
        .min = 320,
        .max = 7680,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "srcw",
    },
    {
        .name = "src_height",
        .help = "Source height. Only used when full_ref=true.",
        .offset = offsetof(CambiState, src_height),
        .type = VMAF_OPT_TYPE_INT,
        .default_val.i = 0,
        .min = 200,
        .max = 4320,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "srch",
    },
    {
        .name = "window_size",
        .help = "Window size to compute CAMBI: 65 corresponds to ~1 degree at 4k",
        .offset = offsetof(CambiState, window_size),
        .type = VMAF_OPT_TYPE_INT,
        .default_val.i = DEFAULT_CAMBI_WINDOW_SIZE,
        .min = 15,
        .max = 127,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "ws",
    },
    {
        .name = "topk",
        .help = "Ratio of pixels for the spatial pooling computation, must be 0 < topk <= 1.0",
        .offset = offsetof(CambiState, topk),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_CAMBI_TOPK_POOLING,
        .min = 0.0001,
        .max = 1.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "cambi_topk",
        .help = "Ratio of pixels for the spatial pooling computation, "
                "must be 0 < cambi_topk <= 1.0",
        .offset = offsetof(CambiState, cambi_topk),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_CAMBI_TOPK_POOLING,
        .min = 0.0001,
        .max = 1.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "ctpk",
    },
    {
        .name = "tvi_threshold",
        .help = "Visibilty threshold for luminance ΔL < tvi_threshold*L_mean",
        .offset = offsetof(CambiState, tvi_threshold),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_CAMBI_TVI,
        .min = 0.0001,
        .max = 1.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "tvit",
    },
    {
        .name = "cambi_vis_lum_threshold",
        .help = "Luminance value below which we assume any banding is not visible",
        .offset = offsetof(CambiState, cambi_vis_lum_threshold),
        .type = VMAF_OPT_TYPE_DOUBLE,
        .default_val.d = DEFAULT_CAMBI_VLT,
        .min = 0.0,
        .max = 300.0,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "vlt",
    },
    {
        .name = "max_log_contrast",
        .help = "Maximum contrast in log luma level (2^max_log_contrast) at 10-bits, "
                "e.g., 2 is equivalent to 4 luma levels at 10-bit and 1 luma level at 8-bit. "
                "From 0 to 5: default 2 is recommended for banding from compression.",
        .offset = offsetof(CambiState, max_log_contrast),
        .type = VMAF_OPT_TYPE_INT,
        .default_val.i = DEFAULT_CAMBI_MAX_LOG_CONTRAST,
        .min = 0,
        .max = 5,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "mlc",
    },
    {
        .name = "heatmaps_path",
        .help = "Path where heatmaps will be dumped.",
        .offset = offsetof(CambiState, heatmaps_path),
        .type = VMAF_OPT_TYPE_STRING,
        .default_val.s = NULL,
    },
    {
        .name = "full_ref",
        .help = "If true, CAMBI will be run in full-reference mode and will be "
                "computed on both the reference and distorted inputs",
        .offset = offsetof(CambiState, full_ref),
        .type = VMAF_OPT_TYPE_BOOL,
        .default_val.b = DEFAULT_CAMBI_FULL_REF_FLAG,
    },
    {
        .name = "eotf",
        .help = "Determines the EOTF used to compute the visibility thresholds. "
                "Possible values: ['bt1886', 'pq']. Default: 'bt1886'",
        .offset = offsetof(CambiState, eotf),
        .type = VMAF_OPT_TYPE_STRING,
        .default_val.s = DEFAULT_CAMBI_EOTF,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
    },
    {
        .name = "cambi_eotf",
        .help = "Determines the EOTF used to compute the visibility thresholds. "
                "Possible values: ['bt1886', 'pq']. Default: 'bt1886'. "
                "If both eotf and cambi_eotf are set, cambi_eotf takes precedence.",
        .offset = offsetof(CambiState, cambi_eotf),
        .type = VMAF_OPT_TYPE_STRING,
        .default_val.s = DEFAULT_CAMBI_EOTF,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "ceot",
    },
    {
        .name = "cambi_high_res_speedup",
        .help = "Speed up the processing by downsampling post spatial mask for resolutions >= 1080p. "
                "Min speed-up resolution possible values: [1080, 1440, 2160, 0]. Default: 0 (not applied)"
                "Note some loss of accuracy is expected with this speedup.",
        .offset = offsetof(CambiState, high_res_speedup),
        .type = VMAF_OPT_TYPE_INT,
        .default_val.i = DEFAULT_CAMBI_HIGH_RES_SPEEDUP,
        .min = 0,
        .max = CAMBI_4K_HEIGHT,
        .flags = VMAF_OPT_FLAG_FEATURE_PARAM,
        .alias = "hrs",
    },
    { 0 }
};

enum CambiTVIBisectFlag {
    CAMBI_TVI_BISECT_TOO_SMALL,
    CAMBI_TVI_BISECT_CORRECT,
    CAMBI_TVI_BISECT_TOO_BIG
};

static FORCE_INLINE int clip(int value, int low, int high) {
    return value < low ? low : (value > high ? high : value);
}

static bool tvi_condition(int sample, int diff, double tvi_threshold,
                          VmafLumaRange luma_range, VmafEOTF eotf) {
    double mean_luminance = vmaf_luminance_get_luminance(sample, luma_range, eotf);
    double diff_luminance = vmaf_luminance_get_luminance(sample + diff, luma_range, eotf);
    double delta_luminance = diff_luminance - mean_luminance;
    return (delta_luminance > tvi_threshold * mean_luminance);
}

static enum CambiTVIBisectFlag tvi_hard_threshold_condition(int sample, int diff, double tvi_threshold,
                                                            VmafLumaRange luma_range, VmafEOTF eotf) {
    bool condition;
    condition = tvi_condition(sample, diff, tvi_threshold, luma_range, eotf);
    if (!condition) return CAMBI_TVI_BISECT_TOO_BIG;

    condition = tvi_condition(sample + 1, diff, tvi_threshold, luma_range, eotf);
    if (condition) return CAMBI_TVI_BISECT_TOO_SMALL;

    return CAMBI_TVI_BISECT_CORRECT;
}

int get_tvi_for_diff(int diff, double tvi_threshold, int bitdepth, VmafLumaRange luma_range, VmafEOTF eotf) {
    enum CambiTVIBisectFlag tvi_bisect;
    const int max_val = (1 << bitdepth) - 1;

    int foot = luma_range.foot;
    int head = luma_range.head;
    head = head - diff - 1;

    tvi_bisect = tvi_hard_threshold_condition(foot, diff, tvi_threshold, luma_range, eotf);
    if (tvi_bisect == CAMBI_TVI_BISECT_TOO_BIG) return 0;
    if (tvi_bisect == CAMBI_TVI_BISECT_CORRECT) return foot;

    tvi_bisect = tvi_hard_threshold_condition(head, diff, tvi_threshold, luma_range, eotf);
    if (tvi_bisect == CAMBI_TVI_BISECT_TOO_SMALL) return max_val;
    if (tvi_bisect == CAMBI_TVI_BISECT_CORRECT) return head;

    // bisect
    while (1) {
        int mid = foot + (head - foot) / 2;
        tvi_bisect = tvi_hard_threshold_condition(mid, diff, tvi_threshold, luma_range, eotf);
        if (tvi_bisect == CAMBI_TVI_BISECT_TOO_BIG)
            head = mid;
        else if (tvi_bisect == CAMBI_TVI_BISECT_TOO_SMALL)
            foot = mid;
        else if (tvi_bisect == CAMBI_TVI_BISECT_CORRECT)
            return mid;
        else // Should never get here (todo: add assert)
            (void)0;
    }
}

int get_vlt_luma(double visibility_luminance_threshold, VmafLumaRange luma_range, VmafEOTF eotf) {
    // find the smallest luma value above the visibility_luminance_threshold
    uint16_t sample = luma_range.foot;
    while (vmaf_luminance_get_luminance(sample, luma_range, eotf) < visibility_luminance_threshold)
        sample++;
    return sample == luma_range.foot ? 0 : sample;
}

static FORCE_INLINE void adjust_window_size(uint16_t *window_size,
                                            unsigned input_width,
                                            unsigned input_height,
                                            bool high_res_speedup)
{
    // Adjustment weight: (input_width + input_height) / (CAMBI_4K_WIDTH + CAMBI_4K_HEIGHT)
    (*window_size) = (((*window_size) * (input_width+input_height)) / 375) >> 4;
    if (high_res_speedup) {
        (*window_size) = ((*window_size) + 1) >> 1;
    }
    // round up to odd
    *window_size |= 1;
}

int init_contrast_arrays(const uint16_t num_diffs, uint16_t **diffs_to_consider,
                         int **diffs_weights, int **all_diffs)
{
    *diffs_to_consider = aligned_malloc(ALIGN_CEIL(sizeof(uint16_t)) * num_diffs, 16);
    if (!(*diffs_to_consider)) return -ENOMEM;

    *diffs_weights = aligned_malloc(ALIGN_CEIL(sizeof(int)) * num_diffs, 32);
    if (!(*diffs_weights)) return -ENOMEM;

    *all_diffs = aligned_malloc(ALIGN_CEIL(sizeof(int)) * (2 * num_diffs + 1), 32);
    if (!(*all_diffs)) return -ENOMEM;

    for (int d = 0; d < num_diffs; d++) {
        (*diffs_to_consider)[d] = d + 1;
        (*diffs_weights)[d] = g_contrast_weights[d];
    }

    for (int d = -num_diffs; d <= num_diffs; d++)
        (*all_diffs)[d + num_diffs] = d;

    return 0;
}

static void increment_range(uint16_t *arr, int left, int right) {
    for (int i = left; i < right; i++) arr[i]++;
}

static void decrement_range(uint16_t *arr, int left, int right) {
    for (int i = left; i < right; i++) arr[i]--;
}

static FORCE_INLINE uint16_t ceil_log2(uint32_t num) {
    if (!num) return 0;

    uint32_t tmp = num - 1;
    uint16_t shift = 0;
    while (tmp > 0) {
        tmp >>= 1;
        shift += 1;
    }

    return shift;
}

static FORCE_INLINE uint16_t get_mask_index(unsigned input_width, unsigned input_height,
                                                   uint16_t filter_size) {
    uint32_t shifted_wh = (input_width >> 6) * (input_height >> 6);
    return (filter_size * filter_size + 3 * (ceil_log2(shifted_wh) - 11) - 1)>>1;
}

#ifdef _WIN32
    #define PATH_SEPARATOR '\\'
#else
    #define PATH_SEPARATOR '/'
#endif

/*
 * With n_threads > 1, the feature extractor pool creates its cambi contexts
 * lazily, after earlier contexts may already have written heatmap frames. All
 * contexts with the same heatmaps_path share the heatmap files, so only the
 * first one to open them truncates; the others open them for update.
 */
typedef struct HeatmapsPathRef {
    char *path;
    unsigned ref_cnt;
    struct HeatmapsPathRef *next;
} HeatmapsPathRef;

static pthread_mutex_t heatmaps_lock = PTHREAD_MUTEX_INITIALIZER;
static HeatmapsPathRef *heatmaps_paths = NULL;

static int heatmaps_path_ref(const char *path, bool *first)
{
    int err = 0;
    pthread_mutex_lock(&heatmaps_lock);
    HeatmapsPathRef *ref = heatmaps_paths;
    while (ref && strcmp(ref->path, path))
        ref = ref->next;
    *first = !ref;
    if (!ref) {
        ref = malloc(sizeof(*ref));
        if (!ref) {
            err = -ENOMEM;
            goto unlock;
        }
        ref->path = strdup(path);
        if (!ref->path) {
            free(ref);
            err = -ENOMEM;
            goto unlock;
        }
        ref->ref_cnt = 0;
        ref->next = heatmaps_paths;
        heatmaps_paths = ref;
    }
    ref->ref_cnt++;
unlock:
    pthread_mutex_unlock(&heatmaps_lock);
    return err;
}

static void heatmaps_path_unref(const char *path)
{
    pthread_mutex_lock(&heatmaps_lock);
    HeatmapsPathRef **ref = &heatmaps_paths;
    while (*ref && strcmp((*ref)->path, path))
        ref = &(*ref)->next;
    if (*ref && !--(*ref)->ref_cnt) {
        HeatmapsPathRef *unused = *ref;
        *ref = unused->next;
        free(unused->path);
        free(unused);
    }
    pthread_mutex_unlock(&heatmaps_lock);
}

static int init_heatmaps(CambiState *s) {
    if (!s->heatmaps_path) return 0;

    if (mkdirp(s->heatmaps_path, 0770)) {
        vmaf_log(VMAF_LOG_LEVEL_ERROR,
                 "cambi: could not create heatmaps_path: %s\n", s->heatmaps_path);
        return -EINVAL;
    }

    s->heatmap_row = aligned_malloc(ALIGN_CEIL(s->enc_width * sizeof(uint16_t)), 32);
    if (!s->heatmap_row) return -ENOMEM;

    bool first;
    int err = heatmaps_path_ref(s->heatmaps_path, &first);
    if (err) return err;
    s->heatmaps_path_held = true;

    char path[1024] = { 0 };
    int scaled_w = s->enc_width;
    int scaled_h = s->enc_height;
    for (int scale = 0; scale < NUM_SCALES; scale++) {
        snprintf(path, sizeof(path), "%s%ccambi_heatmap_scale_%d_%dx%d_16b.gray",
                 s->heatmaps_path, PATH_SEPARATOR, scale, scaled_w, scaled_h);
        s->heatmaps_files[scale] = fopen(path, first ? "wb" : "r+b");
        if (!s->heatmaps_files[scale]) {
            vmaf_log(VMAF_LOG_LEVEL_ERROR,
                     "cambi: could not open heatmaps_path: %s\n", path);
            return -EINVAL;
        }
        scaled_w = (scaled_w + 1) >> 1;
        scaled_h = (scaled_h + 1) >> 1;
    }

    return 0;
}

static int init_picture_params(CambiState *s, unsigned bpc, unsigned w, unsigned h) {
    if (s->enc_bitdepth == 0) s->enc_bitdepth = bpc;

    if (s->enc_width == 0 || s->enc_height == 0) {
        s->enc_width = w;
        s->enc_height = h;
    }

    if (s->src_width == 0 || s->src_height == 0) {
        s->src_width = w;
        s->src_height = h;
    }

    if (s->enc_height > h || s->enc_width > w) {
        s->enc_width = w;
        s->enc_height = h;
    }

    if (s->enc_width < CAMBI_MIN_WIDTH_HEIGHT && s->enc_height < CAMBI_MIN_WIDTH_HEIGHT) {
        vmaf_log(VMAF_LOG_LEVEL_ERROR,
                 "cambi: the encoded size %dx%d is too small, "
                 "the width or the height must be at least %d\n",
                 s->enc_width, s->enc_height, CAMBI_MIN_WIDTH_HEIGHT);
        return -EINVAL;
    }

    if (s->src_width < CAMBI_MIN_WIDTH_HEIGHT && s->src_height < CAMBI_MIN_WIDTH_HEIGHT) {
        vmaf_log(VMAF_LOG_LEVEL_ERROR,
                 "cambi: the source size %dx%d is too small, "
                 "the width or the height must be at least %d\n",
                 s->src_width, s->src_height, CAMBI_MIN_WIDTH_HEIGHT);
        return -EINVAL;
    }

    if ((s->src_width > s->enc_width && s->src_height < s->enc_height) ||
        (s->src_width < s->enc_width && s->src_height > s->enc_height)) {
        vmaf_log(VMAF_LOG_LEVEL_ERROR,
                 "cambi: the source size %dx%d and the encoded size %dx%d "
                 "must not be larger in one dimension and smaller in the other\n",
                 s->src_width, s->src_height, s->enc_width, s->enc_height);
        return -EINVAL;
    }

    return 0;
}

static int init_scales(CambiState *s, int alloc_w, int alloc_h) {
    int err = 0;

    int threshold;
    switch (s->high_res_speedup) {
        case 1080: threshold = CAMBI_HIGH_RES_SPEEDUP_THRESHOLD_1080p; break;
        case 1440: threshold = CAMBI_HIGH_RES_SPEEDUP_THRESHOLD_1440p; break;
        case 2160: threshold = CAMBI_HIGH_RES_SPEEDUP_THRESHOLD_2160p; break;
        default:   threshold = INT_MAX;
    }
    const int enc_pix = s->enc_width * s->enc_height;
    if (enc_pix < threshold) s->high_res_speedup = 0;

    s->src_window_size = s->window_size;
    adjust_window_size(&s->window_size, s->enc_width, s->enc_height,
                       s->high_res_speedup);
    adjust_window_size(&s->src_window_size, s->src_width, s->src_height,
                       s->high_res_speedup);
    int max_window = MAX(s->window_size, s->src_window_size);
    if (max_window * max_window >= CAMBI_RECIPROCAL_LUT_SIZE) {
        vmaf_log(VMAF_LOG_LEVEL_ERROR,
                 "cambi: window_size %d too large for reciprocal LUT\n", max_window);
        return -EINVAL;
    }

    for (unsigned i = 0; i < PICS_BUFFER_SIZE; i++) {
        const unsigned w_i = (alloc_w + 1) >> 1;
        const unsigned h_i = (alloc_h + 1) >> 1;
        err |= vmaf_picture_alloc(&s->pics[i], VMAF_PIX_FMT_YUV400P, 10, w_i, h_i);
    }
    if (err) return err;

    if (!s->high_res_speedup) {
        unsigned ring_rows = 1;
        while (ring_rows < (unsigned)max_window + 8) ring_rows <<= 1;
        err = vmaf_picture_alloc(&s->mask_ring, VMAF_PIX_FMT_YUV400P, 10, alloc_w, ring_rows);
        if (err) return err;
        err = vmaf_picture_alloc(&s->image_ring, VMAF_PIX_FMT_YUV400P, 10, alloc_w, ring_rows);
        if (err) return err;
    } else {
        err = vmaf_picture_alloc(&s->mask_ring, VMAF_PIX_FMT_YUV400P, 10, alloc_w, 1);
        if (err) return err;
    }

    const size_t clist_capacity = s->high_res_speedup ?
        (size_t)((alloc_w + 1) >> 1) * ((alloc_h + 1) >> 1) : (size_t)alloc_w * alloc_h;
    s->clist.idx = aligned_malloc(ALIGN_CEIL((clist_capacity + 8) * sizeof(uint32_t)), 32);
    s->clist.val = aligned_malloc(ALIGN_CEIL((clist_capacity + 8) * sizeof(float)), 32);
    if (!s->clist.idx || !s->clist.val) return -ENOMEM;

    return 0;
}

static int close_cambi(VmafFeatureExtractor *fex) {
    CambiState *s = fex->priv;

    int err = 0;
    for (unsigned i = 0; i < PICS_BUFFER_SIZE; i++)
        err |= vmaf_picture_unref(&s->pics[i]);
    err |= vmaf_picture_unref(&s->mask_ring);
    if (!s->high_res_speedup)
        err |= vmaf_picture_unref(&s->image_ring);
    aligned_free(s->source_buffer);
    if (s->use_resampled)
        err |= vmaf_picture_unref(&s->resampled);

    aligned_free(s->buffers.tvi_for_diff);
    aligned_free(s->clist.idx);
    aligned_free(s->clist.val);
    aligned_free(s->buffers.c_values_histograms);
    aligned_free(s->buffers.mask_dp);
    aligned_free(s->buffers.filter_mode_buffer);
    aligned_free(s->buffers.diffs_to_consider);
    aligned_free(s->buffers.diff_weights);
    aligned_free(s->buffers.all_diffs);

    aligned_free(s->heatmap_row);
    if (s->heatmaps_path) {
        for (int scale = 0; scale < NUM_SCALES; scale++) {
            if (s->heatmaps_files[scale]) fclose(s->heatmaps_files[scale]);
        }
        if (s->heatmaps_path_held) heatmaps_path_unref(s->heatmaps_path);
    }

    if (s->feature_name_dict)
        vmaf_dictionary_free(&s->feature_name_dict);

    return err;
}

static void init_c_value_params(const CambiState *s, CambiCValueParams *prm, uint16_t window_size) {
    *prm = (CambiCValueParams) {
        .window_size = window_size,
        .num_diffs = 1 << s->max_log_contrast,
        .vlt_luma = s->vlt_luma,
        .v_band_base = s->buffers.v_band_base,
        .v_band_size = s->buffers.v_band_size,
        .tvi_for_diff = s->buffers.tvi_for_diff,
        .diff_weights = s->buffers.diff_weights,
        .all_diffs = s->buffers.all_diffs,
        .histograms = s->buffers.c_values_histograms,
        .filter_mode_buffer = s->buffers.filter_mode_buffer,
    };
}

static void init_mask_args(CambiState *s, CambiMaskArgs *args, unsigned width, unsigned height) {
    *args = (CambiMaskArgs) {
        .dp = s->buffers.mask_dp,
        .mask_index = get_mask_index(width, height, MASK_FILTER_SIZE),
        .source_dither = s->enc_bitdepth < 10,
        .source_buffer = s->source_buffer,
        .source_max = &s->source_max,
    };
}

static int init(VmafFeatureExtractor *fex, enum VmafPixelFormat pix_fmt,
                unsigned bpc, unsigned w, unsigned h) {
    (void)pix_fmt;

    int err = 0;
    CambiState *s = fex->priv;

    s->feature_name_dict =
        vmaf_feature_name_dict_from_provided_features(fex->provided_features, fex->options, s);
    if (!s->feature_name_dict) return -ENOMEM;

    err = init_picture_params(s, bpc, w, h);
    if (err) goto fail;

    s->calculate_c_values = calculate_c_values;
    s->high_res_speedup_scale0 = high_res_speedup_scale0;

#if ARCH_X86
    unsigned flags = vmaf_get_cpu_flags();
    if (flags & VMAF_X86_CPU_FLAG_AVX2) {
        s->calculate_c_values = calculate_c_values_avx2;
        s->high_res_speedup_scale0 = high_res_speedup_scale0_avx2;
    }
#endif

    s->use_resampled =
        s->enc_width != w || s->enc_height != h ||
        (s->full_ref && (s->src_width != w || s->src_height != h));

    int alloc_w = s->full_ref ? MAX(s->src_width, s->enc_width) : s->enc_width;
    int alloc_h = s->full_ref ? MAX(s->src_height, s->enc_height) : s->enc_height;

    if (s->use_resampled) {
        err = vmaf_picture_alloc(&s->resampled, VMAF_PIX_FMT_YUV400P,
                                 bpc, alloc_w, alloc_h);
        if (err) goto fail;
    }

    err = init_scales(s, alloc_w, alloc_h);
    if (err) goto fail;

    const int num_diffs = 1 << s->max_log_contrast;
    init_contrast_arrays(num_diffs, &s->buffers.diffs_to_consider,
                         &s->buffers.diff_weights, &s->buffers.all_diffs);

    VmafLumaRange luma_range;
    err = vmaf_luminance_init_luma_range(&luma_range, 10, VMAF_PIXEL_RANGE_LIMITED);
    if (err) goto fail;

    VmafEOTF eotf;
    const char *effective_eotf =
        !strcmp(s->cambi_eotf, DEFAULT_CAMBI_EOTF) ? s->eotf : s->cambi_eotf;
    err = vmaf_luminance_init_eotf(&eotf, effective_eotf);
    if (err) {
        vmaf_log(VMAF_LOG_LEVEL_ERROR,
                 "cambi: could not initialize the EOTF \"%s\"\n", effective_eotf);
        goto fail;
    }

    s->buffers.tvi_for_diff = aligned_malloc(ALIGN_CEIL(sizeof(uint16_t)) * num_diffs, 16);
    if (!s->buffers.tvi_for_diff) { err = -ENOMEM; goto fail; }
    for (int d = 0; d < num_diffs; d++) {
        s->buffers.tvi_for_diff[d] = num_diffs +
            get_tvi_for_diff(s->buffers.diffs_to_consider[d], s->tvi_threshold, 10,
                             luma_range, eotf);
    }

    s->vlt_luma = get_vlt_luma(s->cambi_vis_lum_threshold, luma_range, eotf);
    s->pooling_topk = s->topk != DEFAULT_CAMBI_TOPK_POOLING ? s->topk : s->cambi_topk;

    const size_t source_row_samples = (size_t)((alloc_w + 31) & ~31);
    s->source_buffer = aligned_malloc(
        ALIGN_CEIL(CAMBI_SOURCE_BUFFER_ROWS * source_row_samples * sizeof(uint16_t)), 32);
    if (!s->source_buffer) { err = -ENOMEM; goto fail; }

    const int v_lo_signed = (int)s->vlt_luma - 3 * (int)num_diffs + 1;
    s->buffers.v_band_base = v_lo_signed > 0 ? (uint16_t)v_lo_signed : 0;
    s->buffers.v_band_size = s->buffers.tvi_for_diff[num_diffs - 1] + 1 - s->buffers.v_band_base;
    s->buffers.c_values_histograms = aligned_malloc(
        ALIGN_CEIL(alloc_w * (s->buffers.v_band_size + 1) * sizeof(uint16_t)), 32);
    if (!s->buffers.c_values_histograms) { err = -ENOMEM; goto fail; }

    const size_t dp_size =
        (size_t)(alloc_w + MASK_FILTER_SIZE) * (MASK_FILTER_SIZE + 1) * sizeof(uint32_t);
    s->buffers.mask_dp = aligned_malloc(ALIGN_CEIL(dp_size), 32);
    if (!s->buffers.mask_dp) { err = -ENOMEM; goto fail; }
    s->buffers.filter_mode_buffer = aligned_malloc(ALIGN_CEIL(3 * alloc_w * sizeof(uint16_t)), 32);
    if (!s->buffers.filter_mode_buffer) { err = -ENOMEM; goto fail; }

    err = init_heatmaps(s);
    if (err) goto fail;

    init_c_value_params(s, &s->prm[0], s->window_size);
    init_mask_args(s, &s->mask_args[0], s->enc_width, s->enc_height);

    init_c_value_params(s, &s->prm[1], s->src_window_size);
    init_mask_args(s, &s->mask_args[1], s->src_width, s->src_height);

    return 0;

fail:
    close_cambi(fex);
    return err;
}

static bool valid_input(int bpc, uint16_t max_seen) {
    if (bpc >= 16 || max_seen <= (1u << bpc) - 1) return true;
    vmaf_log(VMAF_LOG_LEVEL_ERROR,
             "Invalid input. The input contains values greater than %d, "
             "which exceeds the maximum value for a %d-bit depth format.",
             (1 << bpc) - 1, bpc);
    return false;
}

static double average_topk_elements(const float *arr, int topk_elements) {
    double sum = 0;
    for (int i = 0; i < topk_elements; i++)
        sum += arr[i];
    return (double)sum / topk_elements;
}

static void quick_select(float *arr, int n, int k) {
    if (n == k) return;
    int left = 0;
    int right = n - 1;
    while (left < right) {
        float pivot = arr[k];
        int i = left;
        int j = right;
        do {
            while (arr[i] > pivot) i++;
            while (arr[j] < pivot) j--;
            if (i <= j) {
                SWAP_FLOATS(arr[i], arr[j]);
                i++;
                j--;
            }
        } while (i <= j);
        if (j < k) left = i;
        if (k < i) right = j;
    }
}

static FORCE_INLINE uint16_t get_pixels_in_window(uint16_t window_length) {
    uint16_t odd_length = 2 * (window_length >> 1) + 1;
    return odd_length * odd_length;
}

static FORCE_INLINE double weight_scores_per_scale(double *scores_per_scale, uint16_t normalization) {
    double score = 0.0;
    for (unsigned scale = 0; scale < NUM_SCALES; scale++)
        score += (scores_per_scale[scale] * g_scale_weights[scale]);

    return score / normalization;
}

static void dump_c_values(FILE *heatmaps_files[], uint16_t *to_write, const CambiCList *list, int width, int height, int scale,
                          int window_size, const uint16_t num_diffs, const int *diff_weights, int index) {
    int max_diff_weight = diff_weights[0];
    for (int i = 0; i < num_diffs; i++) {
        if (diff_weights[i] > max_diff_weight) {
            max_diff_weight = diff_weights[i];
        }
    }
    int max_c_value = max_diff_weight * window_size * window_size / 4;
    int max_16bit_value = (1 << 16) - 1;
    double scaling_value = (double)max_16bit_value / max_c_value;
    FILE *file = heatmaps_files[scale];
    uint32_t k = 0;
    for (int i = 0; i < height; i++) {
        memset(to_write, 0, width * sizeof(uint16_t));
        for (; k < list->count && list->idx[k] < (uint32_t)(i + 1) * (uint32_t)width; k++)
            to_write[list->idx[k] - (uint32_t)i * (uint32_t)width] = (uint16_t)(scaling_value * list->val[k]);
        ptrdiff_t offset = (index * height + i) * width * sizeof(uint16_t);
        fseek(file, offset, SEEK_SET);
        fwrite((void*)to_write, sizeof(uint16_t), width, file);
    }
}

double spatial_pooling_list(CambiCList *list, double topk, unsigned width, unsigned height) {
    const int num_elements = height * width;
    const int k = clip(topk * num_elements, 1, num_elements);
    const uint32_t main_end = (uint32_t)num_elements & ~7u;

    if (list->count <= (unsigned)k) {
        double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t i = 0; i < list->count; i++) {
            const uint32_t p = list->idx[i];
            acc[p < main_end ? (p & 7) : 0] += list->val[i];
        }
        const double sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        return sum / k;
    }

    quick_select(list->val, (int)list->count, k);
    return average_topk_elements(list->val, k);
}

static void source_convert_row(SourceState *ss, int row, uint16_t *dst) {
    const int width = ss->width;
    uint16_t max_val_seen = ss->max_val_seen;
    if (ss->bpc <= 8) {
        const uint8_t *src = ss->data + (ptrdiff_t)row * ss->stride;
        const int shift = 10 - ss->bpc;
        for (int j = 0; j < width; j++) {
            const uint16_t v = src[j];
            max_val_seen = MAX(max_val_seen, v);
            dst[j] = (uint16_t)(MIN(v, ss->max_val) << shift);
        }
    } else {
        const uint16_t *src = (const uint16_t *)(ss->data + (ptrdiff_t)row * ss->stride);
        if (ss->bpc <= 10) {
            const int shift = 10 - ss->bpc;
            for (int j = 0; j < width; j++) {
                const uint16_t v = src[j];
                max_val_seen = MAX(max_val_seen, v);
                dst[j] = (uint16_t)(MIN(v, ss->max_val) << shift);
            }
        } else {
            const int shift = ss->bpc - 10;
            for (int j = 0; j < width; j++) {
                const uint16_t v = src[j];
                max_val_seen = MAX(max_val_seen, v);
                dst[j] = (uint16_t)((MIN(v, ss->max_val) + (1 << (shift - 1))) >> shift);
            }
        }
    }
    ss->max_val_seen = max_val_seen;
}

static void source_run(SourceState *ss, int upto) {
    if (upto > ss->height - 1) upto = ss->height - 1;
    const int width = ss->width;
    for (int r = ss->next_row; r <= upto; r++) {
        uint16_t *out = ss->ring + (size_t)(r & (CAMBI_SOURCE_RING_ROWS - 1)) * ss->ring_stride;
        if (!ss->dither) {
            source_convert_row(ss, r, out);
            continue;
        }
        const uint16_t *a = ss->raw[0], *b = ss->raw[1];
        source_convert_row(ss, r, ss->raw[0]);
        if (r < ss->height - 1) {
            source_convert_row(ss, r + 1, ss->raw[1]);
            for (int j = 0; j < width - 1; j++)
                out[j] = (uint16_t)((a[j] + a[j + 1] + b[j] + b[j + 1]) >> 2);
            out[width - 1] = (uint16_t)((a[width - 1] + b[width - 1]) >> 1);
        } else {
            for (int j = 0; j < width - 1; j++)
                out[j] = (uint16_t)((a[j] + a[j + 1]) >> 1);
            out[width - 1] = a[width - 1];
        }
    }
    if (upto + 1 > ss->next_row) ss->next_row = upto + 1;
}

static void filter_mode_run(FilterModeState *st, int upto) {
    if (upto > st->height - 1) upto = st->height - 1;
    const unsigned srm = st->src_row_mask, drm = st->row_mask;
    const bool copy_borders = st->src != st->data;
    const int width = st->width;

    for (int i = st->next_i; i <= upto; i++) {
        const uint16_t *srow = &st->src[(ptrdiff_t)((unsigned)i & srm) * st->src_stride];
        if (copy_borders && (i == 0 || i == st->height - 1))
            memcpy(&st->data[(ptrdiff_t)((unsigned)i & drm) * st->stride], srow, width * sizeof(uint16_t));
        st->buffer[st->curr_line * width + 0] = srow[0];
        for (int j = 1; j < width - 1; j++)
            st->buffer[st->curr_line * width + j] = mode3(srow[j - 1], srow[j], srow[j + 1]);
        st->buffer[st->curr_line * width + width - 1] = srow[width - 1];

        if (i > 1) {
            uint16_t *drow =
                &st->data[(ptrdiff_t)((unsigned)(i - 1) & drm) * st->stride];
            for (int j = 0; j < width; j++) {
                drow[j] =
                    mode3(st->buffer[0 * width + j], st->buffer[1 * width + j],
                          st->buffer[2 * width + j]);
            }
        }
        st->curr_line = (st->curr_line + 1 == 3 ? 0 : st->curr_line + 1);
    }

    if (upto + 1 > st->next_i) st->next_i = upto + 1;
}

static void spatial_mask_row(SpatialMaskState *st, int i, bool output) {
    const int width = st->width, pad = st->pad;
    uint8_t *dbuf = st->dbuf;
    uint8_t *hrow = st->ring + (size_t)(i % MASK_FILTER_SIZE) * width;
    uint8_t *vsum = st->vsum;
    uint16_t *mrow = output ?
        &st->mask[(ptrdiff_t)(((unsigned)(i - pad)) & st->mask_row_mask) * st->mask_stride] : NULL;

    if (i < st->height) {
        const uint16_t *cur = &st->image[(ptrdiff_t)((unsigned)i & st->image_row_mask) * st->stride];
        const uint16_t *nxt = &st->image[(ptrdiff_t)((unsigned)(i + 1) & st->image_row_mask) * st->stride];
        const bool last_row = i == st->height - 1;
        for (int j = 0; j < width; j++) {
            const bool horiz = j == width - 1 || cur[j] == cur[j + 1];
            const bool vert = last_row || cur[j] == nxt[j];
            dbuf[pad + j] = (uint8_t)(horiz && vert);
        }
    } else {
        memset(&dbuf[pad], 0, width);
    }

    for (int j = 0; j < width; j++) {
        unsigned h = 0;
        for (int k = 0; k < MASK_FILTER_SIZE; k++) h += dbuf[j + k];
        const uint8_t old = hrow[j];
        hrow[j] = (uint8_t)h;
        const uint8_t v = (uint8_t)(vsum[j] + h - old);
        vsum[j] = v;
        if (output) mrow[j] = (uint16_t)(v > st->mask_index);
    }
}

static inline void decimate_row(const uint16_t *src, uint16_t *dst, unsigned width) {
    for (unsigned j = 0; j < width; j++) dst[j] = src[2 * j];
}

static void calculate_c_values_row(const CambiWindow *w, const CambiCValueParams *prm, int row, CambiCList *list) {
    const uint16_t *image_row = &w->image[((unsigned)row & w->image_row_mask) * w->stride];
    const uint16_t *mask_row = &w->mask[((unsigned)row & w->mask_row_mask) * w->stride];

    for (int col = 0; col < w->width; col++) {
        if (col + 4 <= w->width && !(col & 3)) {
            uint64_t m4;
            memcpy(&m4, &mask_row[col], sizeof(m4));
            if (!m4) { col += 3; continue; }
        }
        const float res = calculate_c_value_pixel(w, prm, image_row, mask_row, col);
        if (res != 0.0f) {
            list->idx[list->count] = (uint32_t)row * (uint32_t)w->width + (uint32_t)col;
            list->val[list->count] = res;
            list->count++;
        }
    }
}

void calculate_c_values(VmafPicture *pic, const VmafPicture *mask_pic,
                        const CambiCValueParams *prm, int width, int height,
                        const CambiMaskArgs *mask_args, CambiKernelOut *out) {
    SourceState ss;
    if (mask_args) {
        source_init(&ss, mask_args->source, mask_args->source_dither,
                    mask_args->source_buffer, width, height);
    }

    FilterModeState fm;
    filter_mode_init(&fm, pic, mask_args ? &ss : NULL, width,
                     height, prm->filter_mode_buffer);

    SpatialMaskState ms_state;
    SpatialMaskState *ms = mask_args ? &ms_state : NULL;
    if (ms) spatial_mask_init(ms, mask_pic, mask_args, &ss, width, height);

    const int mask_ahead = MASK_FILTER_SIZE >> 1;
    int dec_next = 0;

    const CambiWindow w = {
        .histograms = prm->histograms,
        .image = pic->data[0],
        .mask = mask_pic->data[0],
        .stride = pic->stride[0] >> 1,
        .image_row_mask = ring_mask(pic),
        .mask_row_mask = ring_mask(mask_pic),
        .width = width,
        .pad_size = prm->window_size >> 1,
        .v_band_base = prm->v_band_base,
        .v_band_size = prm->v_band_size,
    };
    const int pad_size = w.pad_size;

    memset(prm->histograms, 0, width * (prm->v_band_size + 1) * sizeof(uint16_t));

    for (int i = 0; i < pad_size; i++) {
        if (ms) spatial_mask_advance(ms, i + mask_ahead);
        filter_mode_run(&fm, i + 1);
        for (int j = 0; j < pad_size; j++)
            update_histogram_add_edge_first_pass(&w, i, j);
        for (int j = pad_size; j < width - pad_size - 1; j++)
            update_histogram_add_first_pass(&w, i, j);
        for (int j = MAX(width - pad_size - 1, pad_size); j < width; j++)
            update_histogram_add_edge_first_pass(&w, i, j);
    }

    for (int i = 0; i < pad_size + 1; i++) {
        if (ms) spatial_mask_advance(ms, i + pad_size + mask_ahead);
        filter_mode_run(&fm, i + pad_size + 1);
        if (i + pad_size < height) {
            for (int j = 0; j < pad_size; j++)
                update_histogram_add_edge(&w, i, j);
            for (int j = pad_size; j < width - pad_size - 1; j++)
                update_histogram_add(&w, i, j);
            for (int j = MAX(width - pad_size - 1, pad_size); j < width; j++)
                update_histogram_add_edge(&w, i, j);
        }
        calculate_c_values_row(&w, prm, i, out->list);
        if (out->decimate) decimate(out->decimate, &dec_next, pic, mask_pic, &fm, ms, height, i - pad_size);
    }

    for (int i = pad_size + 1; i < height - pad_size; i++) {
        if (ms) spatial_mask_advance(ms, i + pad_size + mask_ahead);
        filter_mode_run(&fm, i + pad_size + 1);
        for (int j = 0; j < pad_size; j++)
            uh_slide_edge(&w, i, j);
        for (int j = pad_size; j < width - pad_size - 1; j++)
            uh_slide(&w, i, j);
        for (int j = MAX(width - pad_size - 1, pad_size); j < width; j++)
            uh_slide_edge(&w, i, j);
        calculate_c_values_row(&w, prm, i, out->list);
        if (out->decimate) decimate(out->decimate, &dec_next, pic, mask_pic, &fm, ms, height, i - pad_size);
    }

    for (int i = height - pad_size; i < height; i++) {
        if (i - pad_size - 1 >= 0) {
            for (int j = 0; j < pad_size; j++)
                update_histogram_subtract_edge(&w, i, j);
            for (int j = pad_size; j < width - pad_size - 1; j++)
                update_histogram_subtract(&w, i, j);
            for (int j = MAX(width - pad_size - 1, pad_size); j < width; j++)
                update_histogram_subtract_edge(&w, i, j);
        }
        calculate_c_values_row(&w, prm, i, out->list);
        if (out->decimate) decimate(out->decimate, &dec_next, pic, mask_pic, &fm, ms, height, i - pad_size);
    }

    if (ms) spatial_mask_advance(ms, height + (MASK_FILTER_SIZE >> 1) - 1);
    filter_mode_run(&fm, height - 1);

    if (out->decimate) decimate(out->decimate, &dec_next, pic, mask_pic, &fm, ms, height, height);

    if (mask_args && mask_args->source_max && ss.max_val_seen > *mask_args->source_max)
        *mask_args->source_max = ss.max_val_seen;
}

void high_res_speedup_scale0(const CambiMaskArgs *mask_args, VmafPicture *mask_ring,
                             VmafPicture *out_image, VmafPicture *out_mask,
                             int width, int height, unsigned out_width, unsigned out_height) {
    SourceState ss;
    source_init(&ss, mask_args->source, mask_args->source_dither, mask_args->source_buffer, width, height);
    SpatialMaskState ms;
    spatial_mask_init(&ms, mask_ring, mask_args, &ss, width, height);

    const uint16_t *mask_src = mask_ring->data[0];
    const unsigned mask_rm = ring_mask(mask_ring);
    const ptrdiff_t mask_src_stride = mask_ring->stride[0] >> 1;
    uint16_t *dst_img = out_image->data[0];
    uint16_t *dst_mask = out_mask->data[0];
    const ptrdiff_t dst_stride = out_image->stride[0] >> 1;
    const ptrdiff_t dst_mask_stride = out_mask->stride[0] >> 1;

    for (unsigned j = 0; j < out_height; j++) {
        const int r = 2 * (int)j;
        spatial_mask_advance(&ms, r + ms.pad);
        decimate_row(&ss.ring[(size_t)(r & (CAMBI_SOURCE_RING_ROWS - 1)) * ss.ring_stride],
                     &dst_img[j * dst_stride], out_width);
        decimate_row(&mask_src[(ptrdiff_t)((unsigned)r & mask_rm) * mask_src_stride],
                     &dst_mask[j * dst_mask_stride], out_width);
    }

    if (mask_args->source_max && ss.max_val_seen > *mask_args->source_max)
        *mask_args->source_max = ss.max_val_seen;
}

static void resample_nearest(const VmafPicture *in, VmafPicture *out, unsigned out_w, unsigned out_h) {
    const float ratio_x = (float)in->w[0] / out_w;
    const float ratio_y = (float)in->h[0] / out_h;
    const float start_x = ratio_x / 2 - 0.5;
    const float start_y = ratio_y / 2 - 0.5;
    const bool hbd = in->bpc > 8;
    const ptrdiff_t stride = in->stride[0] >> hbd;
    const ptrdiff_t out_stride = out->stride[0] >> hbd;

    float y = start_y;
    for (unsigned i = 0; i < out_h; i++) {
        const unsigned ori_y = (int)(y + 0.5);
        float x = start_x;
        if (hbd) {
            const uint16_t *src = (const uint16_t *)in->data[0] + ori_y * stride;
            uint16_t *dst = (uint16_t *)out->data[0] + i * out_stride;
            for (unsigned j = 0; j < out_w; j++, x += ratio_x) dst[j] = src[(unsigned)(int)(x + 0.5)];
        } else {
            const uint8_t *src = (const uint8_t *)in->data[0] + ori_y * stride;
            uint8_t *dst = (uint8_t *)out->data[0] + i * out_stride;
            for (unsigned j = 0; j < out_w; j++, x += ratio_x) dst[j] = src[(unsigned)(int)(x + 0.5)];
        }
        y += ratio_y;
    }
    out->w[0] = out_w;
    out->h[0] = out_h;
}

static int cambi_score(CambiState *s, const VmafPicture *source, bool is_src, int index,
                       double *score) {
    VmafPicture *mask_ring = s->high_res_speedup ? NULL : &s->mask_ring;
    VmafPicture *image_ring = s->high_res_speedup ? NULL : &s->image_ring;
    const CambiCValueParams *prm = &s->prm[is_src];
    CambiMaskArgs *mask_args = &s->mask_args[is_src];
    const int width = is_src ? s->src_width : s->enc_width;
    const int height = is_src ? s->src_height : s->enc_height;

    double scores_per_scale[NUM_SCALES];
    VmafPicture *image = image_ring ? image_ring : &s->pics[0];
    VmafPicture *mask = mask_ring ? mask_ring : &s->pics[1];

    int scaled_width = width;
    int scaled_height = height;

    mask_args->source = source;
    s->source_max = 0;

    if (s->high_res_speedup) {
        s->high_res_speedup_scale0(mask_args, &s->mask_ring, image,
                                   mask, width, height, (width + 1) >> 1,
                                   (height + 1) >> 1);
    }

    for (unsigned scale = 0; scale < NUM_SCALES; scale++) {
        if (scale > 0 || s->high_res_speedup) {
            scaled_width = (scaled_width + 1) >> 1;
            scaled_height = (scaled_height + 1) >> 1;
        }

        const bool from_rings = image_ring && scale == 0;
        const CambiDecimateOut decimate_out = {
            .image = from_rings ? &s->pics[0] : image,
            .mask = from_rings ? &s->pics[1] : mask,
            .width = (scaled_width + 1) >> 1,
            .height = (scaled_height + 1) >> 1,
        };
        s->clist.count = 0;

        const bool has_next = scale + 1 < NUM_SCALES;

        CambiKernelOut kernel_out = {
            .decimate = has_next ? &decimate_out : NULL,
            .list = &s->clist,
        };
        s->calculate_c_values(image, mask, prm, scaled_width, scaled_height,
                              (!s->high_res_speedup && scale == 0) ? mask_args : NULL,
                              &kernel_out);
        if (has_next) {
            image = decimate_out.image;
            mask = decimate_out.mask;
        }

        if (s->heatmaps_path && !is_src) {
            dump_c_values(s->heatmaps_files, s->heatmap_row, &s->clist,
                          scaled_width, scaled_height, scale, prm->window_size,
                          prm->num_diffs, prm->diff_weights, index);
        }

        scores_per_scale[scale] =
            spatial_pooling_list(&s->clist, s->pooling_topk, scaled_width, scaled_height);

        if (scale == 0 && !valid_input(source->bpc, s->source_max))
            return -EINVAL;
    }

    uint16_t pixels_in_window = get_pixels_in_window(prm->window_size);
    *score = weight_scores_per_scale(scores_per_scale, pixels_in_window);
    return 0;
}

static int preprocess_and_extract_cambi(CambiState *s, VmafPicture *pic, double *score,
                                        bool is_src, int index) {
    int width = is_src ? s->src_width : s->enc_width;
    int height = is_src ? s->src_height : s->enc_height;

    const VmafPicture *source = pic;
    if ((int) pic->w[0] != width || (int) pic->h[0] != height) {
        if (!s->use_resampled) return -EINVAL;
        resample_nearest(pic, &s->resampled, width, height);
        source = &s->resampled;
    }

    return cambi_score(s, source, is_src, index, score);
}

static int extract(VmafFeatureExtractor *fex,
                   VmafPicture *ref_pic, VmafPicture *ref_pic_90,
                   VmafPicture *dist_pic, VmafPicture *dist_pic_90,
                   unsigned index, VmafFeatureCollector *feature_collector) {
    (void)ref_pic_90;
    (void)dist_pic_90;

    CambiState *s = fex->priv;

    double dist_score, src_score;
    int err = preprocess_and_extract_cambi(s, dist_pic, &dist_score, false, index);
    if (err) return err;

    err = vmaf_feature_collector_append_with_dict(
        feature_collector, s->feature_name_dict, "Cambi_feature_cambi_score",
        MIN(dist_score, s->cambi_max_val), index);
    if (err) return err;

    if (!s->full_ref) return 0;

    err = preprocess_and_extract_cambi(s, ref_pic, &src_score, true, index);
    if (err) return err;

    err = vmaf_feature_collector_append_with_dict(
        feature_collector, s->feature_name_dict, "cambi_source",
        MIN(src_score, s->cambi_max_val), index);
    if (err) return err;

    const double combined_score = MAX(0, dist_score - src_score);
    return vmaf_feature_collector_append_with_dict(
        feature_collector, s->feature_name_dict, "cambi_full_reference",
        MIN(combined_score, s->cambi_max_val), index);
}

static const char *provided_features[] = {
    "Cambi_feature_cambi_score",
    NULL
};

VmafFeatureExtractor vmaf_fex_cambi = {
    .name = "cambi",
    .init = init,
    .extract = extract,
    .options = options,
    .close = close_cambi,
    .priv_size = sizeof(CambiState),
    .provided_features = provided_features,
};
