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

#include <math.h>

#include "test.h"
#include "dict.h"
#include "ref.h"
#include "feature/cambi.c"

#define EPS 0.00001

/* Test support function */
static int almost_equal(double a, double b)
{
    double diff = a > b ? a - b : b - a;
    return diff < EPS;
}

static bool pic_data_equality(VmafPicture *pic, VmafPicture *pic2)
{
    uint16_t *data = pic->data[0];
    ptrdiff_t stride = pic->stride[0] >> 1;
    uint16_t *data2 = pic2->data[0];
    ptrdiff_t stride2 = pic2->stride[0] >> 1;

    for (unsigned i = 0; i < pic->h[0]; i++) {
        for (unsigned j = 0; j < pic->w[0]; j++) {
            if(data[i * stride + j] != data2[i * stride2 + j]) {
                return 0;
            }
        }
    }
    return 1;
}

static int data_pic_sum(VmafPicture *pic)
{
    int sum = 0;
    uint16_t *data = pic->data[0];
    ptrdiff_t stride = pic->stride[0] >> 1;
    for (unsigned i = 0; i < pic->h[0]; i++) {
        for (unsigned j = 0; j < pic->w[0]; j++) {
            sum += data[i * stride + j];
        }
    }
    return sum;
}

static int get_sample_image(VmafPicture *pic, int pic_index)
{
    int count = 0;
    uint16_t sample_pic[9][16] = {
        {1, 2, 0, 100, 0, 2, 0, 100, 0, 2, 0, 100, 4, 2, 0, 100},
        {1, 1, 50, 100, 1, 1, 50, 100, 2, 1, 50, 100, 3, 1, 50, 100},
        {4, 8, 0, 400, 0, 8, 0, 400, 0, 8, 0, 400, 16, 8, 0, 400},
        {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1},
        {1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1},
        {1, 2, 1, 1, 1, 0, 1, 5, 0, 0, 1, 0, 0, 0, 1, 1},
        {1, 2, 0, 1, 1, 0, 0, 5, 0, 0, 1, 0, 0, 0, 0, 1},
        {6, 7, 5, 1, 6, 5, 5, 5, 0, 0, 1, 0, 0, 0, 0, 1},
        {1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
    };

    int err = vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV400P, 10, 4, 4);
    if (err) return err;
    uint16_t *data = (uint16_t *) pic->data[0];
    int stride = pic->stride[0] >> 1;
    for (unsigned i = 0; i < pic->h[0]; i++) {
        for (unsigned j = 0; j < pic->w[0]; j++) {
            data[i * stride + j] = sample_pic[pic_index][count++];
        }
    }
    return 0;
}

static int get_sample_image_8b(VmafPicture *pic)
{
    int count = 0;
    uint16_t sample_pic[16] = {1, 2, 0, 100, 0, 2, 0, 100, 0, 2, 0, 100, 4, 2, 0, 100};
    int err = vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV400P, 8, 4, 4);
    if (err) return err;
    uint8_t *data = (uint8_t *) pic->data[0];
    int stride = pic->stride[0];
    for (unsigned i = 0; i < pic->h[0]; i++) {
        for (unsigned j = 0; j < pic->w[0]; j++) {
            data[i * stride + j] = sample_pic[count++];
        }
    }
    return 0;
}

static int get_sample_image_8x8(VmafPicture *pic, int pic_index)
{
    int count = 0;
    uint16_t sample_pic[2][64] = {
        {1, 2, 0, 100, 101, 100, 0, 1,
         0, 2, 0, 100, 101, 100, 1, 0,
         1, 2, 0, 100, 101, 100, 0, 1,
         0, 2, 0, 100, 101, 100, 1, 0,
         0, 2, 0, 100, 101, 100, 1, 0,
         4, 2, 0, 100, 101, 100, 0, 0,
         1, 2, 0, 100, 101, 100, 1, 0,
         0, 2, 0, 100, 101, 100, 0, 0},
        {1, 1, 0, 0, 0, 1, 0, 0,
         1, 1, 0, 0, 0, 1, 0, 0,
         1, 1, 0, 0, 0, 1, 1, 0,
         1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 0, 0, 0, 1, 1, 1}};

    int err = vmaf_picture_alloc(pic, VMAF_PIX_FMT_YUV400P, 10, 8, 8);
    if (err) return err;
    uint16_t *data = (uint16_t *) pic->data[0];
    int stride = pic->stride[0] >> 1;
    for (unsigned i = 0; i < pic->h[0]; i++) {
        for (unsigned j = 0; j < pic->w[0]; j++) {
            data[i * stride + j] = sample_pic[pic_index][count++];
        }
    }
    return 0;
}

static void run_spatial_mask(const VmafPicture *image, VmafPicture *mask, uint32_t mask_index)
{
    const int w = image->w[0], h = image->h[0];
    const int pad = MASK_FILTER_SIZE >> 1;
    uint16_t *source_buffer = malloc(CAMBI_SOURCE_BUFFER_ROWS * (size_t) ((w + 31) & ~31) * sizeof(uint16_t));
    uint8_t *scratch = malloc((size_t) (w + 2 * pad) + (size_t) (MASK_FILTER_SIZE + 1) * w);
    const CambiMaskArgs args = {
        .dp = (uint32_t *) scratch, .mask_index = mask_index,
        .source = image, .source_buffer = source_buffer,
    };
    SourceState ss;
    source_init(&ss, image, false, source_buffer, w, h);
    SpatialMaskState ms;
    spatial_mask_init(&ms, mask, &args, &ss, w, h);
    spatial_mask_advance(&ms, h + pad - 1);
    free(source_buffer);
    free(scratch);
}

static void run_c_values(VmafPicture *image, const VmafPicture *mask, uint16_t window_size,
                         const uint16_t *tvi_for_diff, uint16_t vlt_luma, float *c_values,
                         const CambiDecimateOut *decimate)
{
    const uint16_t num_diffs = 4;
    const unsigned w = image->w[0], h = image->h[0];
    uint16_t *diffs_to_consider = NULL;
    int *diff_weights = NULL, *all_diffs = NULL;
    init_contrast_arrays(num_diffs, &diffs_to_consider, &diff_weights, &all_diffs);

    const int v_lo_signed = (int) vlt_luma - 3 * (int) num_diffs + 1;
    const uint16_t v_band_base = v_lo_signed > 0 ? (uint16_t) v_lo_signed : 0;
    CambiCValueParams prm = {
        .window_size = window_size, .num_diffs = num_diffs, .vlt_luma = vlt_luma,
        .v_band_base = v_band_base,
        .v_band_size = (uint16_t) (tvi_for_diff[num_diffs - 1] + 1 - v_band_base),
        .tvi_for_diff = tvi_for_diff, .diff_weights = diff_weights, .all_diffs = all_diffs,
    };
    prm.histograms = malloc((size_t) w * (prm.v_band_size + 1) * sizeof(uint16_t));
    prm.filter_mode_buffer = malloc(3 * (size_t) w * sizeof(uint16_t));
    CambiCList list = { .idx = malloc(w * h * sizeof(uint32_t)), .val = malloc(w * h * sizeof(float)) };
    CambiKernelOut out = { .decimate = decimate, .list = &list };

    calculate_c_values(image, mask, &prm, w, h, NULL, &out);

    memset(c_values, 0, w * h * sizeof(float));
    for (uint32_t k = 0; k < list.count; k++)
        c_values[list.idx[k]] = list.val[k];

    free(prm.histograms);
    free(prm.filter_mode_buffer);
    free(list.idx);
    free(list.val);
    aligned_free(diffs_to_consider);
    aligned_free(diff_weights);
    aligned_free(all_diffs);
}

static int c_values_equal(const float *c_values, const float *expected, unsigned n)
{
    for (unsigned i = 0; i < n; i++)
        if (!almost_equal(c_values[i], expected[i])) return 0;
    return 1;
}

/* Banding detection functions */
static char *test_decimate_row()
{
    VmafPicture pic;
    int err = get_sample_image(&pic, 1);
    mu_assert("test_decimate_row alloc error", !err);

    uint16_t *data = pic.data[0];
    ptrdiff_t stride = pic.stride[0] >> 1;
    uint16_t out[2];

    decimate_row(&data[0 * stride], out, 2);
    mu_assert("decimate_row row 0 (0)", out[0] == 1);
    mu_assert("decimate_row row 0 (1)", out[1] == 50);
    decimate_row(&data[2 * stride], out, 2);
    mu_assert("decimate_row row 2 (0)", out[0] == 2);
    mu_assert("decimate_row row 2 (1)", out[1] == 50);

    vmaf_picture_unref(&pic);

    return NULL;
}

static char *test_source_convert()
{
    VmafPicture pic;
    uint16_t buffer[CAMBI_SOURCE_BUFFER_ROWS * 32];
    SourceState ss;
    int err;

    err = get_sample_image_8b(&pic);
    mu_assert("test_source_convert 8b alloc error", !err);
    source_init(&ss, &pic, false, buffer, 4, 4);
    source_run(&ss, 3);
    mu_assert("source 8b (0,0)", buffer[0 * ss.ring_stride + 0] == 4);
    mu_assert("source 8b (0,1)", buffer[0 * ss.ring_stride + 1] == 8);
    mu_assert("source 8b (0,3)", buffer[0 * ss.ring_stride + 3] == 400);
    mu_assert("source 8b (3,0)", buffer[3 * ss.ring_stride + 0] == 16);
    vmaf_picture_unref(&pic);

    const uint16_t row12[4] = {0, 100, 102, 2};
    const uint16_t row16[4] = {0, 1000, 1056, 31};
    const uint16_t expected12[4] = {0, 25, 26, 1};
    const uint16_t expected16[4] = {0, 16, 17, 0};
    for (int k = 0; k < 2; k++) {
        err = vmaf_picture_alloc(&pic, VMAF_PIX_FMT_YUV400P, k ? 16 : 12, 4, 4);
        mu_assert("test_source_convert alloc error", !err);
        memcpy(pic.data[0], k ? row16 : row12, 4 * sizeof(uint16_t));
        source_init(&ss, &pic, false, buffer, 4, 4);
        source_run(&ss, 0);
        for (int j = 0; j < 4; j++)
            mu_assert("source 12b/16b rounded to 10b", buffer[j] == (k ? expected16 : expected12)[j]);
        vmaf_picture_unref(&pic);
    }

    err = get_sample_image(&pic, 0);
    mu_assert("test_source_convert alloc error", !err);
    ((uint16_t *) pic.data[0])[1] = 1500;
    source_init(&ss, &pic, false, buffer, 4, 4);
    source_run(&ss, 0);
    mu_assert("source clamped sample", buffer[1] == 1023);
    mu_assert("source max_val_seen", ss.max_val_seen == 1500);
    vmaf_picture_unref(&pic);

    err = get_sample_image(&pic, 0);
    mu_assert("test_source_convert alloc error", !err);
    source_init(&ss, &pic, true, buffer, 4, 4);
    source_run(&ss, 3);
    mu_assert("dither (0,0)", buffer[0 * ss.ring_stride + 0] == 1);
    mu_assert("dither (0,1)", buffer[0 * ss.ring_stride + 1] == 1);
    mu_assert("dither (0,2)", buffer[0 * ss.ring_stride + 2] == 50);
    mu_assert("dither (0,3)", buffer[0 * ss.ring_stride + 3] == 100);
    mu_assert("dither (3,0)", buffer[3 * ss.ring_stride + 0] == 3);
    mu_assert("dither (3,1)", buffer[3 * ss.ring_stride + 1] == 1);
    mu_assert("dither (3,2)", buffer[3 * ss.ring_stride + 2] == 50);
    mu_assert("dither (3,3)", buffer[3 * ss.ring_stride + 3] == 100);
    vmaf_picture_unref(&pic);

    return NULL;
}

static char *test_filter_mode()
{
    VmafPicture filtered_image, image;
    enum { w = 5, h = 5 };
    uint16_t buffer[3 * w];

    int err = 0;
    err |= vmaf_picture_alloc(&filtered_image, VMAF_PIX_FMT_YUV400P, 10, w, h);
    err |= vmaf_picture_alloc(&image, VMAF_PIX_FMT_YUV400P, 10, w, h);
    mu_assert("test_filter_mode alloc error", !err);

    uint16_t *data = image.data[0];
    ptrdiff_t stride = image.stride[0]>>1;
    uint16_t *filtered_data = filtered_image.data[0];
    ptrdiff_t output_stride = filtered_image.stride[0]>>1;

    FilterModeState fm;
#define FILTER_MODE_OF_DATA() do { \
        memcpy(filtered_data, data, stride * h * sizeof(uint16_t)); \
        filter_mode_init(&fm, &filtered_image, NULL, w, h, buffer); \
        filter_mode_run(&fm, h - 1); \
    } while (0)

    data[1 * stride + 2] = 1; data[2 * stride + 2] = 1;
    data[1 * stride + 3] = 1; data[3 * stride + 3] = 1;
    FILTER_MODE_OF_DATA();
    mu_assert("filter_mode: all zeros", data_pic_sum(&filtered_image)==0);

    data[3 * stride + 4] = 1;
    FILTER_MODE_OF_DATA();

    mu_assert("filter_mode: one one sum check", data_pic_sum(&filtered_image)==1);
    mu_assert("filter_mode: zero (3,3) check", filtered_data[3 * output_stride + 3]==0);
    mu_assert("filter_mode: one (2,3) check", filtered_data[2 * output_stride + 3]==1);

    data[0 * stride + 0] = 2;
    data[0 * stride + 1] = 1;
    FILTER_MODE_OF_DATA();
    mu_assert("filter_mode: two in the corner check", filtered_data[0 * output_stride + 0]==2);
    data[1 * stride + 0] = 1;
    FILTER_MODE_OF_DATA();
    mu_assert("filter_mode: two in the corner and adjacent one check", filtered_data[0 * output_stride + 1]==1);
    data[2 * stride + 0] = 2;
    FILTER_MODE_OF_DATA();
    mu_assert("filter_mode: two in corner and edge check", filtered_data[1 * output_stride + 0]==2);
#undef FILTER_MODE_OF_DATA

    vmaf_picture_unref(&image);
    vmaf_picture_unref(&filtered_image);

    return NULL;
}

static char *test_resample_nearest()
{
    VmafPicture pic, pic_8b, out_pic;
    int err = 0;
    err |= get_sample_image(&pic, 0);
    err |= get_sample_image_8b(&pic_8b);
    err |= vmaf_picture_alloc(&out_pic, VMAF_PIX_FMT_YUV400P, 10, 4, 4);
    mu_assert("test_resample_nearest alloc error", !err);

    pic.bpc = 10;
    resample_nearest(&pic, &out_pic, 2, 2);
    uint16_t *data = out_pic.data[0];
    ptrdiff_t stride = out_pic.stride[0] >> 1;
    mu_assert("resample 10b wrong pixel value (0,0)", data[0]==2);
    mu_assert("resample 10b wrong pixel value (0,1)", data[1]==100);
    mu_assert("resample 10b wrong pixel value (1,0)", data[stride]==2);
    mu_assert("resample 10b wrong pixel value (1,1)", data[1+stride]==100);

    pic_8b.bpc = 8;
    resample_nearest(&pic_8b, &out_pic, 2, 2);
    uint8_t *data8 = out_pic.data[0];
    ptrdiff_t stride8 = out_pic.stride[0];
    mu_assert("resample 8b wrong pixel value (0,0)", data8[0]==2);
    mu_assert("resample 8b wrong pixel value (0,1)", data8[1]==100);
    mu_assert("resample 8b wrong pixel value (1,0)", data8[stride8]==2);
    mu_assert("resample 8b wrong pixel value (1,1)", data8[1+stride8]==100);

    resample_nearest(&pic, &out_pic, 4, 4);
    mu_assert("resample to the same size wrong", pic_data_equality(&pic, &out_pic));

    vmaf_picture_unref(&pic);
    vmaf_picture_unref(&pic_8b);
    vmaf_picture_unref(&out_pic);

    return NULL;
}

static char *test_get_mask_index()
{
    uint16_t index = get_mask_index(3840, 2160, 7);
    mu_assert("get_mask_index wrong index for (3840, 2160)", index==24);
    index = get_mask_index(2560, 1440, 7);
    mu_assert("get_mask_index wrong index for (2560, 1440)", index==22);
    index = get_mask_index(1980, 1080, 7);
    mu_assert("get_mask_index wrong index for (1980, 1080)", index==21);
    index = get_mask_index(1280, 720, 7);
    mu_assert("get_mask_index wrong index for (1280, 720)", index==19);
    index = get_mask_index(960, 540, 7);
    mu_assert("get_mask_index wrong index for (960, 540)", index==18);
    index = get_mask_index(640, 360, 7);
    mu_assert("get_mask_index wrong index for (640, 360)", index==16);
    index = get_mask_index(480, 270, 7);
    mu_assert("get_mask_index wrong index for (480, 270)", index==15);
    index = get_mask_index(320, 180, 7);
    mu_assert("get_mask_index wrong index for (320, 180)", index==13);
    index = get_mask_index(6000, 4000, 7);
    mu_assert("get_mask_index wrong index for (6000, 4000)", index==27);
    index = get_mask_index(960, 540, 5);
    mu_assert("get_mask_index wrong index for (960, 540)", index==6);
    return NULL;
}

static char *test_spatial_mask()
{
    VmafPicture image, mask;
    int err = 0;

    err |= get_sample_image_8x8(&image, 0);
    err |= get_sample_image_8x8(&mask, 0);
    mu_assert("test_spatial_mask alloc #1 error", !err);

    run_spatial_mask(&image, &mask, 0);
    mu_assert("spatial_mask wrong mask for index=0, image=0", data_pic_sum(&mask)==36);
    run_spatial_mask(&image, &mask, 2);
    mu_assert("spatial_mask wrong mask for index=2, image=0", data_pic_sum(&mask)==24);
    run_spatial_mask(&image, &mask, 5);
    mu_assert("spatial_mask wrong mask for index=5, image=0", data_pic_sum(&mask)==12);
    run_spatial_mask(&image, &mask, 6);
    mu_assert("spatial_mask wrong mask for index=6, image=0", data_pic_sum(&mask)==0);

    vmaf_picture_unref(&image);
    err |= get_sample_image_8x8(&image, 1);
    mu_assert("test_spatial_mask alloc #2 error", !err);

    run_spatial_mask(&image, &mask, 0);
    mu_assert("spatial_mask wrong mask for index=0, image=1", data_pic_sum(&mask)==64);
    run_spatial_mask(&image, &mask, 20);
    mu_assert("spatial_mask wrong mask for index=20, image=1", data_pic_sum(&mask)==35);
    run_spatial_mask(&image, &mask, 30);
    mu_assert("spatial_mask wrong mask for index=30, image=1", data_pic_sum(&mask)==6);

    vmaf_picture_unref(&image);
    vmaf_picture_unref(&mask);

    return NULL;
}

static char *test_calculate_c_values()
{
    VmafPicture input, mask;
    float c_values[16];
    const uint16_t tvi_for_diff[4] = {178, 305, 432, 559};
    const float expected_values[16] = {0.6666667, 1.5, 0.0, 0.0, 1.6, 1.7142857, 1.6, 0.0,
                                       3.2, 3.5, 1.6666667, 0.0, 2.6666667, 1.6, 1.5, 0.0};
    int err = 0;

    err |= get_sample_image(&input, 0);
    err |= get_sample_image(&mask, 8);
    mu_assert("test_calculate_c_values alloc error", !err);

    run_c_values(&input, &mask, 3, tvi_for_diff, 0, c_values, NULL);
    mu_assert("calculate_c_values error ws=3", c_values_equal(c_values, expected_values, 16));

    const uint16_t filtered[16] = {1, 2, 0, 100, 0, 0, 0, 100, 0, 0, 0, 100, 4, 2, 0, 100};
    uint16_t *data = input.data[0];
    ptrdiff_t stride = input.stride[0] >> 1;
    for (unsigned i = 0; i < 16; i++)
        mu_assert("calculate_c_values filtered picture", data[(i / 4) * stride + i % 4] == filtered[i]);

    const uint16_t low_tvi_for_diff[4] = {4, 5, 6, 7};
    const float expected_low_tvi[16] = {0.0, 0.0, 0.0, 0.0, 1.6, 1.7142857, 1.6, 0.0,
                                        3.2, 3.5, 1.6666667, 0.0, 0.0, 0.0, 1.5, 0.0};
    vmaf_picture_unref(&input);
    err |= get_sample_image(&input, 0);
    mu_assert("test_calculate_c_values alloc error", !err);
    run_c_values(&input, &mask, 3, low_tvi_for_diff, 0, c_values, NULL);
    mu_assert("calculate_c_values error low tvi_for_diff", c_values_equal(c_values, expected_low_tvi, 16));

    const float expected_vlt_6[16] = {0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                      3.2, 3.5, 0.0, 0.0, 2.6666667, 1.6, 0.0, 0.0};
    vmaf_picture_unref(&input);
    err |= get_sample_image(&input, 0);
    mu_assert("test_calculate_c_values alloc error", !err);
    run_c_values(&input, &mask, 3, tvi_for_diff, 6, c_values, NULL);
    mu_assert("calculate_c_values error vlt_luma=6", c_values_equal(c_values, expected_vlt_6, 16));

    vmaf_picture_unref(&input);
    err |= get_sample_image(&input, 0);
    mu_assert("test_calculate_c_values alloc error", !err);
    run_c_values(&input, &mask, 3, tvi_for_diff, 104, c_values, NULL);
    for (unsigned i = 0; i < 16; i++)
        mu_assert("calculate_c_values error vlt_luma=104", c_values[i] == 0.0f);

    vmaf_picture_unref(&input);
    vmaf_picture_unref(&mask);

    VmafPicture input_8x8, mask_8x8, next_image, next_mask;
    float c_values_8x8[64];
    err |= get_sample_image_8x8(&input_8x8, 0);
    err |= get_sample_image_8x8(&mask_8x8, 1);
    err |= vmaf_picture_alloc(&next_image, VMAF_PIX_FMT_YUV400P, 10, 4, 4);
    err |= vmaf_picture_alloc(&next_mask, VMAF_PIX_FMT_YUV400P, 10, 4, 4);
    mu_assert("test_calculate_c_values alloc error", !err);
    const CambiDecimateOut next = { .image = &next_image, .mask = &next_mask, .width = 4, .height = 4 };

    run_c_values(&input_8x8, &mask_8x8, 7, tvi_for_diff, 0, c_values_8x8, NULL);
    double sum = 0;
    for (unsigned i = 0; i < 64; i++) sum += c_values_8x8[i];
    mu_assert("calculate_c_values 8x8 error ws=7", fabs(sum - 107.10288964) < 1e-4);

    vmaf_picture_unref(&input_8x8);
    err |= get_sample_image_8x8(&input_8x8, 0);
    mu_assert("test_calculate_c_values alloc error", !err);
    run_c_values(&input_8x8, &mask_8x8, 5, tvi_for_diff, 0, c_values_8x8, &next);
    sum = 0;
    for (unsigned i = 0; i < 64; i++) sum += c_values_8x8[i];
    mu_assert("calculate_c_values 8x8 error ws=5", fabs(sum - 74.11934316) < 1e-4);

    uint16_t *image = input_8x8.data[0], *m = mask_8x8.data[0];
    uint16_t *next_data = next_image.data[0], *next_mask_data = next_mask.data[0];
    ptrdiff_t stride_8x8 = input_8x8.stride[0] >> 1, next_stride = next_image.stride[0] >> 1;
    for (unsigned i = 0; i < 4; i++) {
        for (unsigned j = 0; j < 4; j++) {
            mu_assert("calculate_c_values next picture", next_data[i * next_stride + j] == image[2 * i * stride_8x8 + 2 * j]);
            mu_assert("calculate_c_values next mask", next_mask_data[i * next_stride + j] == m[2 * i * stride_8x8 + 2 * j]);
        }
    }

    vmaf_picture_unref(&input_8x8);
    vmaf_picture_unref(&mask_8x8);
    vmaf_picture_unref(&next_image);
    vmaf_picture_unref(&next_mask);

    return NULL;
}

static char *test_calculate_c_values_flat_windows()
{
    enum { w = 20, h = 20 };
    const uint16_t tvi_for_diff[4] = {178, 305, 432, 559};
    const struct { uint16_t window_size; unsigned nonzero; double sum; } expected[2] = {
        {5, 80, 376.0}, {9, 160, 2133.33333},
    };

    for (int k = 0; k < 2; k++) {
        VmafPicture image, mask;
        int err = vmaf_picture_alloc(&image, VMAF_PIX_FMT_YUV400P, 10, w, h);
        err |= vmaf_picture_alloc(&mask, VMAF_PIX_FMT_YUV400P, 10, w, h);
        mu_assert("test_calculate_c_values_flat_windows alloc error", !err);

        uint16_t *image_data = image.data[0], *mask_data = mask.data[0];
        const ptrdiff_t stride = image.stride[0] >> 1, mask_stride = mask.stride[0] >> 1;
        for (unsigned i = 0; i < h; i++) {
            for (unsigned j = 0; j < w; j++) {
                image_data[i * stride + j] = j < w / 2 ? 64 : 65;
                mask_data[i * mask_stride + j] = 1;
            }
        }

        float c_values[w * h];
        run_c_values(&image, &mask, expected[k].window_size, tvi_for_diff, 0, c_values, NULL);

        unsigned nonzero = 0;
        double sum = 0;
        for (unsigned i = 0; i < w * h; i++) {
            nonzero += c_values[i] != 0.0f;
            sum += c_values[i];
        }
        mu_assert("calculate_c_values flat windows: nonzero c-values", nonzero == expected[k].nonzero);
        mu_assert("calculate_c_values flat windows: sum", fabs(sum - expected[k].sum) < 1e-2);

        vmaf_picture_unref(&image);
        vmaf_picture_unref(&mask);
    }

    return NULL;
}

static char *test_high_res_speedup_scale0()
{
    enum { w = 21, h = 18, ow = (w + 1) / 2, oh = (h + 1) / 2 };
    VmafPicture source, full_mask, ring, out_image, out_mask;
    int err = 0;
    err |= vmaf_picture_alloc(&source, VMAF_PIX_FMT_YUV400P, 10, w, h);
    err |= vmaf_picture_alloc(&full_mask, VMAF_PIX_FMT_YUV400P, 10, w, h);
    err |= vmaf_picture_alloc(&ring, VMAF_PIX_FMT_YUV400P, 10, w, 1);
    err |= vmaf_picture_alloc(&out_image, VMAF_PIX_FMT_YUV400P, 10, ow, oh);
    err |= vmaf_picture_alloc(&out_mask, VMAF_PIX_FMT_YUV400P, 10, ow, oh);
    mu_assert("test_high_res_speedup_scale0 alloc error", !err);

    uint16_t *data = source.data[0];
    const ptrdiff_t stride = source.stride[0] >> 1;
    unsigned state = 12345;
    for (unsigned i = 0; i < h; i++) {
        for (unsigned j = 0; j < w; j++) {
            state = state * 1664525u + 1013904223u;
            data[i * stride + j] = 64 + ((i / 5 + j / 6) % 3) + (((state >> 16) % 10 == 0) ? 1 : 0);
        }
    }

    const uint32_t mask_index = 12;
    run_spatial_mask(&source, &full_mask, mask_index);

    uint16_t *source_buffer = malloc(CAMBI_SOURCE_BUFFER_ROWS * (size_t) ((w + 31) & ~31) * sizeof(uint16_t));
    uint8_t *scratch = malloc((size_t) (w + 2 * (MASK_FILTER_SIZE >> 1)) + (size_t) (MASK_FILTER_SIZE + 1) * w);
    const CambiMaskArgs args = {
        .dp = (uint32_t *) scratch, .mask_index = mask_index,
        .source = &source, .source_buffer = source_buffer,
    };
    high_res_speedup_scale0(&args, &ring, &out_image, &out_mask, w, h, ow, oh);

    const uint16_t *oi = out_image.data[0], *om = out_mask.data[0], *fm = full_mask.data[0];
    const ptrdiff_t out_stride = out_image.stride[0] >> 1, mask_stride = full_mask.stride[0] >> 1;
    int mask_sum = 0;
    for (unsigned i = 0; i < oh; i++) {
        for (unsigned j = 0; j < ow; j++) {
            mu_assert("high_res_speedup_scale0 image", oi[i * out_stride + j] == data[2 * i * stride + 2 * j]);
            mu_assert("high_res_speedup_scale0 mask", om[i * out_stride + j] == fm[2 * i * mask_stride + 2 * j]);
            mask_sum += om[i * out_stride + j];
        }
    }
    mu_assert("high_res_speedup_scale0 mask has both values", mask_sum > 0 && mask_sum < ow * oh);

    free(source_buffer);
    free(scratch);
    vmaf_picture_unref(&source);
    vmaf_picture_unref(&full_mask);
    vmaf_picture_unref(&ring);
    vmaf_picture_unref(&out_image);
    vmaf_picture_unref(&out_mask);

    return NULL;
}

static char *test_valid_input()
{
    mu_assert("valid_input 8b max", valid_input(8, 255));
    mu_assert("valid_input 8b above max", !valid_input(8, 256));
    mu_assert("valid_input 10b max", valid_input(10, 1023));
    mu_assert("valid_input 10b above max", !valid_input(10, 1024));
    mu_assert("valid_input 12b max", valid_input(12, 4095));
    mu_assert("valid_input 12b above max", !valid_input(12, 4096));
    mu_assert("valid_input 16b anything", valid_input(16, 65535));
    return NULL;
}

static char *test_init_picture_params()
{
    CambiState s;

    memset(&s, 0, sizeof(s));
    mu_assert("init_picture_params defaults", init_picture_params(&s, 10, 1920, 1080) == 0);
    mu_assert("init_picture_params enc_bitdepth", s.enc_bitdepth == 10);
    mu_assert("init_picture_params enc size", s.enc_width == 1920 && s.enc_height == 1080);
    mu_assert("init_picture_params src size", s.src_width == 1920 && s.src_height == 1080);

    memset(&s, 0, sizeof(s));
    s.enc_bitdepth = 8; s.enc_width = 1280; s.enc_height = 720;
    mu_assert("init_picture_params given enc", init_picture_params(&s, 10, 1920, 1080) == 0);
    mu_assert("init_picture_params keeps enc_bitdepth", s.enc_bitdepth == 8);
    mu_assert("init_picture_params keeps enc size", s.enc_width == 1280 && s.enc_height == 720);
    mu_assert("init_picture_params src size from picture", s.src_width == 1920 && s.src_height == 1080);

    memset(&s, 0, sizeof(s));
    s.enc_width = 4000; s.enc_height = 3000;
    mu_assert("init_picture_params large enc", init_picture_params(&s, 10, 1920, 1080) == 0);
    mu_assert("init_picture_params large enc cut", s.enc_width == 1920 && s.enc_height == 1080);

    memset(&s, 0, sizeof(s));
    mu_assert("init_picture_params too small", init_picture_params(&s, 10, 200, 200) == -EINVAL);
    memset(&s, 0, sizeof(s));
    mu_assert("init_picture_params one small side", init_picture_params(&s, 10, 200, 1080) == 0);
    memset(&s, 0, sizeof(s));
    s.src_width = 100; s.src_height = 100;
    mu_assert("init_picture_params source too small", init_picture_params(&s, 10, 1920, 1080) == -EINVAL);

    memset(&s, 0, sizeof(s));
    s.enc_width = 1280; s.enc_height = 1080;
    s.src_width = 1920; s.src_height = 720;
    mu_assert("init_picture_params mixed sizes", init_picture_params(&s, 10, 1920, 1080) == -EINVAL);

    return NULL;
}

static void free_scales(CambiState *s)
{
    for (unsigned i = 0; i < PICS_BUFFER_SIZE; i++)
        vmaf_picture_unref(&s->pics[i]);
    vmaf_picture_unref(&s->mask_ring);
    if (!s->high_res_speedup)
        vmaf_picture_unref(&s->image_ring);
    aligned_free(s->clist.idx);
    aligned_free(s->clist.val);
}

static char *test_init_scales()
{
    CambiState s;

    memset(&s, 0, sizeof(s));
    s.window_size = 63;
    s.enc_width = 1920; s.enc_height = 1080;
    s.src_width = 960; s.src_height = 540;
    mu_assert("init_scales no speedup", init_scales(&s, 1920, 1080) == 0);
    mu_assert("init_scales window_size", s.window_size == 31);
    mu_assert("init_scales src_window_size", s.src_window_size == 15);
    mu_assert("init_scales pics size", s.pics[0].w[0] == 960 && s.pics[0].h[0] == 540);
    mu_assert("init_scales rings", s.mask_ring.h[0] == 64 && s.image_ring.h[0] == 64);
    free_scales(&s);

    memset(&s, 0, sizeof(s));
    s.window_size = 63; s.high_res_speedup = 1080;
    s.enc_width = 1920; s.enc_height = 1080;
    s.src_width = 960; s.src_height = 540;
    mu_assert("init_scales speedup", init_scales(&s, 1920, 1080) == 0);
    mu_assert("init_scales speedup kept", s.high_res_speedup == 1080);
    mu_assert("init_scales speedup window_size", s.window_size == 17);
    mu_assert("init_scales speedup src_window_size", s.src_window_size == 9);
    mu_assert("init_scales speedup ring", s.mask_ring.h[0] == 1 && s.image_ring.h[0] == 0);
    free_scales(&s);

    memset(&s, 0, sizeof(s));
    s.window_size = 63; s.high_res_speedup = 1080;
    s.enc_width = 1280; s.enc_height = 720;
    s.src_width = 1280; s.src_height = 720;
    mu_assert("init_scales below threshold", init_scales(&s, 1280, 720) == 0);
    mu_assert("init_scales below threshold off", s.high_res_speedup == 0);
    mu_assert("init_scales below threshold window_size", s.window_size == 21);
    free_scales(&s);

    memset(&s, 0, sizeof(s));
    s.window_size = 63; s.high_res_speedup = 2160;
    s.enc_width = 1920; s.enc_height = 1080;
    s.src_width = 1920; s.src_height = 1080;
    mu_assert("init_scales 2160 threshold", init_scales(&s, 1920, 1080) == 0);
    mu_assert("init_scales 2160 threshold off", s.high_res_speedup == 0);
    free_scales(&s);

    memset(&s, 0, sizeof(s));
    s.window_size = 65;
    s.enc_width = 3840; s.enc_height = 2160;
    s.src_width = 3840; s.src_height = 2160;
    mu_assert("init_scales largest window", init_scales(&s, 3840, 2160) == 0);
    free_scales(&s);

    memset(&s, 0, sizeof(s));
    s.window_size = 67;
    s.enc_width = 3840; s.enc_height = 2160;
    s.src_width = 3840; s.src_height = 2160;
    mu_assert("init_scales window too large", init_scales(&s, 3840, 2160) == -EINVAL);

    return NULL;
}

static char *test_update_range()
{
    uint16_t arr[15] = {5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5};
    increment_range(arr, 5, 10);
    mu_assert("increment_range i=5", arr[5] == 6);
    mu_assert("increment_range i=7", arr[7] == 6);
    mu_assert("increment_range i=9", arr[9] == 6);
    mu_assert("increment_range i=10", arr[10] == 5);

    decrement_range(arr, 2, 6);
    mu_assert("decrement_range i=2", arr[2] == 4);
    mu_assert("decrement_range i=4", arr[4] == 4);
    mu_assert("decrement_range i=5", arr[5] == 5);
    mu_assert("decrement_range i=8", arr[8] == 6);

    return NULL;
}

static double pool(const float *arr, double topk, unsigned width, unsigned height)
{
    uint32_t idx[16];
    float val[16];
    CambiCList list = { .idx = idx, .val = val };
    for (unsigned i = 0; i < width * height; i++) {
        if (arr[i] != 0.0f) { idx[list.count] = i; val[list.count++] = arr[i]; }
    }
    return spatial_pooling_list(&list, topk, width, height);
}

static char *test_spatial_pooling()
{
    float arr[12] = {0, 1, 2, 3, 4, 5, 10, 7, 8, 9, 6, 11};

    double average = pool(arr, 0, 4, 3);
    mu_assert("spatial_pooling_list for topk=0", average==11);

    average = pool(arr, 0.1, 4, 3);
    mu_assert("spatial_pooling_list for topk=0.1", average==11);

    average = pool(arr, 0.2, 4, 3);
    mu_assert("spatial_pooling_list for topk=0.2", average==10.5);

    average = pool(arr, 1.0, 4, 3);
    mu_assert("spatial_pooling_list for topk=1.0", average==5.5);

    return NULL;
}

static char *test_quick_select()
{
    float arr[12] = {0, 1, 2, 3, 4, 5, 10, 7, 8, 9, 6, 11};
    int kth = 5;

    quick_select(arr, 12, 5);

    mu_assert("quick_select error value entry kth=5", arr[kth]==6);
    for (int i=0; i<kth; i++)
        mu_assert("quick_select larger values for index<kth", arr[i]>=arr[kth]);

    for (int i=kth+1; i<12; i++)
        mu_assert("quick_select smaller values for index>kth", arr[i]<=arr[kth]);

    return NULL;
}

static char *test_average_topk_elements()
{
    float arr[12] = {11, 10, 9, 8, 7, 6, 1, 2, 3, 4, 5, 0};
    double average;

    average = average_topk_elements(arr, 1);
    mu_assert("average_topk_elements topk_elements=1", average==11);

    average = average_topk_elements(arr, 2);
    mu_assert("average_topk_elements topk_elements=2", average==10.5);

    average = average_topk_elements(arr, 12);
    mu_assert("average_topk_elements topk_elements=12", average==5.5);

    return NULL;
}

static char *test_get_pixels_in_window()
{
    uint16_t pixels_in_window;
    pixels_in_window = get_pixels_in_window(62);
    mu_assert("pixels_in_window for length 62", pixels_in_window==3969);
    pixels_in_window = get_pixels_in_window(63);
    mu_assert("pixels_in_window for length 63", pixels_in_window==3969);
    pixels_in_window = get_pixels_in_window(65);
    mu_assert("pixels_in_window for length 65", pixels_in_window==4225);
    return NULL;
}

static char *test_weight_scores_per_scale()
{
    double scores_per_scale[NUM_SCALES] = {10000, 1000, 100, 10, 1};
    double score = weight_scores_per_scale(scores_per_scale, (uint16_t) 10);
    mu_assert("weight_scores_per_scale cambi score", almost_equal(score, 16842.1));
    return NULL;
}

static char *test_adjust_window_size()
{
    bool cambi_high_res_speedup = false;
    uint16_t window_size = 63;
    adjust_window_size(&window_size, 3840, 2160, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(3840, 2160), ws=63", window_size==63);

    window_size = 63;
    adjust_window_size(&window_size, 2560, 1440, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(2560, 1440), ws=63", window_size==43);

    window_size = 63;
    adjust_window_size(&window_size, 1920, 1080, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(1920, 1080), ws=63", window_size==31);

    window_size = 63;
    adjust_window_size(&window_size, 1280, 720, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(1280, 720), ws=63", window_size==21);

    window_size = 63;
    adjust_window_size(&window_size, 960, 540, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(960, 540), ws=63", window_size==15);

    window_size = 63;
    adjust_window_size(&window_size, 640, 360, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(640, 360), ws=63", window_size==11);

    window_size = 63;
    adjust_window_size(&window_size, 480, 270, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(480, 270), ws=63", window_size==7);

    window_size = 63;
    adjust_window_size(&window_size, 320, 180, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(320, 180), ws=63", window_size==5);

    window_size = 63;
    adjust_window_size(&window_size, 6000, 4000, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(6000, 4000), ws=63", window_size==105);

    window_size = 60;
    adjust_window_size(&window_size, 1920, 1080, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(1920, 1080), ws=60", window_size==31);

    window_size = 31;
    adjust_window_size(&window_size, 1280, 720, cambi_high_res_speedup);
    mu_assert("adjusted window size for input=(1280, 720), ws=31", window_size==11);

    cambi_high_res_speedup = true;
    window_size = 63;
    adjust_window_size(&window_size, 3840, 2160, cambi_high_res_speedup);
    mu_assert("adjusted window size for (3840, 2160), ws=63, cambi_high_res_speedup", window_size==33);

    window_size = 63;
    adjust_window_size(&window_size, 2560, 1440, cambi_high_res_speedup);
    mu_assert("adjusted window size for (2560, 1440), ws=63, cambi_high_res_speedup", window_size==21);

    window_size = 63;
    adjust_window_size(&window_size, 6000, 4000, cambi_high_res_speedup);
    mu_assert("adjusted window size for (6000, 4000), ws=63, cambi_high_res_speedup", window_size==53);

    return NULL;
}

/* Visibility threshold functions */
static char *test_get_tvi_for_diff()
{
    VmafLumaRange range_10b_limited;
    vmaf_luminance_init_luma_range(&range_10b_limited, 10, VMAF_PIXEL_RANGE_LIMITED);

    int tvi = get_tvi_for_diff(1, 0.019, 10, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_for_diff 1 and bd=10", tvi==178);
    tvi = get_tvi_for_diff(2, 0.019, 10, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_for_diff 2 and bd=10", tvi==305);
    tvi = get_tvi_for_diff(3, 0.019, 10, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_for_diff 3 and bd=10", tvi==432);
    tvi = get_tvi_for_diff(4, 0.019, 10, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_for_diff 4 and bd=10", tvi==559);

    return NULL;
}

static char *test_tvi_condition()
{
    VmafLumaRange range_10b_limited;
    vmaf_luminance_init_luma_range(&range_10b_limited, 10, VMAF_PIXEL_RANGE_LIMITED);

    bool condition;
    condition = tvi_condition(177, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_condition for bitdepth 10 and diff 1", condition);
    condition = tvi_condition(178, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_condition for bitdepth 10 and diff 1", condition);
    condition = tvi_condition(179, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_condition for bitdepth 10 and diff 4", !condition);
    condition = tvi_condition(935, 4, 0.01, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_condition for bitdepth 10 and diff 4", condition);
    condition = tvi_condition(936, 4, 0.01, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("tvi_condition for bitdepth 10 and diff 4", condition);
    return NULL;
}

static char *test_init_contrast_arrays()
{
    uint16_t *diffs_to_consider = NULL;
    int *diffs_weights = NULL;
    int *all_diffs = NULL;

    int max_log_diff = 2;
    int expected_diffs_to_consider_4[4] = {1, 2, 3, 4};
    int expected_diffs_weights_4[4] = {1, 2, 3, 4};
    int expected_all_diffs_4[9] = {-4, -3, -2, -1, 0, 1, 2, 3, 4};

    int num_diffs = (1<<max_log_diff);
    init_contrast_arrays(num_diffs, &diffs_to_consider, &diffs_weights, &all_diffs);

    for (int i=0; i < num_diffs; i++) {
        mu_assert("init_contrast_arrays max_log_diff 2, error at diffs_to_consider",
                   expected_diffs_to_consider_4[i] == diffs_to_consider[i]);
        mu_assert("init_contrast_arrays max_log_diff 2, error at diffs_weights",
                   expected_diffs_weights_4[i] == diffs_weights[i]);
    }

    for (int i=0; i < 2*num_diffs + 1; i++) {
        mu_assert("init_contrast_arrays max_log_diff 2, error at all_diffs",
                   expected_all_diffs_4[i] == all_diffs[i]);
    }

    aligned_free(diffs_to_consider);
    aligned_free(diffs_weights);
    aligned_free(all_diffs);

    max_log_diff = 3;
    int expected_diffs_to_consider_8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int expected_diffs_weights_8[8] = {1, 2, 3, 4, 4, 5, 5, 6};
    int expected_all_diffs_8[17] = {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8};

    num_diffs = (1<<max_log_diff);
    init_contrast_arrays(num_diffs, &diffs_to_consider, &diffs_weights, &all_diffs);

    for (int i=0; i < num_diffs; i++) {
        mu_assert("init_contrast_arrays max_log_diff 3, error at diffs_to_consider",
                   expected_diffs_to_consider_8[i] == diffs_to_consider[i]);
        mu_assert("init_contrast_arrays max_log_diff 3, error at diffs_weights",
                   expected_diffs_weights_8[i] == diffs_weights[i]);
    }

    for (int i=0; i < 2*num_diffs + 1; i++) {
        mu_assert("init_contrast_arrays max_log_diff 3, error at all_diffs",
                   expected_all_diffs_8[i] == all_diffs[i]);
    }

    aligned_free(diffs_to_consider);
    aligned_free(diffs_weights);
    aligned_free(all_diffs);

    return NULL;
}

static char *test_tvi_hard_threshold_condition()
{
    VmafLumaRange range_10b_limited;
    vmaf_luminance_init_luma_range(&range_10b_limited, 10, VMAF_PIXEL_RANGE_LIMITED);

    enum CambiTVIBisectFlag result;
    result = tvi_hard_threshold_condition(177, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("hard threshold error for bd=10 and diff=1", result==CAMBI_TVI_BISECT_TOO_SMALL);
    result = tvi_hard_threshold_condition(178, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("hard threshold error for bd=10 and diff=1", result==CAMBI_TVI_BISECT_CORRECT);
    result = tvi_hard_threshold_condition(179, 1, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("hard threshold error for bd=10 and diff=1", result==CAMBI_TVI_BISECT_TOO_BIG);
    result = tvi_hard_threshold_condition(305, 2, 0.019, range_10b_limited, vmaf_luminance_bt1886_eotf);
    mu_assert("hard threshold error for bd=10 and diff=2", result==CAMBI_TVI_BISECT_CORRECT);
    return NULL;
}

static char *test_get_vlt_luma()
{
    VmafLumaRange range_10b_limited;
    vmaf_luminance_init_luma_range(&range_10b_limited, 10, VMAF_PIXEL_RANGE_LIMITED);

    VmafEOTF eotf_bt1886;
    vmaf_luminance_init_eotf(&eotf_bt1886, "bt1886");

    mu_assert("vlt_luma for visibility_luminance_threshold 0", get_vlt_luma(0.0, range_10b_limited, eotf_bt1886) == 0);
    mu_assert("vlt_luma for visibility_luminance_threshold 0.06", get_vlt_luma(0.06, range_10b_limited, eotf_bt1886) == 78);
    return NULL;
}

#define HEATMAP_TEST_W 256
#define HEATMAP_TEST_H 256
#define HEATMAP_TEST_FRAMES 4

/* Runs cambi with heatmaps on a banded gradient, handing frame i to context
 * i % n_ctx as the feature extractor pool does with n_threads > 1. */
static char *run_cambi_heatmaps(const char *dir, unsigned n_ctx,
                                uint8_t *heatmap, size_t heatmap_size)
{
    int err;
    VmafFeatureCollector *fc;
    err = vmaf_feature_collector_init(&fc);
    mu_assert("problem during vmaf_feature_collector_init", !err);

    VmafFeatureExtractorContext *fex_ctx[2];
    for (unsigned i = 0; i < n_ctx; i++) {
        VmafDictionary *d = NULL;
        err = vmaf_dictionary_set(&d, "heatmaps_path", dir, 0);
        mu_assert("problem during vmaf_dictionary_set", !err);
        err = vmaf_feature_extractor_context_create(&fex_ctx[i],
                                                    &vmaf_fex_cambi, d);
        mu_assert("problem during vmaf_feature_extractor_context_create", !err);
    }

    for (unsigned index = 0; index < HEATMAP_TEST_FRAMES; index++) {
        VmafPicture ref, dist;
        err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8,
                                 HEATMAP_TEST_W, HEATMAP_TEST_H);
        err |= vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8,
                                  HEATMAP_TEST_W, HEATMAP_TEST_H);
        mu_assert("problem during vmaf_picture_alloc", !err);
        for (unsigned i = 0; i < HEATMAP_TEST_H; i++) {
            uint8_t *row = (uint8_t *)dist.data[0] + i * dist.stride[0];
            for (unsigned j = 0; j < HEATMAP_TEST_W; j++)
                row[j] = 64 + (j + 16 * index) / 32;
        }
        err = vmaf_feature_extractor_context_extract(fex_ctx[index % n_ctx],
                                                     &ref, NULL, &dist, NULL,
                                                     index, fc);
        mu_assert("problem during vmaf_feature_extractor_context_extract", !err);
        vmaf_picture_unref(&ref);
        vmaf_picture_unref(&dist);
    }

    for (unsigned i = 0; i < n_ctx; i++) {
        err = vmaf_feature_extractor_context_close(fex_ctx[i]);
        mu_assert("problem during vmaf_feature_extractor_context_close", !err);
        vmaf_feature_extractor_context_destroy(fex_ctx[i]);
    }
    vmaf_feature_collector_destroy(fc);

    char path[1024];
    snprintf(path, sizeof(path), "%s%ccambi_heatmap_scale_0_%dx%d_16b.gray",
             dir, PATH_SEPARATOR, HEATMAP_TEST_W, HEATMAP_TEST_H);
    FILE *f = fopen(path, "rb");
    mu_assert("heatmap file should exist", f);
    size_t read = fread(heatmap, 1, heatmap_size, f);
    fclose(f);
    mu_assert("heatmap file should hold every frame", read == heatmap_size);

    for (int scale = 0, w = HEATMAP_TEST_W, h = HEATMAP_TEST_H;
         scale < NUM_SCALES; scale++, w = (w + 1) >> 1, h = (h + 1) >> 1) {
        snprintf(path, sizeof(path), "%s%ccambi_heatmap_scale_%d_%dx%d_16b.gray",
                 dir, PATH_SEPARATOR, scale, w, h);
        remove(path);
    }
    remove(dir);

    return NULL;
}

static char *test_heatmaps_with_several_contexts()
{
    const size_t frame_size = HEATMAP_TEST_W * HEATMAP_TEST_H * sizeof(uint16_t);
    const size_t heatmap_size = frame_size * HEATMAP_TEST_FRAMES;
    uint8_t *expected = calloc(1, heatmap_size);
    uint8_t *actual = calloc(1, heatmap_size);
    mu_assert("problem during calloc", expected && actual);

    char *msg = run_cambi_heatmaps("test_cambi_heatmaps_1", 1,
                                   expected, heatmap_size);
    if (!msg)
        msg = run_cambi_heatmaps("test_cambi_heatmaps_2", 2,
                                 actual, heatmap_size);

    bool first_frame_set = false;
    for (size_t i = 0; i < frame_size; i++)
        first_frame_set |= expected[i] != 0;
    const bool equal = !memcmp(expected, actual, heatmap_size);
    free(expected);
    free(actual);
    if (msg) return msg;

    mu_assert("the first heatmap frame should not be empty", first_frame_set);
    mu_assert("heatmaps written by two contexts should match one context",
              equal);
    return NULL;
}

char *run_tests()
{
    /* Preprocessing functions */
    mu_run_test(test_resample_nearest);

    /* Banding detection functions */
    mu_run_test(test_decimate_row);
    mu_run_test(test_source_convert);
    mu_run_test(test_filter_mode);

    mu_run_test(test_get_mask_index);
    mu_run_test(test_spatial_mask);

    mu_run_test(test_calculate_c_values);
    mu_run_test(test_calculate_c_values_flat_windows);
    mu_run_test(test_high_res_speedup_scale0);
    mu_run_test(test_valid_input);
    mu_run_test(test_init_picture_params);
    mu_run_test(test_init_scales);
    mu_run_test(test_update_range);

    mu_run_test(test_spatial_pooling);
    mu_run_test(test_quick_select);
    mu_run_test(test_average_topk_elements);

    mu_run_test(test_get_pixels_in_window);
    mu_run_test(test_weight_scores_per_scale);
    mu_run_test(test_adjust_window_size);

    /* Visibility threshold functions */
    mu_run_test(test_get_tvi_for_diff);
    mu_run_test(test_tvi_condition);
    mu_run_test(test_init_contrast_arrays);
    mu_run_test(test_tvi_hard_threshold_condition);
    mu_run_test(test_get_vlt_luma);

    /* Heatmaps */
    mu_run_test(test_heatmaps_with_several_contexts);

    return NULL;
}