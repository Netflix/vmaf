#ifndef FEATURE_ADM_H_
#define FEATURE_ADM_H_

#include "dict.h"
#include "libvmaf/picture.h"
#include "mem.h"
#include "stdio.h"
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#ifdef HAVE_BUILTIN_CLZ_COMPAT
#include "builtin_clz.h"
#endif

extern int32_t div_lookup[65537];
static const int32_t div_Q_factor = 1073741824; // 2^30

static inline void div_lookup_generator() {
    for (int i = 1; i <= 32768; ++i) {
        int32_t recip = (int32_t)(div_Q_factor / i);
        div_lookup[32768 + i] = recip;
        div_lookup[32768 - i] = 0 - recip;
    }
}

#ifndef MIN
#define MIN(x, y) (((x) < (y)) ? (x) : (y))
#endif
#ifndef MAX
#define MAX(x, y) (((x) > (y)) ? (x) : (y))
#endif

#define ADM_RING_ROWS 4
#define ADM_RING_ROW(r) ((r) & (ADM_RING_ROWS - 1))

#define ADM_COS_1DEG_SQ (cos(1.0 * M_PI / 180.0) * cos(1.0 * M_PI / 180.0))

#ifndef __CUDACC__
static inline uint16_t get_best15_from32(uint32_t temp, int *x)
{
    int k = __builtin_clz(temp);    //built in for intel
    k = 17 - k;
    temp = (temp + (1 << (k - 1))) >> k;
    *x = k;
    return temp;
}
#endif

#define ADM_CM_ACCUM_ROUND(x, thr, shift_xsub, x_sq, add_shift_xsq, shift_xsq, val, \
                           add_shift_xcub, shift_xcub, accum_inner) \
{ \
    x = abs(x) - (int32_t)((uint32_t)(thr) << shift_xsub); \
    x = x < 0 ? 0 : x; \
    x_sq = (int32_t)((((int64_t)x * x) + add_shift_xsq) >> shift_xsq); \
    val = (((int64_t)x_sq * x) + add_shift_xcub) >> shift_xcub; \
    accum_inner += val; \
}

#define I4_ADM_CM_ACCUM_ROUND(x, thr, shift_sub, x_sq, add_shift_sq, shift_sq, val, \
                              add_shift_cub, shift_cub, accum_inner)    \
{ \
    x = abs(x) - (thr >> shift_sub); \
    x = x < 0 ? 0 : x; \
    x_sq = (int32_t)((((int64_t)x * x) + add_shift_sq) >> shift_sq); \
    val = (((int64_t)x_sq * x) + add_shift_cub) >> shift_cub; \
    accum_inner += val; \
}

typedef struct adm_dwt_band_t {
    int16_t *band_a;
    int16_t *band_v; /* Low-pass V + high-pass H. */
    int16_t *band_h; /* High-pass V + low-pass H. */
    int16_t *band_d; /* High-pass V + high-pass H. */
    int32_t *band_a32;
} adm_dwt_band_t;

static inline void adm_dwt_ll_store(const adm_dwt_band_t *dst, int i, int dst_stride, int j, int32_t v)
{
    if (dst->band_a32)
        dst->band_a32[(size_t)i * dst_stride + j] = (int16_t)v;
    else
        dst->band_a[(size_t)i * dst_stride + j] = (int16_t)v;
}

typedef struct i4_adm_dwt_band_t {
    int32_t *band_a; /* Low-pass V + low-pass H. */
    int32_t *band_v; /* Low-pass V + high-pass H. */
    int32_t *band_h; /* High-pass V + low-pass H. */
    int32_t *band_d; /* High-pass V + high-pass H. */
} i4_adm_dwt_band_t;

struct AdmState;
struct AdmBuffer;
typedef struct AdmScore {
    double score, num, den, aim;  // adm2, adm_num, adm_den, aim
    double scores[8];             // per-scale num/den pairs (scale0..3)
    double aim_scales[4];
} AdmScore;

typedef void (*adm_score_scale_fn)(const struct AdmState *s, struct AdmBuffer *buf, int scale,
                                   const VmafPicture *ref_pic, const VmafPicture *dis_pic, AdmScore out[2]);

typedef struct AdmScaleInfo {
    int in_w, in_h;
    int w, h;
    int *ind_y[4], *ind_x[4];
    int row0, row1, col0, col1;
    adm_score_scale_fn score;
} AdmScaleInfo;

struct AdmBuffer;

typedef void (*adm_dwt2_row_fn)(const void *src, const adm_dwt_band_t *dst, struct AdmBuffer *buf, int w, int h,
                                int src_stride, int dst_stride, int i, int hvd_row,
                                int col_in0, int col_in1);

typedef void (*adm_dwt2_s123_row_fn)(const int32_t *i4_ref_scale, const int32_t *i4_curr_dis, struct AdmBuffer *buf,
                                     int w, int h, int ref_stride, int dis_stride, int dst_stride, int scale,
                                     int i, int hvd_row, int col_in0, int col_in1);

typedef struct AdmBuffer {
    size_t ind_size_x;
    int stride;
    void *data_buf;   // buffer for adm intermidiate data calculations
    void *tmp_ref;    // buffer for adm intermidiate data calculations
    int32_t *cm_scratch;
    int dwt_row0, dwt_row1, dwt_col0, dwt_col1;
    const void *pipe_ref_src, *pipe_dis_src;
    int pipe_ref_stride, pipe_dis_stride, pipe_w, pipe_h;
    int bpc;
    adm_dwt2_row_fn dwt2_row;
    adm_dwt2_s123_row_fn dwt2_row_s123;
    uint64_t den_accum[3];
    uint32_t den_shift_accum, den_shift_cub;
    double enhn_gain_limit;
    int32_t *div_lookup;
    int **ind_y, **ind_x;
    AdmScaleInfo scales[4];
    void *ind_mem;

    adm_dwt_band_t ref_dwt2;
    adm_dwt_band_t dis_dwt2;
    adm_dwt_band_t decouple_r;
    adm_dwt_band_t decouple_a;

    i4_adm_dwt_band_t i4_ref_dwt2;
    i4_adm_dwt_band_t i4_dis_dwt2;
    i4_adm_dwt_band_t i4_decouple_r;
    i4_adm_dwt_band_t i4_decouple_a;
} AdmBuffer;

#ifndef NUM_BUFS_ADM
#define NUM_BUFS_ADM 30
#endif

typedef struct AdmCsf {
    uint16_t i_rfactor[3];
    uint32_t rfactor[3];
    float factor[3];
    double noise_weight;
} AdmCsf;

typedef void (*adm_dwt_decouple_cm_kernel)(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2],
        int n_vd, float num[2], float aim[2]);
typedef void (*i4_adm_dwt_decouple_cm_kernel)(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2],
        int n_vd, float num[2], float aim[2]);

typedef void (*adm_dwt2_lo_fn)(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h,
                               int src_stride, int dst_stride);

typedef struct AdmState {
    AdmBuffer buf;
    bool debug;
    bool adm_skip_aim;
    bool adm_approx_cube;
    adm_dwt_decouple_cm_kernel adm_dwt_decouple_cm;
    i4_adm_dwt_decouple_cm_kernel i4_adm_dwt_decouple_cm;
    bool adm_skip_scale0;
    adm_dwt2_lo_fn dwt2_lo;
    AdmCsf csf[2][4];
    double adm_csf_diag_scale;
    double adm_csf_scale;
    double adm_dlm_weight;
    double adm_enhn_gain_limit;
    double adm_norm_view_dist;
    double adm_norm_view_dist_extra;
    double adm_noise_weight;
    double adm_min_val;
    int adm_ref_display_height;
    int adm_csf_mode;
    VmafDictionary *feature_name_dict;
    // secondary feature-name dictionary, rendered as if adm_norm_view_dist ==
    // adm_norm_view_dist_extra; used to register the secondary viewing-distance
    // scores under the exact names a second model (at that viewing distance)
    // looks up. Only allocated when adm_norm_view_dist_extra > 0.
    VmafDictionary *feature_name_dict_extra;
} AdmState;

static inline int adm_n_view_dist(const AdmState *s)
{
    return s->adm_norm_view_dist_extra > 0.0 ? 2 : 1;
}

void adm_init_dispatch(AdmState *s);

void adm_csf_init(AdmState *s);

int adm_buffer_alloc(AdmBuffer *buf, int w, int h);
void adm_buffer_free(AdmBuffer *buf);
void dwt2_src_indices_filt(int **src_ind_y, int **src_ind_x, int w, int h);

void dwt2_tap_range(int n, int lo, int hi, int *tlo, int *thi);

void adm_dwt2_8_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h,
        int src_stride, int dst_stride, int i, int hvd_row, int col_in0, int col_in1);

void adm_dwt2_16_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h,
        int src_stride, int dst_stride, int i, int hvd_row, int col_in0, int col_in1);

static inline void adm_pipe_dwt_row(AdmBuffer *buf, int r, int dst_stride, int in0, int in1)
{
    buf->dwt2_row(buf->pipe_ref_src, &buf->ref_dwt2, buf, buf->pipe_w, buf->pipe_h, buf->pipe_ref_stride, dst_stride,
                  r, ADM_RING_ROW(r), in0, in1);
    buf->dwt2_row(buf->pipe_dis_src, &buf->dis_dwt2, buf, buf->pipe_w, buf->pipe_h, buf->pipe_dis_stride, dst_stride,
                  r, ADM_RING_ROW(r), in0, in1);
}

static inline void adm_pipe_dwt_row_s123(AdmBuffer *buf, int scale, int r, int dst_stride, int in0, int in1)
{
    buf->dwt2_row_s123((const int32_t *)buf->pipe_ref_src, (const int32_t *)buf->pipe_dis_src, buf, buf->pipe_w,
                       buf->pipe_h, buf->pipe_ref_stride, buf->pipe_dis_stride, dst_stride, scale, r,
                       ADM_RING_ROW(r), in0, in1);
}

void adm_decouple_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                      double adm_enhn_gain_limit, int32_t *adm_div_lookup);

void adm_dwt_decouple_cm(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2]);

void adm_decouple_s123_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                           double adm_enhn_gain_limit, int32_t *adm_div_lookup);

void adm_dwt2_s123_combined_row(const int32_t *i4_ref_scale, const int32_t *i4_curr_dis, AdmBuffer *buf, int w, int h,
        int ref_stride, int dis_stride, int dst_stride, int scale, int i, int hvd_row, int col_in0, int col_in1);

void i4_adm_dwt_decouple_cm(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2]);

void adm_csf_den_scale_row(const adm_dwt_band_t *src, int row, int left, int right, int src_stride, uint64_t out[3]);

void adm_csf_den_s123_row(const i4_adm_dwt_band_t *src, int scale, int row, int left, int right, int src_stride,
        uint32_t shift_cub, uint64_t out[3]);

/* Enhancement gain imposed on adm, must be >= 1.0, where 1.0 means the gain is completely disabled */
#ifndef DEFAULT_ADM_ENHN_GAIN_LIMIT
#define DEFAULT_ADM_ENHN_GAIN_LIMIT (100.0)
#endif // !DEFAULT_ADM_ENHN_GAIN_LIMIT

#ifndef DEFAULT_ADM_NORM_VIEW_DIST
#define DEFAULT_ADM_NORM_VIEW_DIST (3.0)
#endif // !DEFAULT_ADM_NORM_VIEW_DIST

#ifndef DEFAULT_ADM_REF_DISPLAY_HEIGHT
#define DEFAULT_ADM_REF_DISPLAY_HEIGHT (1080)
#endif // !DEFAULT_ADM_REF_DISPLAY_HEIGHT

#ifndef ADM_BORDER_FACTOR
#define ADM_BORDER_FACTOR (0.1)

static inline void adm_decouple_cols(int w, int *left, int *right)
{
    int l = w * ADM_BORDER_FACTOR - 0.5 - 1; // -1 for filter tap
    int r = w - l + 2; // +2 for filter tap
    *left = l < 0 ? 0 : l;
    *right = r > w ? w : r;
}

static inline int32_t adm_den_shift_accum_scale0(int w, int h)
{
    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    const int32_t shift = (int32_t)ceil(log2((h - 2 * top) * (w - 2 * left)) - 20);
    return shift > 0 ? shift : 0;
}

float adm_csf_den_scale_finish(uint64_t accum_h, uint64_t accum_v, uint64_t accum_d, int32_t shift_accum, int w, int h,
        const AdmCsf *csf);

static inline void adm_den_shifts_s123(int w, int h, uint32_t *shift_accum, uint32_t *shift_cub)
{
    const int left = w * ADM_BORDER_FACTOR - 0.5;
    const int top = h * ADM_BORDER_FACTOR - 0.5;
    *shift_cub = (uint32_t)ceil(log2(w - 2 * left));
    *shift_accum = (uint32_t)ceil(log2(h - 2 * top));
}

float adm_csf_den_s123_finish(uint64_t accum_h, uint64_t accum_v, uint64_t accum_d, int scale, uint32_t shift_accum,
        uint32_t shift_cub, int w, int h,
        const AdmCsf *csf);
#endif // !ADM_BORDER_FACTOR

/* noise multiplicative weight */
#ifndef DEFAULT_ADM_NOISE_WEIGHT
#define DEFAULT_ADM_NOISE_WEIGHT (0.03125)
#endif // !DEFAULT_ADM_NOISE_WEIGHT

/* CSF scale factor */
#ifndef DEFAULT_ADM_CSF_SCALE
#define DEFAULT_ADM_CSF_SCALE (1.0)
#endif // !DEFAULT_ADM_CSF_SCALE

/* CSF diagonal scale factor */
#ifndef DEFAULT_ADM_CSF_DIAG_SCALE
#define DEFAULT_ADM_CSF_DIAG_SCALE (1.0)
#endif // !DEFAULT_ADM_CSF_DIAG_SCALE

/* Default minimum value allowed for the feature */
#ifndef DEFAULT_ADM_MIN_VAL
#define DEFAULT_ADM_MIN_VAL (0.0)
#endif // !DEFAULT_ADM_MIN_VAL

/* Contrast sensitivity function */
enum ADM_CSF_MODE {
    ADM_CSF_MODE_WATSON97 = 0,
    ADM_CSF_MODE_BARTEN = 1,
    ADM_CSF_MODE_BARTEN_WATSON_BLEND = 2,
    ADM_CSF_MODE_BARTEN_WATSON_BLEND_MAE = 3,
};

/* Default contrast sensitivity function */
#ifndef DEFAULT_ADM_CSF_MODE
#define DEFAULT_ADM_CSF_MODE (ADM_CSF_MODE_WATSON97)
#endif // !DEFAULT_ADM_CSF_MODE

/* Default luminance level (in cd/m2) for contrast sensitivity function calculation */
#ifndef DEFAULT_ADM_CSF_LUM
#define DEFAULT_ADM_CSF_LUM (100.0)
#endif // !DEFAULT_ADM_CSF_LUM

static const int16_t dwt2_db2_coeffs_lo[10] = {15826, 27411, 7345, -4240};
static const int16_t dwt2_db2_coeffs_hi[10] = {-4240, -7345, 27411, -15826};

static const int32_t dwt2_db2_coeffs_lo_sum = 46342;
static const int32_t dwt2_db2_coeffs_hi_sum = 0;

#ifndef ONE_BY_15
#define ONE_BY_15 8738
#endif

#ifndef ONE_BY_30
#define ONE_BY_30 4369
#endif

#define ADM_CSF16_FLT_FRAC (8 * (ONE_BY_30 - 4096))
#define ADM_CSF16_RND_FRAC (8 * (ONE_BY_15 - 8192))

#ifndef I4_ONE_BY_15
#define I4_ONE_BY_15 286331153
#endif

/* ================= */
/* Noise floor model */
/* ================= */

/*
 * The following dwt visibility threshold parameters are taken from
 * "Visibility of Wavelet Quantization Noise"
 * by A. B. Watson, G. Y. Yang, J. A. Solomon and J. Villasenor
 * IEEE Trans. on Image Processing, Vol. 6, No 8, Aug. 1997
 * Page 1170, formula (7) and corresponding Table IV
 * Table IV has 2 entries for Cb and Cr thresholds
 * Chose those corresponding to subject "sfl" since they are lower
 * These thresholds were obtained and modeled for the 7-9 biorthogonal wavelet
 * basis
 */

/*
 * The following dwt visibility threshold parameters are taken from
 * "Visibility of Wavelet Quantization Noise"
 * by A. B. Watson, G. Y. Yang, J. A. Solomon and J. Villasenor
 * IEEE Trans. on Image Processing, Vol. 6, No 8, Aug. 1997
 * Page 1170, formula (7) and corresponding Table IV
 * Table IV has 2 entries for Cb and Cr thresholds
 * Chose those corresponding to subject "sfl" since they are lower
 * These thresholds were obtained and modeled for the 7-9 biorthogonal wavelet
 * basis
 */
struct dwt_model_params {
    float a;
    float k;
    float f0;
    float g[4];
};

// 0 -> Y, 1 -> Cb, 2 -> Cr
static const struct dwt_model_params dwt_7_9_YCbCr_threshold[3] = {
    {0.495f, 0.466f, 0.401f, {1.501f, 1.0f, 0.534f, 1.0f}},
    {1.633f, 0.353f, 0.209f, {1.520f, 1.0f, 0.502f, 1.0f}},
    {0.944f, 0.521f, 0.404f, {1.868f, 1.0f, 0.516f, 1.0f}}
};

/*
 * The following dwt basis function amplitudes, A(lambda,theta), are taken from
 * "Visibility of Wavelet Quantization Noise"
 * by A. B. Watson, G. Y. Yang, J. A. Solomon and J. Villasenor
 * IEEE Trans. on Image Processing, Vol. 6, No 8, Aug. 1997
 * Page 1172, Table V
 * The table has been transposed, i.e. it can be used directly to obtain
 * A[lambda][theta]
 * These amplitudes were calculated for the 7-9 biorthogonal wavelet basis
 */
static const float dwt_7_9_basis_function_amplitudes[6][4] = {
    {0.62171, 0.67234, 0.72709, 0.67234},
    {0.34537, 0.41317, 0.49428, 0.41317},
    {0.18004, 0.22727, 0.28688, 0.22727},
    {0.091401, 0.11792, 0.15214, 0.11792},
    {0.045943, 0.059758, 0.077727, 0.059758},
    {0.023013, 0.030018, 0.039156, 0.030018}};

#endif /* _FEATURE_ADM_H_ */
