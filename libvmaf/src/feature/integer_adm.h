#ifndef FEATURE_ADM_H_
#define FEATURE_ADM_H_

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

static int32_t div_lookup[65537];
static const int32_t div_Q_factor = 1073741824; // 2^30

static inline void div_lookup_generator() {
    for (int i = 1; i <= 32768; ++i) {
        int32_t recip = (int32_t)(div_Q_factor / i);
        div_lookup[32768 + i] = recip;
        div_lookup[32768 - i] = 0 - recip;
    }
}

/*
 * Cube-term shift of adm_cm() at scale 0: ceil(log2(w) - sub) for the band
 * width w, or 0 where that is not positive (w <= 8 for sub 4, w <= 4 for
 * sub 3). Converting the negative double to uint32_t is undefined behaviour
 * (C11 6.3.1.4).
 */
static inline uint32_t adm_cm_cube_shift(int w, int sub) {
    const double shift = ceil(log2(w) - sub);
    return shift > 0 ? (uint32_t)shift : 0;
}

/*
 * Rounding term of a right shift by `shift`: 1 << (shift - 1), and 0 for a
 * shift of 0. pow(2, shift - 1) on a uint32_t shift of 0 is pow(2, 2^32 - 1),
 * and converting that infinity to uint32_t is undefined behaviour.
 */
static inline uint32_t adm_cm_round_term(uint32_t shift) {
    return shift ? (uint32_t)1 << (shift - 1) : 0;
}

typedef struct adm_dwt_band_t {
    int16_t *band_a; /* Low-pass V + low-pass H. */
    int16_t *band_v; /* Low-pass V + high-pass H. */
    int16_t *band_h; /* High-pass V + low-pass H. */
    int16_t *band_d; /* High-pass V + high-pass H. */
} adm_dwt_band_t;

typedef struct i4_adm_dwt_band_t {
    int32_t *band_a; /* Low-pass V + low-pass H. */
    int32_t *band_v; /* Low-pass V + high-pass H. */
    int32_t *band_h; /* High-pass V + low-pass H. */
    int32_t *band_d; /* High-pass V + high-pass H. */
} i4_adm_dwt_band_t;

typedef struct AdmBuffer {
    size_t ind_size_x, ind_size_y; // strides size for intermidate buffers
    void *data_buf;   // buffer for adm intermidiate data calculations
    void *tmp_ref;    // buffer for adm intermidiate data calculations
    void *buf_x_orig; // buffer for storing imgcoeff values along x.
    void *buf_y_orig; // buffer for storing imgcoeff values along y.
    int *ind_y[4], *ind_x[4];

    adm_dwt_band_t ref_dwt2;
    adm_dwt_band_t dis_dwt2;
    adm_dwt_band_t decouple_r;
    adm_dwt_band_t decouple_a;
    adm_dwt_band_t csf_a;
    adm_dwt_band_t csf_f;

    i4_adm_dwt_band_t i4_ref_dwt2;
    i4_adm_dwt_band_t i4_dis_dwt2;
    i4_adm_dwt_band_t i4_decouple_r;
    i4_adm_dwt_band_t i4_decouple_a;
    i4_adm_dwt_band_t i4_csf_a;
    i4_adm_dwt_band_t i4_csf_f;
} AdmBuffer;

#ifndef NUM_BUFS_ADM
#define NUM_BUFS_ADM 30
#endif

int adm_buffer_alloc(AdmBuffer *buf, int w, int h);
void adm_buffer_free(AdmBuffer *buf);
void dwt2_src_indices_filt(int **src_ind_y, int **src_ind_x, int w, int h);

void adm_dwt2_8(const uint8_t *src, const adm_dwt_band_t *dst,
                 AdmBuffer *buf, int w, int h, int src_stride, int dst_stride);

void adm_dwt2_16(const uint16_t *src, const adm_dwt_band_t *dst,
                  AdmBuffer *buf, int w, int h, int src_stride,
                  int dst_stride, int inp_size_bits);

void adm_decouple(AdmBuffer *buf, int w, int h, int stride,
                   double adm_enhn_gain_limit, int32_t *adm_div_lookup);

void adm_csf(AdmBuffer *buf, int w, int h, int stride,
             double adm_norm_view_dist, int adm_ref_display_height,
             int adm_csf_mode, double adm_csf_scale,
             double adm_csf_diag_scale, bool measure_aim);

float adm_cm(AdmBuffer *buf, int w, int h, int src_stride, int csf_a_stride,
             double adm_norm_view_dist, int adm_ref_display_height,
             int adm_csf_mode, double adm_csf_scale,
             double adm_csf_diag_scale, double adm_noise_weight,
             bool measure_aim);

void adm_decouple_s123(AdmBuffer *buf, int w, int h, int stride,
                        double adm_enhn_gain_limit, int32_t *adm_div_lookup);

void adm_dwt2_s123_combined(const int32_t *i4_ref_scale,
                             const int32_t *i4_curr_dis, AdmBuffer *buf,
                             int w, int h, int ref_stride, int dis_stride,
                             int dst_stride, int scale);

void i4_adm_csf(AdmBuffer *buf, int scale, int w, int h, int stride,
                 double adm_norm_view_dist, int adm_ref_display_height,
                 int adm_csf_mode, double adm_csf_scale,
                 double adm_csf_diag_scale, bool measure_aim);

float i4_adm_cm(AdmBuffer *buf, int w, int h, int src_stride,
                 int csf_a_stride, int scale, double adm_norm_view_dist,
                 int adm_ref_display_height, int adm_csf_mode,
                 double adm_csf_scale, double adm_csf_diag_scale,
                 double adm_noise_weight, bool measure_aim);

float adm_csf_den_scale(const adm_dwt_band_t *src, int w, int h,
                         int src_stride, double adm_norm_view_dist,
                         int adm_ref_display_height, int adm_csf_mode,
                         double adm_csf_scale, double adm_csf_diag_scale,
                         double adm_noise_weight);

float adm_csf_den_s123(const i4_adm_dwt_band_t *src, int scale, int w, int h,
                        int src_stride, double adm_norm_view_dist,
                        int adm_ref_display_height, int adm_csf_mode,
                        double adm_csf_scale, double adm_csf_diag_scale,
                        double adm_noise_weight);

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

#define DIVS(n, d) ((n) / (d))

static const int16_t dwt2_db2_coeffs_lo[10] = {15826, 27411, 7345, -4240};
static const int16_t dwt2_db2_coeffs_hi[10] = {-4240, -7345, 27411, -15826};

static const int32_t dwt2_db2_coeffs_lo_sum = 46342;
static const int32_t dwt2_db2_coeffs_hi_sum = 0;

#ifndef ONE_BY_15
#define ONE_BY_15 8738
#endif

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
