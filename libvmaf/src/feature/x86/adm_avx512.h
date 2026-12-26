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

#ifndef X86_AVX512_ADM_H_
#define X86_AVX512_ADM_H_

#include <stdbool.h>

#include "feature/integer_adm.h"

void adm_dwt2_8_avx512_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h,
        int src_stride, int dst_stride, int i, int hvd_row, int col_in0, int col_in1);

void adm_decouple_avx512_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                             double adm_enhn_gain_limit, int32_t *adm_div_lookup);

void adm_decouple_s123_avx512_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                                  double adm_enhn_gain_limit, int32_t *adm_div_lookup);

void adm_dwt_decouple_cm_avx512(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2]);

void adm_dwt_decouple_cm_approx_avx512(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2]);

void i4_adm_dwt_decouple_cm_avx512(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2]);

void i4_adm_dwt_decouple_cm_approx_avx512(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2]);

void adm_dwt2_s123_combined_avx512_row(const int32_t *i4_ref_scale, const int32_t *i4_curr_dis, AdmBuffer *buf, int w, int h,
        int ref_stride, int dis_stride, int dst_stride, int scale, int i, int hvd_row, int col_in0, int col_in1);

void adm_dwt2_16_avx512_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h,
                            int src_stride, int dst_stride, int i, int hvd_row,
                            int col_in0, int col_in1);

void adm_csf_den_scale_avx512_row(const adm_dwt_band_t *src, int row, int left, int right, int src_stride, uint64_t out[3]);

void adm_csf_den_s123_avx512_row(const i4_adm_dwt_band_t *src, int scale, int row, int left, int right, int src_stride,
        uint32_t shift_cub, uint64_t out[3]);

#endif /* X86_AVX512_ADM_H_ */
