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

#ifndef X86_AVX2_CAMBI_H_
#define X86_AVX2_CAMBI_H_

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#include "feature/cambi.h"

void high_res_speedup_scale0_avx2(const CambiMaskArgs *mask_args, VmafPicture *mask_ring,
                                  VmafPicture *out_image, VmafPicture *out_mask,
                                  int width, int height, unsigned out_width, unsigned out_height);

void calculate_c_values_avx2(VmafPicture *pic, const VmafPicture *mask_pic,
                             const CambiCValueParams *prm, int width, int height,
                             const CambiMaskArgs *mask_args, CambiKernelOut *out);

#endif /* X86_AVX2_CAMBI_H_ */
