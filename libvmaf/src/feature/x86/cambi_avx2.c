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

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#include "libvmaf/picture.h"
#include "cambi_avx2.h"
#include "cambi.h"

#ifdef _MSC_VER
#include <intrin.h>
static inline int popcount32(uint32_t x) { return (int) __popcnt(x); }
static inline int ctz32(uint32_t x) { unsigned long i; _BitScanForward(&i, x); return (int) i; }
#else
static inline int popcount32(uint32_t x) { return __builtin_popcount(x); }
static inline int ctz32(uint32_t x) { return __builtin_ctz(x); }
#endif

static inline void decimate_row(const uint16_t *src, uint16_t *dst, unsigned width) {
    const __m256i mask = _mm256_set1_epi32(0xFFFF);
    unsigned j = 0;
    for (; j + 16 <= width; j += 16) {
        __m256i v1 = _mm256_loadu_si256((const __m256i*)&src[2 * j]);
        __m256i v2 = _mm256_loadu_si256((const __m256i*)&src[2 * j + 16]);
        v1 = _mm256_and_si256(v1, mask);
        v2 = _mm256_and_si256(v2, mask);
        __m256i packed = _mm256_packus_epi32(v1, v2);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_storeu_si256((__m256i*)&dst[j], packed);
    }
    for (; j < width; j++) {
        dst[j] = src[2 * j];
    }
}

// mode3 returns the duplicate among (a, b, c) if any pair matches, otherwise
// the unsigned min. Vectorized over 16 uint16 lanes.
static inline __m256i mode3_avx2(__m256i a, __m256i b, __m256i c) {
    __m256i ab_eq = _mm256_cmpeq_epi16(a, b);
    __m256i ac_eq = _mm256_cmpeq_epi16(a, c);
    __m256i bc_eq = _mm256_cmpeq_epi16(b, c);
    __m256i a_dup = _mm256_or_si256(ab_eq, ac_eq);
    __m256i min_abc = _mm256_min_epu16(_mm256_min_epu16(a, b), c);
    // result = a_dup ? a : (bc_eq ? b : min_abc).  blendv_epi8 works at 16-bit
    // granularity here because cmpeq_epi16 produces consistent byte patterns
    // (both bytes 0xFF or 0x00) within each 16-bit lane.
    __m256i res = _mm256_blendv_epi8(min_abc, b, bc_eq);
    res = _mm256_blendv_epi8(res, a, a_dup);
    return res;
}

static inline uint16_t hmax_epu16(__m256i v) {
    __m128i m = _mm_max_epu16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return (uint16_t)~_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(m, _mm_set1_epi32(-1))));
}

static inline __m256i source_clamp(__m256i v, __m256i lim, __m256i *vmax) {
    *vmax = _mm256_max_epu16(*vmax, v);
    return _mm256_min_epu16(v, lim);
}

static inline void source_convert_row(SourceState *ss, int row, uint16_t *dst) {
    const int width = ss->width;
    int j = 0;
    if (ss->bpc <= 8) {
        const uint8_t *src = ss->data + (ptrdiff_t)row * ss->stride;
        const int shift = 10 - ss->bpc;
        const __m128i sh = _mm_cvtsi32_si128(shift);
        if (ss->bpc < 8) {
            for (; j < width; j++) {
                uint16_t v = src[j];
                if (v > ss->max_val_seen) ss->max_val_seen = v;
                dst[j] = (uint16_t)(MIN(v, ss->max_val) << shift);
            }
            return;
        }
        for (; j + 16 <= width; j += 16) {
            __m256i v = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)&src[j]));
            _mm256_storeu_si256((__m256i *)&dst[j], _mm256_sll_epi16(v, sh));
        }
        for (; j < width; j++) dst[j] = (uint16_t)(src[j] << shift);
    } else {
        const __m256i lim = _mm256_set1_epi16((short)ss->max_val);
        __m256i vmax = _mm256_setzero_si256();
        uint16_t tmax = 0;
        const uint16_t *src = (const uint16_t *)(ss->data + (ptrdiff_t)row * ss->stride);
        if (ss->bpc <= 10) {
            const int shift = 10 - ss->bpc;
            const __m128i sh = _mm_cvtsi32_si128(shift);
            for (; j + 16 <= width; j += 16) {
                __m256i v = source_clamp(_mm256_loadu_si256((const __m256i *)&src[j]), lim, &vmax);
                _mm256_storeu_si256((__m256i *)&dst[j], _mm256_sll_epi16(v, sh));
            }
            for (; j < width; j++) {
                const uint16_t v = src[j];
                if (v > tmax) tmax = v;
                dst[j] = (uint16_t)(MIN(v, ss->max_val) << shift);
            }
        } else {
            const int shift = ss->bpc - 10;
            const __m128i sh = _mm_cvtsi32_si128(shift);
            const __m256i rnd = _mm256_set1_epi32(1 << (shift - 1));
            for (; j + 16 <= width; j += 16) {
                __m256i v = source_clamp(_mm256_loadu_si256((const __m256i *)&src[j]), lim, &vmax);
                __m256i lo = _mm256_srl_epi32(_mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)), rnd), sh);
                __m256i hi = _mm256_srl_epi32(_mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1)), rnd), sh);
                __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(lo, hi), 0xD8);
                _mm256_storeu_si256((__m256i *)&dst[j], packed);
            }
            for (; j < width; j++) {
                const uint16_t v = src[j];
                if (v > tmax) tmax = v;
                dst[j] = (uint16_t)((MIN(v, ss->max_val) + (1 << (shift - 1))) >> shift);
            }
        }
        const uint16_t m = MAX(hmax_epu16(vmax), tmax);
        if (m > ss->max_val_seen) ss->max_val_seen = m;
    }
}

static inline void source_run(SourceState *ss, int upto) {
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
            int j = 0;
            for (; j + 16 < width; j += 16) {
                __m256i s = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_loadu_si256((const __m256i *)&a[j]),
                                     _mm256_loadu_si256((const __m256i *)&a[j + 1])),
                    _mm256_add_epi16(_mm256_loadu_si256((const __m256i *)&b[j]),
                                     _mm256_loadu_si256((const __m256i *)&b[j + 1])));
                _mm256_storeu_si256((__m256i *)&out[j], _mm256_srli_epi16(s, 2));
            }
            for (; j < width - 1; j++)
                out[j] = (uint16_t)((a[j] + a[j + 1] + b[j] + b[j + 1]) >> 2);
            out[width - 1] = (uint16_t)((a[width - 1] + b[width - 1]) >> 1);
        } else {
            int j = 0;
            for (; j + 16 < width; j += 16) {
                __m256i s = _mm256_add_epi16(_mm256_loadu_si256((const __m256i *)&a[j]),
                                             _mm256_loadu_si256((const __m256i *)&a[j + 1]));
                _mm256_storeu_si256((__m256i *)&out[j], _mm256_srli_epi16(s, 1));
            }
            for (; j < width - 1; j++)
                out[j] = (uint16_t)((a[j] + a[j + 1]) >> 1);
            out[width - 1] = a[width - 1];
        }
    }
    if (upto + 1 > ss->next_row) ss->next_row = upto + 1;
}

static inline void filter_mode_run(FilterModeState *st, int upto) {
    if (upto > st->height - 1) upto = st->height - 1;
    uint16_t *data = st->data;
    uint16_t *buffer = st->buffer;
    const ptrdiff_t stride = st->stride;
    const uint16_t *src = st->src;
    const ptrdiff_t sstride = st->src_stride;
    const unsigned srm = st->src_row_mask, drm = st->row_mask;
    const bool copy_borders = src != data;
    const int width = st->width;
    int curr_line = st->curr_line;
    for (int i = st->next_i; i <= upto; i++) {
        // Horizontal pass: buffer[curr_line] = mode3(data[j-1], data[j], data[j+1])
        // for j in [1, width-2]; first and last column copied verbatim.
        const uint16_t *srow = &src[(ptrdiff_t)((unsigned)i & srm) * sstride];
        if (copy_borders && (i == 0 || i == st->height - 1))
            memcpy(&data[(ptrdiff_t)((unsigned)i & drm) * stride], srow, width * sizeof(uint16_t));
        buffer[curr_line * width + 0] = srow[0];
        int j = 1;
        // Vector loop: each iter writes buffer[j..j+15], which requires
        // j+15 <= width-2 (the last valid mode3 column), i.e. j+16 < width-1.
        for (; j + 16 < width - 1; j += 16) {
            __m256i a = _mm256_loadu_si256((const __m256i*)&srow[j - 1]);
            __m256i b = _mm256_loadu_si256((const __m256i*)&srow[j]);
            __m256i c = _mm256_loadu_si256((const __m256i*)&srow[j + 1]);
            _mm256_storeu_si256((__m256i*)&buffer[curr_line * width + j], mode3_avx2(a, b, c));
        }
        for (; j < width - 1; j++) {
            buffer[curr_line * width + j] = mode3(
                srow[j - 1], srow[j], srow[j + 1]);
        }
        buffer[curr_line * width + width - 1] = srow[width - 1];

        // Vertical pass: data[i-1] = mode3(buffer[0], buffer[1], buffer[2])
        if (i > 1) {
            uint16_t *drow = &data[(ptrdiff_t)((unsigned)(i - 1) & drm) * stride];
            int j2 = 0;
            for (; j2 + 16 <= width; j2 += 16) {
                __m256i a = _mm256_loadu_si256((const __m256i*)&buffer[0 * width + j2]);
                __m256i b = _mm256_loadu_si256((const __m256i*)&buffer[1 * width + j2]);
                __m256i c = _mm256_loadu_si256((const __m256i*)&buffer[2 * width + j2]);
                _mm256_storeu_si256((__m256i*)&drow[j2], mode3_avx2(a, b, c));
            }
            for (; j2 < width; j2++) {
                drow[j2] = mode3(
                    buffer[0 * width + j2], buffer[1 * width + j2], buffer[2 * width + j2]);
            }
        }
        curr_line = (curr_line + 1 == 3 ? 0 : curr_line + 1);
    }
    if (upto + 1 > st->next_i) st->next_i = upto + 1;
    st->curr_line = curr_line;
}

static inline void add_range(uint16_t *arr, int left, int right, int16_t delta) {
    const __m256i delta_v = _mm256_set1_epi16(delta);
    int col = left;
    for (; col + 15 < right; col += 16) {
        __m256i data = _mm256_loadu_si256((__m256i*) &arr[col]);
        _mm256_storeu_si256((__m256i*) &arr[col], _mm256_add_epi16(data, delta_v));
    }
    for (; col < right; col++) arr[col] += delta;
}

static void increment_range(uint16_t *arr, int left, int right) {
    add_range(arr, left, right, 1);
}

static void decrement_range(uint16_t *arr, int left, int right) {
    add_range(arr, left, right, -1);
}

static const _Alignas(32) uint32_t compress_lut[256][8] = {
    {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {1,0,0,0,0,0,0,0}, {0,1,0,0,0,0,0,0},
    {2,0,0,0,0,0,0,0}, {0,2,0,0,0,0,0,0}, {1,2,0,0,0,0,0,0}, {0,1,2,0,0,0,0,0},
    {3,0,0,0,0,0,0,0}, {0,3,0,0,0,0,0,0}, {1,3,0,0,0,0,0,0}, {0,1,3,0,0,0,0,0},
    {2,3,0,0,0,0,0,0}, {0,2,3,0,0,0,0,0}, {1,2,3,0,0,0,0,0}, {0,1,2,3,0,0,0,0},
    {4,0,0,0,0,0,0,0}, {0,4,0,0,0,0,0,0}, {1,4,0,0,0,0,0,0}, {0,1,4,0,0,0,0,0},
    {2,4,0,0,0,0,0,0}, {0,2,4,0,0,0,0,0}, {1,2,4,0,0,0,0,0}, {0,1,2,4,0,0,0,0},
    {3,4,0,0,0,0,0,0}, {0,3,4,0,0,0,0,0}, {1,3,4,0,0,0,0,0}, {0,1,3,4,0,0,0,0},
    {2,3,4,0,0,0,0,0}, {0,2,3,4,0,0,0,0}, {1,2,3,4,0,0,0,0}, {0,1,2,3,4,0,0,0},
    {5,0,0,0,0,0,0,0}, {0,5,0,0,0,0,0,0}, {1,5,0,0,0,0,0,0}, {0,1,5,0,0,0,0,0},
    {2,5,0,0,0,0,0,0}, {0,2,5,0,0,0,0,0}, {1,2,5,0,0,0,0,0}, {0,1,2,5,0,0,0,0},
    {3,5,0,0,0,0,0,0}, {0,3,5,0,0,0,0,0}, {1,3,5,0,0,0,0,0}, {0,1,3,5,0,0,0,0},
    {2,3,5,0,0,0,0,0}, {0,2,3,5,0,0,0,0}, {1,2,3,5,0,0,0,0}, {0,1,2,3,5,0,0,0},
    {4,5,0,0,0,0,0,0}, {0,4,5,0,0,0,0,0}, {1,4,5,0,0,0,0,0}, {0,1,4,5,0,0,0,0},
    {2,4,5,0,0,0,0,0}, {0,2,4,5,0,0,0,0}, {1,2,4,5,0,0,0,0}, {0,1,2,4,5,0,0,0},
    {3,4,5,0,0,0,0,0}, {0,3,4,5,0,0,0,0}, {1,3,4,5,0,0,0,0}, {0,1,3,4,5,0,0,0},
    {2,3,4,5,0,0,0,0}, {0,2,3,4,5,0,0,0}, {1,2,3,4,5,0,0,0}, {0,1,2,3,4,5,0,0},
    {6,0,0,0,0,0,0,0}, {0,6,0,0,0,0,0,0}, {1,6,0,0,0,0,0,0}, {0,1,6,0,0,0,0,0},
    {2,6,0,0,0,0,0,0}, {0,2,6,0,0,0,0,0}, {1,2,6,0,0,0,0,0}, {0,1,2,6,0,0,0,0},
    {3,6,0,0,0,0,0,0}, {0,3,6,0,0,0,0,0}, {1,3,6,0,0,0,0,0}, {0,1,3,6,0,0,0,0},
    {2,3,6,0,0,0,0,0}, {0,2,3,6,0,0,0,0}, {1,2,3,6,0,0,0,0}, {0,1,2,3,6,0,0,0},
    {4,6,0,0,0,0,0,0}, {0,4,6,0,0,0,0,0}, {1,4,6,0,0,0,0,0}, {0,1,4,6,0,0,0,0},
    {2,4,6,0,0,0,0,0}, {0,2,4,6,0,0,0,0}, {1,2,4,6,0,0,0,0}, {0,1,2,4,6,0,0,0},
    {3,4,6,0,0,0,0,0}, {0,3,4,6,0,0,0,0}, {1,3,4,6,0,0,0,0}, {0,1,3,4,6,0,0,0},
    {2,3,4,6,0,0,0,0}, {0,2,3,4,6,0,0,0}, {1,2,3,4,6,0,0,0}, {0,1,2,3,4,6,0,0},
    {5,6,0,0,0,0,0,0}, {0,5,6,0,0,0,0,0}, {1,5,6,0,0,0,0,0}, {0,1,5,6,0,0,0,0},
    {2,5,6,0,0,0,0,0}, {0,2,5,6,0,0,0,0}, {1,2,5,6,0,0,0,0}, {0,1,2,5,6,0,0,0},
    {3,5,6,0,0,0,0,0}, {0,3,5,6,0,0,0,0}, {1,3,5,6,0,0,0,0}, {0,1,3,5,6,0,0,0},
    {2,3,5,6,0,0,0,0}, {0,2,3,5,6,0,0,0}, {1,2,3,5,6,0,0,0}, {0,1,2,3,5,6,0,0},
    {4,5,6,0,0,0,0,0}, {0,4,5,6,0,0,0,0}, {1,4,5,6,0,0,0,0}, {0,1,4,5,6,0,0,0},
    {2,4,5,6,0,0,0,0}, {0,2,4,5,6,0,0,0}, {1,2,4,5,6,0,0,0}, {0,1,2,4,5,6,0,0},
    {3,4,5,6,0,0,0,0}, {0,3,4,5,6,0,0,0}, {1,3,4,5,6,0,0,0}, {0,1,3,4,5,6,0,0},
    {2,3,4,5,6,0,0,0}, {0,2,3,4,5,6,0,0}, {1,2,3,4,5,6,0,0}, {0,1,2,3,4,5,6,0},
    {7,0,0,0,0,0,0,0}, {0,7,0,0,0,0,0,0}, {1,7,0,0,0,0,0,0}, {0,1,7,0,0,0,0,0},
    {2,7,0,0,0,0,0,0}, {0,2,7,0,0,0,0,0}, {1,2,7,0,0,0,0,0}, {0,1,2,7,0,0,0,0},
    {3,7,0,0,0,0,0,0}, {0,3,7,0,0,0,0,0}, {1,3,7,0,0,0,0,0}, {0,1,3,7,0,0,0,0},
    {2,3,7,0,0,0,0,0}, {0,2,3,7,0,0,0,0}, {1,2,3,7,0,0,0,0}, {0,1,2,3,7,0,0,0},
    {4,7,0,0,0,0,0,0}, {0,4,7,0,0,0,0,0}, {1,4,7,0,0,0,0,0}, {0,1,4,7,0,0,0,0},
    {2,4,7,0,0,0,0,0}, {0,2,4,7,0,0,0,0}, {1,2,4,7,0,0,0,0}, {0,1,2,4,7,0,0,0},
    {3,4,7,0,0,0,0,0}, {0,3,4,7,0,0,0,0}, {1,3,4,7,0,0,0,0}, {0,1,3,4,7,0,0,0},
    {2,3,4,7,0,0,0,0}, {0,2,3,4,7,0,0,0}, {1,2,3,4,7,0,0,0}, {0,1,2,3,4,7,0,0},
    {5,7,0,0,0,0,0,0}, {0,5,7,0,0,0,0,0}, {1,5,7,0,0,0,0,0}, {0,1,5,7,0,0,0,0},
    {2,5,7,0,0,0,0,0}, {0,2,5,7,0,0,0,0}, {1,2,5,7,0,0,0,0}, {0,1,2,5,7,0,0,0},
    {3,5,7,0,0,0,0,0}, {0,3,5,7,0,0,0,0}, {1,3,5,7,0,0,0,0}, {0,1,3,5,7,0,0,0},
    {2,3,5,7,0,0,0,0}, {0,2,3,5,7,0,0,0}, {1,2,3,5,7,0,0,0}, {0,1,2,3,5,7,0,0},
    {4,5,7,0,0,0,0,0}, {0,4,5,7,0,0,0,0}, {1,4,5,7,0,0,0,0}, {0,1,4,5,7,0,0,0},
    {2,4,5,7,0,0,0,0}, {0,2,4,5,7,0,0,0}, {1,2,4,5,7,0,0,0}, {0,1,2,4,5,7,0,0},
    {3,4,5,7,0,0,0,0}, {0,3,4,5,7,0,0,0}, {1,3,4,5,7,0,0,0}, {0,1,3,4,5,7,0,0},
    {2,3,4,5,7,0,0,0}, {0,2,3,4,5,7,0,0}, {1,2,3,4,5,7,0,0}, {0,1,2,3,4,5,7,0},
    {6,7,0,0,0,0,0,0}, {0,6,7,0,0,0,0,0}, {1,6,7,0,0,0,0,0}, {0,1,6,7,0,0,0,0},
    {2,6,7,0,0,0,0,0}, {0,2,6,7,0,0,0,0}, {1,2,6,7,0,0,0,0}, {0,1,2,6,7,0,0,0},
    {3,6,7,0,0,0,0,0}, {0,3,6,7,0,0,0,0}, {1,3,6,7,0,0,0,0}, {0,1,3,6,7,0,0,0},
    {2,3,6,7,0,0,0,0}, {0,2,3,6,7,0,0,0}, {1,2,3,6,7,0,0,0}, {0,1,2,3,6,7,0,0},
    {4,6,7,0,0,0,0,0}, {0,4,6,7,0,0,0,0}, {1,4,6,7,0,0,0,0}, {0,1,4,6,7,0,0,0},
    {2,4,6,7,0,0,0,0}, {0,2,4,6,7,0,0,0}, {1,2,4,6,7,0,0,0}, {0,1,2,4,6,7,0,0},
    {3,4,6,7,0,0,0,0}, {0,3,4,6,7,0,0,0}, {1,3,4,6,7,0,0,0}, {0,1,3,4,6,7,0,0},
    {2,3,4,6,7,0,0,0}, {0,2,3,4,6,7,0,0}, {1,2,3,4,6,7,0,0}, {0,1,2,3,4,6,7,0},
    {5,6,7,0,0,0,0,0}, {0,5,6,7,0,0,0,0}, {1,5,6,7,0,0,0,0}, {0,1,5,6,7,0,0,0},
    {2,5,6,7,0,0,0,0}, {0,2,5,6,7,0,0,0}, {1,2,5,6,7,0,0,0}, {0,1,2,5,6,7,0,0},
    {3,5,6,7,0,0,0,0}, {0,3,5,6,7,0,0,0}, {1,3,5,6,7,0,0,0}, {0,1,3,5,6,7,0,0},
    {2,3,5,6,7,0,0,0}, {0,2,3,5,6,7,0,0}, {1,2,3,5,6,7,0,0}, {0,1,2,3,5,6,7,0},
    {4,5,6,7,0,0,0,0}, {0,4,5,6,7,0,0,0}, {1,4,5,6,7,0,0,0}, {0,1,4,5,6,7,0,0},
    {2,4,5,6,7,0,0,0}, {0,2,4,5,6,7,0,0}, {1,2,4,5,6,7,0,0}, {0,1,2,4,5,6,7,0},
    {3,4,5,6,7,0,0,0}, {0,3,4,5,6,7,0,0}, {1,3,4,5,6,7,0,0}, {0,1,3,4,5,6,7,0},
    {2,3,4,5,6,7,0,0}, {0,2,3,4,5,6,7,0}, {1,2,3,4,5,6,7,0}, {0,1,2,3,4,5,6,7}
};

static void calculate_c_values_row_avx2(const CambiWindow *w, const CambiCValueParams *prm,
                                        int row, CambiCList *list)
{
    const __m256i col_base = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i width_v = _mm256_set1_epi32(w->width);
    const __m256i num_diffs_v = _mm256_set1_epi32(prm->num_diffs);
    const __m256i vlt_luma_v = _mm256_set1_epi32(prm->vlt_luma);
    const __m256i lo16_mask = _mm256_set1_epi32(0xFFFF);
    const __m256i all_ones = _mm256_set1_epi32(-1);
    const __m256i band_offset_v = _mm256_set1_epi32((int)prm->num_diffs + (int)prm->v_band_base);
    const __m256i band_max_v = _mm256_set1_epi32((int)prm->v_band_size - 1);
    const __m256i window_area_v = _mm256_set1_epi32((int)prm->window_size * (int)prm->window_size);
    const __m256i zero = _mm256_setzero_si256();

    const uint16_t *image_row = &w->image[((unsigned)row & w->image_row_mask) * w->stride];
    const uint16_t *mask_row  = &w->mask[((unsigned)row & w->mask_row_mask) * w->stride];

    int col = 0;
    // Vector loop: require at least one extra column past the chunk so the
    // 4-byte vpgatherdd at the worst-case lane never overruns the histogram buffer.
    for (; col + 8 < w->width; col += 8) {
        // Load 8 mask values, promote to int32, build active mask.
        __m128i mask16 = _mm_loadu_si128((const __m128i*)&mask_row[col]);
        __m256i mask32 = _mm256_cvtepu16_epi32(mask16);
        __m256i mask_active = _mm256_cmpgt_epi32(mask32, zero);

        // Skip the entire chunk if no lane is active.
        if (_mm256_testz_si256(mask_active, mask_active))
            continue;

        __m128i img16 = _mm_loadu_si128((const __m128i*)&image_row[col]);
        __m256i value_v = _mm256_add_epi32(_mm256_cvtepu16_epi32(img16), num_diffs_v);

        // compact_v = value_v - band_offset, clamped to [0, band_max] for safe gathers
        __m256i compact_v = _mm256_sub_epi32(value_v, band_offset_v);
        compact_v = _mm256_max_epi32(compact_v, zero);
        compact_v = _mm256_min_epi32(compact_v, band_max_v);

        __m256i col_v = _mm256_add_epi32(_mm256_set1_epi32(col), col_base);

        __m256i p0_idx = _mm256_add_epi32(_mm256_mullo_epi32(compact_v, width_v), col_v);
        __m256i p0 = _mm256_and_si256(
            _mm256_i32gather_epi32((const int*)w->histograms, p0_idx, 2), lo16_mask);

        const __m256i total = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)&window_total(w)[col]));
        const __m256i not_flat = _mm256_andnot_si256(_mm256_cmpeq_epi32(p0, total), mask_active);
        if (_mm256_testz_si256(not_flat, not_flat))
            continue;

        __m256 c_value = _mm256_setzero_ps();

        for (int d = 0; d < prm->num_diffs; d++) {
            int delta_plus = prm->all_diffs[prm->num_diffs + d + 1];
            int delta_minus = prm->all_diffs[prm->num_diffs - d - 1];
            int weight = prm->diff_weights[d];
            int tvi_thresh = prm->tvi_for_diff[d];

            // pred_a = (value <= tvi_thresh) = NOT (value > tvi_thresh)
            __m256i pred_a_neg = _mm256_cmpgt_epi32(value_v, _mm256_set1_epi32(tvi_thresh));
            __m256i pred_a = _mm256_xor_si256(pred_a_neg, all_ones);

            __m256i value_plus = _mm256_add_epi32(value_v, _mm256_set1_epi32(delta_plus));
            __m256i pred_b = _mm256_cmpgt_epi32(value_plus, vlt_luma_v);
            __m256i predicate = _mm256_and_si256(pred_a, pred_b);

            if (_mm256_testz_si256(predicate, predicate)) continue;

            // compact p1/p2 indices, clamped for safe gathers; track OOB lanes to zero them
            __m256i compact_plus_raw = _mm256_add_epi32(compact_v, _mm256_set1_epi32(delta_plus));
            __m256i compact_plus = _mm256_min_epi32(compact_plus_raw, band_max_v);

            __m256i compact_minus_raw = _mm256_add_epi32(compact_v, _mm256_set1_epi32(delta_minus));
            __m256i p2_inbounds = _mm256_cmpgt_epi32(compact_minus_raw, _mm256_set1_epi32(-1));
            __m256i compact_minus = _mm256_max_epi32(compact_minus_raw, zero);

            // p_1 / p_2 gathers
            __m256i p1_idx = _mm256_add_epi32(_mm256_mullo_epi32(compact_plus, width_v), col_v);
            __m256i p1 = _mm256_and_si256(
                _mm256_i32gather_epi32((const int*)w->histograms, p1_idx, 2), lo16_mask);

            __m256i p2_idx = _mm256_add_epi32(_mm256_mullo_epi32(compact_minus, width_v), col_v);
            __m256i p2 = _mm256_and_si256(
                _mm256_i32gather_epi32((const int*)w->histograms, p2_idx, 2), lo16_mask);
            p2 = _mm256_and_si256(p2, p2_inbounds);

            __m256i p_max = _mm256_max_epu32(p1, p2);
            __m256i denom = _mm256_add_epi32(p_max, p0);
            denom = _mm256_min_epi32(denom, window_area_v);

            // num = (float)(weight * p_0 * p_max), all uint16-bounded so int32 mul fits
            __m256i num_int = _mm256_mullo_epi32(_mm256_set1_epi32(weight),
                                                  _mm256_mullo_epi32(p0, p_max));
            __m256 num_f = _mm256_cvtepi32_ps(num_int);

            // rcp = reciprocal_lut[denom]; LUT is small, hot in L1
            __m256 rcp = _mm256_i32gather_ps(prm->reciprocal_lut, denom, 4);

            __m256 val = _mm256_mul_ps(num_f, rcp);
            // mask off lanes where predicate is false
            val = _mm256_and_ps(val, _mm256_castsi256_ps(predicate));
            c_value = _mm256_max_ps(c_value, val);
        }

        // Apply mask: lanes with mask == 0 keep 0
        c_value = _mm256_and_ps(c_value, _mm256_castsi256_ps(mask_active));
        const int nz = _mm256_movemask_ps(_mm256_cmp_ps(c_value, _mm256_setzero_ps(), _CMP_NEQ_UQ));
        if (nz) {
            const __m256i perm = _mm256_load_si256((const __m256i *)compress_lut[nz]);
            _mm256_storeu_ps(list->val + list->count, _mm256_permutevar8x32_ps(c_value, perm));
            _mm256_storeu_si256((__m256i *)(list->idx + list->count),
                                _mm256_add_epi32(perm, _mm256_set1_epi32((int)((uint32_t)row * (uint32_t)w->width + (uint32_t)col))));
            list->count += (uint32_t)popcount32((uint32_t)nz);
        }
    }

    // Scalar tail
    for (; col < w->width; col++) {
        const float res = calculate_c_value_pixel(w, prm, image_row, mask_row, col);
        if (res != 0.0f) {
            list->idx[list->count] = (uint32_t)row * (uint32_t)w->width + (uint32_t)col;
            list->val[list->count] = res;
            list->count++;
        }
    }
}

static inline void spatial_mask_row(SpatialMaskState *st, int i, bool output) {
    const int width = st->width, pad = st->pad;
    uint8_t *dbuf = st->dbuf;
    uint8_t *hrow = st->ring + (size_t)(i % MASK_FILTER_SIZE) * width;
    uint8_t *vsum = st->vsum;
    uint16_t *mrow = output ? &st->mask[(ptrdiff_t)(((unsigned)(i - pad)) & st->mask_row_mask) * st->mask_stride] : NULL;
    const uint32_t t = st->mask_index > 127 ? 127 : st->mask_index;

    if (i < st->height) {
        const uint16_t *cur = &st->image[(ptrdiff_t)((unsigned)i & st->image_row_mask) * st->stride];
        const uint16_t *nxt = &st->image[(ptrdiff_t)((unsigned)(i + 1) & st->image_row_mask) * st->stride];
        const bool last_row = i == st->height - 1;
        const __m256i ones = _mm256_set1_epi8(1);
        int j = 0;
        for (; j + 32 <= width - 1; j += 32) {
            __m256i e0 = _mm256_cmpeq_epi16(_mm256_loadu_si256((const __m256i *)&cur[j]),
                                            _mm256_loadu_si256((const __m256i *)&cur[j + 1]));
            __m256i e1 = _mm256_cmpeq_epi16(_mm256_loadu_si256((const __m256i *)&cur[j + 16]),
                                            _mm256_loadu_si256((const __m256i *)&cur[j + 17]));
            if (!last_row) {
                e0 = _mm256_and_si256(e0, _mm256_cmpeq_epi16(_mm256_loadu_si256((const __m256i *)&cur[j]),
                                                             _mm256_loadu_si256((const __m256i *)&nxt[j])));
                e1 = _mm256_and_si256(e1, _mm256_cmpeq_epi16(_mm256_loadu_si256((const __m256i *)&cur[j + 16]),
                                                             _mm256_loadu_si256((const __m256i *)&nxt[j + 16])));
            }
            __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(e0, e1), 0xD8);
            _mm256_storeu_si256((__m256i *)&dbuf[pad + j], _mm256_and_si256(packed, ones));
        }
        for (; j < width; j++) {
            const bool horiz = j == width - 1 || cur[j] == cur[j + 1];
            const bool vert = last_row || cur[j] == nxt[j];
            dbuf[pad + j] = (uint8_t)(horiz && vert);
        }
    } else {
        memset(&dbuf[pad], 0, width);
    }

    const __m256i midx = _mm256_set1_epi8((char)t);
    int j = 0;
    for (; j + 32 <= width; j += 32) {
        __m256i h = _mm256_loadu_si256((const __m256i *)&dbuf[j]);
        for (int k = 1; k < MASK_FILTER_SIZE; k++)
            h = _mm256_add_epi8(h, _mm256_loadu_si256((const __m256i *)&dbuf[j + k]));
        __m256i old = _mm256_loadu_si256((const __m256i *)&hrow[j]);
        _mm256_storeu_si256((__m256i *)&hrow[j], h);
        __m256i v = _mm256_loadu_si256((const __m256i *)&vsum[j]);
        v = _mm256_sub_epi8(_mm256_add_epi8(v, h), old);
        _mm256_storeu_si256((__m256i *)&vsum[j], v);
        if (output) {
            __m256i f = _mm256_and_si256(_mm256_cmpgt_epi8(v, midx), _mm256_set1_epi8(1));
            _mm256_storeu_si256((__m256i *)&mrow[j], _mm256_cvtepu8_epi16(_mm256_castsi256_si128(f)));
            _mm256_storeu_si256((__m256i *)&mrow[j + 16], _mm256_cvtepu8_epi16(_mm256_extracti128_si256(f, 1)));
        }
    }
    for (; j < width; j++) {
        unsigned h = 0;
        for (int k = 0; k < MASK_FILTER_SIZE; k++) h += dbuf[j + k];
        const uint8_t old = hrow[j];
        hrow[j] = (uint8_t)h;
        const uint8_t v = (uint8_t)(vsum[j] + h - old);
        vsum[j] = v;
        if (output) mrow[j] = (uint16_t)(v > st->mask_index);
    }
}

void high_res_speedup_scale0_avx2(const CambiMaskArgs *mask_args, VmafPicture *mask_ring,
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
    if (mask_args->source_max && ss.max_val_seen > *mask_args->source_max) *mask_args->source_max = ss.max_val_seen;
}

static inline uint32_t nonzero_bits16(const uint16_t *p) {
    const __m256i v = _mm256_loadu_si256((const __m256i *)p);
    const __m256i z = _mm256_cmpeq_epi16(v, _mm256_setzero_si256());
    return ~(uint32_t)_mm256_movemask_epi8(z) & 0x55555555u;
}

static inline uint32_t slide_change_bits16(const CambiWindow *w, int i, int j) {
    const unsigned sub_row = (unsigned)(i - w->pad_size - 1), add_row = (unsigned)(i + w->pad_size);
    const __m256i base = _mm256_set1_epi16((short)w->v_band_base);
    const __m256i sz1 = _mm256_set1_epi16((short)(w->v_band_size - 1));
    const __m256i zero = _mm256_setzero_si256();
    __m256i code[2];
    for (int k = 0; k < 2; k++) {
        const unsigned row = k ? add_row : sub_row;
        const __m256i m = _mm256_loadu_si256((const __m256i *)&w->mask[(row & w->mask_row_mask) * w->stride + j]);
        const __m256i d = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)&w->image[(row & w->image_row_mask) * w->stride + j]), base);
        const __m256i counted = _mm256_andnot_si256(_mm256_cmpeq_epi16(m, zero), _mm256_cmpeq_epi16(_mm256_min_epu16(d, sz1), d));
        code[k] = _mm256_blendv_epi8(_mm256_set1_epi16(-1), d, counted);
    }
    const __m256i eq = _mm256_cmpeq_epi16(code[0], code[1]);
    return ~(uint32_t)_mm256_movemask_epi8(eq) & 0x55555555u;
}

static inline uint32_t slide_scan_bits16(const CambiWindow *w, int i, int j) {
    const unsigned sub_row = (unsigned)(i - w->pad_size - 1), add_row = (unsigned)(i + w->pad_size);
    const uint32_t bits = nonzero_bits16(&w->mask[(sub_row & w->mask_row_mask) * w->stride + j]) |
                          nonzero_bits16(&w->mask[(add_row & w->mask_row_mask) * w->stride + j]);
    return bits ? bits & slide_change_bits16(w, i, j) : 0;
}

#define SCAN_DENSE_COLUMNS 8

static inline void cambi_range_trapezoid_avx2(uint16_t *arr, int lo, int hi, int plateau, bool inc) {
    const __m256i iota = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i lo_m1 = _mm256_set1_epi16((short)(lo - 1));
    const __m256i hi_p1 = _mm256_set1_epi16((short)(hi + 1));
    const __m256i top = _mm256_set1_epi16((short)plateau);
    int c = lo;
    for (; c + 15 <= hi; c += 16) {
        const __m256i cv = _mm256_add_epi16(_mm256_set1_epi16((short)c), iota);
        const __m256i d = _mm256_min_epi16(_mm256_min_epi16(_mm256_sub_epi16(cv, lo_m1), _mm256_sub_epi16(hi_p1, cv)), top);
        __m256i data = _mm256_loadu_si256((__m256i *)&arr[c]);
        data = inc ? _mm256_add_epi16(data, d) : _mm256_sub_epi16(data, d);
        _mm256_storeu_si256((__m256i *)&arr[c], data);
    }
    if (c <= hi) {
        const int c0 = hi - 15;
        const __m256i cv = _mm256_add_epi16(_mm256_set1_epi16((short)c0), iota);
        __m256i d = _mm256_min_epi16(_mm256_min_epi16(_mm256_sub_epi16(cv, lo_m1), _mm256_sub_epi16(hi_p1, cv)), top);
        d = _mm256_and_si256(d, _mm256_cmpgt_epi16(cv, _mm256_set1_epi16((short)(c - 1))));
        __m256i data = _mm256_loadu_si256((__m256i *)&arr[c0]);
        data = inc ? _mm256_add_epi16(data, d) : _mm256_sub_epi16(data, d);
        _mm256_storeu_si256((__m256i *)&arr[c0], data);
    }
}

typedef struct HistRun {
    int v;
    int start;
    int len;
} HistRun;

static inline void hist_run_flush(HistRun *r, const CambiWindow *w, bool inc) {
    uint16_t *histograms = w->histograms;
    const int width = w->width, pad_size = w->pad_size;
    if (r->len == 1) {
        uint16_t *h = &histograms[r->v * width];
        if (inc) increment_range(h, r->start - pad_size, r->start + pad_size + 1);
        else decrement_range(h, r->start - pad_size, r->start + pad_size + 1);
    } else if (r->len > 1) {
        const int window = 2 * pad_size + 1;
        cambi_range_trapezoid_avx2(&histograms[r->v * width], r->start - pad_size,
                                   r->start + r->len - 1 + pad_size, r->len < window ? r->len : window, inc);
    }
    r->len = 0;
}

static inline void hist_run_add(HistRun *r, int v, int j, const CambiWindow *w, bool inc) {
    if (r->len && r->v == v && r->start + r->len == j) { r->len++; return; }
    hist_run_flush(r, w, inc);
    r->v = v; r->start = j; r->len = 1;
}

static FORCE_INLINE void uh_slide_run(const CambiWindow *w, int i, int j, HistRun *sub, HistRun *add,
                                      HistRun *tot_sub, HistRun *tot_add) {
    uint16_t v_sub, v_add;
    bool sub_in, add_in;
    window_slide_pixels(w, i, j, &sub_in, &v_sub, &add_in, &v_add);
    if (sub_in && add_in && v_sub == v_add) return;
    if (sub_in) hist_run_add(sub, v_sub - w->v_band_base, j, w, false);
    if (add_in) hist_run_add(add, v_add - w->v_band_base, j, w, true);
    if (sub_in != add_in) {
        if (sub_in) hist_run_add(tot_sub, w->v_band_size, j, w, false);
        else hist_run_add(tot_add, w->v_band_size, j, w, true);
    }
}

#define SCAN_INTERIOR(j_begin, j_end, MASKBITS_EXPR, CALL)                         \
    do {                                                                           \
        int j = (j_begin);                                                         \
        for (; j + 16 <= (j_end); j += 16) {                                       \
            uint32_t bits_ = (MASKBITS_EXPR);                                      \
            if (popcount32(bits_) >= SCAN_DENSE_COLUMNS) {                 \
            \
                for (int jj = j; jj < j + 16; jj++) {                              \
                    CALL;                                                          \
                }                                                                  \
                continue;                                                          \
            }                                                                      \
            while (bits_) {                                                        \
                const int jj = j + (ctz32(bits_) >> 1);                    \
                CALL;                                                              \
                bits_ &= bits_ - 1;                                                \
            }                                                                      \
        }                                                                          \
        for (; j < (j_end); j++) {                                                 \
            const int jj = j;                                                      \
            CALL;                                                                  \
        }                                                                          \
    } while (0)

void calculate_c_values_avx2(VmafPicture *pic, const VmafPicture *mask_pic,
                             const CambiCValueParams *prm, int width, int height,
                             const CambiMaskArgs *mask_args, CambiKernelOut *out) {
    SourceState ss;
    if (mask_args)
        source_init(&ss, mask_args->source, mask_args->source_dither, mask_args->source_buffer, width, height);
    FilterModeState fm;
    filter_mode_init(&fm, pic, mask_args ? &ss : NULL, width, height, prm->filter_mode_buffer);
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
    const uint16_t *mask = w.mask;
    const ptrdiff_t stride = w.stride;
    const unsigned mrm = w.mask_row_mask;

    memset(prm->histograms, 0, width * (prm->v_band_size + 1) * sizeof(uint16_t));

    for (int i = 0; i < pad_size; i++) {
        if (ms) spatial_mask_advance(ms, i + mask_ahead);
        filter_mode_run(&fm, i + 1);
        for (int j = 0; j < pad_size; j++)
            update_histogram_add_edge_first_pass(&w, i, j);
        SCAN_INTERIOR(pad_size, width - pad_size - 1, nonzero_bits16(&mask[((unsigned)i & mrm) * stride + j]),
            update_histogram_add_first_pass(&w, i, jj));
        for (int j = MAX(width - pad_size - 1, pad_size); j < width; j++)
            update_histogram_add_edge_first_pass(&w, i, j);
    }

    for (int i = 0; i < pad_size + 1; i++) {
        if (ms) spatial_mask_advance(ms, i + pad_size + mask_ahead);
        filter_mode_run(&fm, i + pad_size + 1);
        if (i + pad_size < height) {
            for (int j = 0; j < pad_size; j++)
                update_histogram_add_edge(&w, i, j);
            SCAN_INTERIOR(pad_size, width - pad_size - 1, nonzero_bits16(&mask[((unsigned)(i + pad_size) & mrm) * stride + j]),
                update_histogram_add(&w, i, jj));
            for (int j = MAX(width - pad_size - 1, pad_size); j < width; j++)
                update_histogram_add_edge(&w, i, j);
        }
        calculate_c_values_row_avx2(&w, prm, i, out->list);
        if (out->decimate) decimate(out->decimate, &dec_next, pic, mask_pic, &fm, ms, height, i - pad_size);
    }
    for (int i = pad_size + 1; i < height - pad_size; i++) {
        if (ms) spatial_mask_advance(ms, i + pad_size + mask_ahead);
        filter_mode_run(&fm, i + pad_size + 1);
        for (int j = 0; j < pad_size; j++)
            uh_slide_edge(&w, i, j);
        HistRun run_sub = {0, 0, 0}, run_add = {0, 0, 0}, run_tsub = {0, 0, 0}, run_tadd = {0, 0, 0};
        SCAN_INTERIOR(pad_size, width - pad_size - 1, slide_scan_bits16(&w, i, j),
            uh_slide_run(&w, i, jj, &run_sub, &run_add, &run_tsub, &run_tadd));
        hist_run_flush(&run_sub, &w, false);
        hist_run_flush(&run_add, &w, true);
        hist_run_flush(&run_tsub, &w, false);
        hist_run_flush(&run_tadd, &w, true);
        for (int j = MAX(width - pad_size - 1, pad_size); j < width; j++)
            uh_slide_edge(&w, i, j);
        calculate_c_values_row_avx2(&w, prm, i, out->list);
        if (out->decimate) decimate(out->decimate, &dec_next, pic, mask_pic, &fm, ms, height, i - pad_size);
    }
    for (int i = height - pad_size; i < height; i++) {
        if (i - pad_size - 1 >= 0) {
            for (int j = 0; j < pad_size; j++)
                update_histogram_subtract_edge(&w, i, j);
            SCAN_INTERIOR(pad_size, width - pad_size - 1, nonzero_bits16(&mask[((unsigned)(i - pad_size - 1) & mrm) * stride + j]),
                update_histogram_subtract(&w, i, jj));
            for (int j = MAX(width - pad_size - 1, pad_size); j < width; j++)
                update_histogram_subtract_edge(&w, i, j);
        }
        calculate_c_values_row_avx2(&w, prm, i, out->list);
        if (out->decimate) decimate(out->decimate, &dec_next, pic, mask_pic, &fm, ms, height, i - pad_size);
    }
    if (ms) spatial_mask_advance(ms, height + (MASK_FILTER_SIZE >> 1) - 1);
    filter_mode_run(&fm, height - 1);
    if (out->decimate) decimate(out->decimate, &dec_next, pic, mask_pic, &fm, ms, height, height);

    if (mask_args && mask_args->source_max && ss.max_val_seen > *mask_args->source_max)
        *mask_args->source_max = ss.max_val_seen;
}
