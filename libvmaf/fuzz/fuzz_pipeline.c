#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libvmaf/feature.h"
#include "libvmaf/libvmaf.h"
#include "libvmaf/picture.h"

#define MAX_FRAMES 4
#define N_FEATURES 6

static const char *const feature_names[N_FEATURES] = {
    "psnr", "adm", "vif", "motion", "cambi", "ciede",
};

static const char *const feature_scores[][4] = {
    { "psnr_y", "psnr_cb", "psnr_cr", NULL },
    { "integer_adm2", "integer_adm_scale0", "integer_adm_scale3", NULL },
    { "integer_vif_scale0", "integer_vif_scale3", NULL, NULL },
    { "integer_motion", "integer_motion2", NULL, NULL },
    { "Cambi_feature_cambi_score", NULL, NULL, NULL },
    { "ciede2000", NULL, NULL, NULL },
};

static const struct {
    int feature;
    const char *key;
    double scale;
    unsigned max;
} option_table[] = {
    { 4, "window_size", 1, 127 },
    { 4, "topk", 1.0 / 255, 255 },
    { 4, "cambi_high_res_speedup", 16, 255 },
    { 4, "tvi_threshold", 1.0 / 255, 255 },
    { 4, "enc_bitdepth", 1, 16 },
    { 4, "full_ref", 1, 1 },
    { 4, "cambi_max_val", 1.0 / 8, 255 },
    { 1, "adm_csf_mode", 1, 9 },
    { 1, "adm_enhn_gain_limit", 1.0 / 32, 255 },
    { 1, "adm_norm_view_dist", 1.0 / 16, 255 },
    { 1, "adm_ref_display_height", 8, 255 },
    { 1, "adm_skip_aim_scale", 1, 4 },
    { 2, "vif_enhn_gain_limit", 1.0 / 32, 255 },
    { 2, "vif_kernelscale", 1.0 / 32, 255 },
    { 3, "motion_force_zero", 1, 1 },
    { 3, "motion_blend_factor", 1.0 / 32, 255 },
    { 3, "motion_blend_offset", 1.0 / 32, 255 },
    { 3, "motion_fps_weight", 1.0 / 32, 255 },
    { 3, "motion_max_val", 1.0 / 4, 255 },
    { 5, "src_bitdepth", 1, 16 },
};
#define N_OPTIONS (sizeof(option_table) / sizeof(*option_table))

typedef struct Input {
    const uint8_t *data;
    size_t size, pos;
} Input;

static uint32_t take(Input *in, unsigned bytes)
{
    uint32_t v = 0;
    for (unsigned i = 0; i < bytes; i++) {
        v <<= 8;
        if (in->pos < in->size)
            v |= in->data[in->pos++];
    }
    return v;
}

typedef struct Config {
    enum VmafPixelFormat pix_fmt;
    unsigned bpc, w, h, frames, threads, features, n_opts;
    bool mask_samples;
    struct { unsigned idx, val; } opts[4];
    size_t data_start;
} Config;

static void parse_config(Input *in, Config *c)
{
    static const unsigned bpcs[] = { 8, 10, 12, 16 };
    c->pix_fmt = (enum VmafPixelFormat) (1 + take(in, 1) % 4);
    c->bpc = bpcs[take(in, 1) % 4];
    c->w = 1 + take(in, 2) % 192;
    c->h = 1 + take(in, 2) % 192;
    c->frames = 1 + take(in, 1) % MAX_FRAMES;
    c->threads = take(in, 1) % 3;
    c->features = take(in, 1) & ((1u << N_FEATURES) - 1);
    c->mask_samples = take(in, 1) & 1;
    c->n_opts = take(in, 1) % 5;
    for (unsigned i = 0; i < c->n_opts; i++) {
        c->opts[i].idx = take(in, 1) % N_OPTIONS;
        c->opts[i].val = take(in, 1);
    }
    c->data_start = in->pos;
}

static void fill_picture(VmafPicture *pic, const Config *c, const Input *in, unsigned salt)
{
    const size_t avail = in->size > c->data_start ? in->size - c->data_start : 0;
    size_t k = salt * 977;
    const unsigned n_planes = c->pix_fmt == VMAF_PIX_FMT_YUV400P ? 1 : 3;
    for (unsigned p = 0; p < n_planes; p++) {
        for (unsigned y = 0; y < pic->h[p]; y++) {
            uint8_t *row = (uint8_t *) pic->data[p] + y * pic->stride[p];
            for (unsigned x = 0; x < pic->w[p]; x++) {
                unsigned v = avail ? in->data[c->data_start + k++ % avail] : 0;
                if (pic->bpc == 8) {
                    row[x] = (uint8_t) v;
                } else {
                    v |= (avail ? in->data[c->data_start + k++ % avail] : 0) << 8;
                    if (c->mask_samples)
                        v &= (1u << pic->bpc) - 1;
                    ((uint16_t *) row)[x] = (uint16_t) v;
                }
            }
        }
    }
}

typedef struct Scores {
    int err[MAX_FRAMES][N_FEATURES][4];
    double val[MAX_FRAMES][N_FEATURES][4];
    bool valid;
} Scores;

static void run(const Config *c, const Input *in, uint64_t cpumask, Scores *out)
{
    memset(out, 0, sizeof(*out));
    VmafConfiguration cfg = {
        .log_level = VMAF_LOG_LEVEL_NONE,
        .n_threads = c->threads,
        .n_subsample = 0,
        .cpumask = cpumask,
        .gpumask = 0,
    };
    VmafContext *vmaf = NULL;
    if (vmaf_init(&vmaf, cfg))
        return;

    for (unsigned f = 0; f < N_FEATURES; f++) {
        if (!(c->features & (1u << f)))
            continue;
        VmafFeatureDictionary *dict = NULL;
        for (unsigned i = 0; i < c->n_opts; i++) {
            if ((unsigned) option_table[c->opts[i].idx].feature != f)
                continue;
            char val[32];
            const unsigned v = c->opts[i].val % (option_table[c->opts[i].idx].max + 1);
            snprintf(val, sizeof(val), "%g", v * option_table[c->opts[i].idx].scale);
            vmaf_feature_dictionary_set(&dict, option_table[c->opts[i].idx].key, val);
        }
        if (vmaf_use_feature(vmaf, feature_names[f], dict)) {
            vmaf_close(vmaf);
            return;
        }
    }

    bool ok = true;
    for (unsigned i = 0; i < c->frames && ok; i++) {
        VmafPicture ref, dist;
        if (vmaf_picture_alloc(&ref, c->pix_fmt, c->bpc, c->w, c->h))
            break;
        if (vmaf_picture_alloc(&dist, c->pix_fmt, c->bpc, c->w, c->h)) {
            vmaf_picture_unref(&ref);
            break;
        }
        fill_picture(&ref, c, in, 2 * i);
        fill_picture(&dist, c, in, 2 * i + 1);
        ok = !vmaf_read_pictures(vmaf, &ref, &dist, i);
        if (!ok) {
            vmaf_picture_unref(&ref);
            vmaf_picture_unref(&dist);
        }
    }
    ok = !vmaf_read_pictures(vmaf, NULL, NULL, 0) && ok;

    if (ok) {
        out->valid = true;
        for (unsigned i = 0; i < c->frames; i++)
            for (unsigned f = 0; f < N_FEATURES; f++)
                for (unsigned s = 0; s < 4 && feature_scores[f][s]; s++)
                    out->err[i][f][s] = vmaf_feature_score_at_index(vmaf, feature_scores[f][s],
                                                                    &out->val[i][f][s], i);
    }
    vmaf_close(vmaf);
}

#define ADM_TOLERANCE 0.05

static int scores_differ(const Config *c, unsigned feature, double a, double b)
{
    if (feature != 1)
        return memcmp(&a, &b, sizeof(double)) != 0;
    if (c->bpc < 16 && !c->mask_samples)
        return 0;
    if (isnan(a) || isnan(b))
        return isnan(a) != isnan(b);
    return fabs(a - b) > ADM_TOLERANCE * fmax(fabs(a), fabs(b)) + 1e-6;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    Input in = { data, size, 0 };
    Config c;
    parse_config(&in, &c);

    static Scores simd, scalar;
    run(&c, &in, 0, &simd);
    run(&c, &in, UINT32_MAX, &scalar);

    if (simd.valid && scalar.valid) {
        for (unsigned i = 0; i < c.frames; i++)
            for (unsigned f = 0; f < N_FEATURES; f++)
                for (unsigned s = 0; s < 4 && feature_scores[f][s]; s++) {
                    if (simd.err[i][f][s] != scalar.err[i][f][s] ||
                        (!simd.err[i][f][s] &&
                         scores_differ(&c, f, simd.val[i][f][s], scalar.val[i][f][s]))) {
                        fprintf(stderr, "%s frame %u: simd %g (%d) != scalar %g (%d), "
                                "%ux%u fmt %d bpc %u\n", feature_scores[f][s], i,
                                simd.val[i][f][s], simd.err[i][f][s],
                                scalar.val[i][f][s], scalar.err[i][f][s],
                                c.w, c.h, (int) c.pix_fmt, c.bpc);
                        abort();
                    }
                }
    }
    return 0;
}
