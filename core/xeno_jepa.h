#ifndef XENO_JEPA_H
#define XENO_JEPA_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define XENO_JEPA_HAS_AVX2 1
#else
#define XENO_JEPA_HAS_AVX2 0
#endif

typedef struct {
    size_t rows;
    size_t cols;
    uint8_t top_exps[15];
    uint8_t *exp_codes;
    uint8_t *sign_mant;
    uint8_t *escapes;
    size_t n_escapes;
} xeno_bf16_packed_t;

static inline float xeno_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t xeno_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline int xeno_bf16_pack(const uint16_t *src, size_t rows, size_t cols, xeno_bf16_packed_t *out) {
    size_t n = rows * cols;
    uint32_t hist[256] = {0};
    for (size_t i = 0; i < n; ++i) {
        uint8_t e = (uint8_t)((src[i] >> 7) & 0xFFu);
        hist[e]++;
    }
    uint8_t order[256];
    for (int i = 0; i < 256; ++i) order[i] = (uint8_t)i;
    for (int i = 0; i < 15; ++i) {
        int best = i;
        for (int j = i + 1; j < 256; ++j) {
            if (hist[order[j]] > hist[order[best]]) best = j;
        }
        uint8_t tmp = order[i];
        order[i] = order[best];
        order[best] = tmp;
    }
    int lut[256];
    for (int i = 0; i < 256; ++i) lut[i] = 15;
    for (int i = 0; i < 15; ++i) {
        out->top_exps[i] = order[i];
        lut[order[i]] = i;
    }
    size_t code_bytes = (n + 1) / 2;
    out->rows = rows;
    out->cols = cols;
    out->exp_codes = (uint8_t *)calloc(code_bytes ? code_bytes : 1, 1);
    out->sign_mant = (uint8_t *)malloc(n ? n : 1);
    size_t n_esc = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t e = (uint8_t)((src[i] >> 7) & 0xFFu);
        if (lut[e] == 15) n_esc++;
    }
    out->n_escapes = n_esc;
    out->escapes = (uint8_t *)malloc(n_esc ? n_esc : 1);
    if (!out->exp_codes || !out->sign_mant || !out->escapes) {
        free(out->exp_codes); free(out->sign_mant); free(out->escapes);
        return -1;
    }
    size_t esc_idx = 0;
    for (size_t i = 0; i < n; ++i) {
        uint16_t v = src[i];
        uint8_t s = (uint8_t)((v >> 15) & 1u);
        uint8_t e = (uint8_t)((v >> 7) & 0xFFu);
        uint8_t m = (uint8_t)(v & 0x7Fu);
        uint8_t code = (uint8_t)lut[e];
        if (code == 15) out->escapes[esc_idx++] = e;
        if ((i & 1u) == 0) out->exp_codes[i >> 1] |= code;
        else out->exp_codes[i >> 1] |= (uint8_t)(code << 4);
        out->sign_mant[i] = (uint8_t)((s << 7) | m);
    }
    return 0;
}

static inline void xeno_bf16_free(xeno_bf16_packed_t *p) {
    if (!p) return;
    free(p->exp_codes);
    free(p->sign_mant);
    free(p->escapes);
    memset(p, 0, sizeof(*p));
}

static inline void xeno_bf16_unpack(const xeno_bf16_packed_t *p, uint16_t *dst) {
    size_t n = p->rows * p->cols;
    size_t esc_idx = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t byte = p->exp_codes[i >> 1];
        uint8_t code = (i & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
        uint8_t e = (code < 15) ? p->top_exps[code] : p->escapes[esc_idx++];
        uint8_t sm = p->sign_mant[i];
        uint16_t s = (uint16_t)((sm >> 7) & 1u);
        uint16_t m = (uint16_t)(sm & 0x7Fu);
        dst[i] = (uint16_t)((s << 15) | ((uint16_t)e << 7) | m);
    }
}

static inline void xeno_jepa_gemv_bf16(const xeno_bf16_packed_t *W, const float *x, const float *bias, float *y) {
    size_t rows = W->rows;
    size_t cols = W->cols;
    size_t esc_idx = 0;
    for (size_t r = 0; r < rows; ++r) {
        float acc = bias ? bias[r] : 0.0f;
        size_t base = r * cols;
#if XENO_JEPA_HAS_AVX2
        size_t c = 0;
        __m256 vsum = _mm256_setzero_ps();
        for (; c + 8 <= cols; c += 8) {
            uint32_t tmp_u[8];
            for (int k = 0; k < 8; ++k) {
                size_t idx = base + c + (size_t)k;
                uint8_t byte = W->exp_codes[idx >> 1];
                uint8_t code = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                uint8_t e = (code < 15) ? W->top_exps[code] : W->escapes[esc_idx++];
                uint8_t sm = W->sign_mant[idx];
                uint32_t s = (uint32_t)((sm >> 7) & 1u);
                uint32_t m = (uint32_t)(sm & 0x7Fu);
                tmp_u[k] = (s << 31) | ((uint32_t)e << 23) | (m << 16);
            }
            __m256 vw = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)tmp_u));
            __m256 vx = _mm256_loadu_ps(x + c);
            vsum = _mm256_fmadd_ps(vw, vx, vsum);
        }
        __m128 hi = _mm256_extractf128_ps(vsum, 1);
        __m128 lo = _mm256_castps256_ps128(vsum);
        __m128 sum4 = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(sum4);
        __m128 sum2 = _mm_add_ps(sum4, shuf);
        shuf = _mm_movehl_ps(sum2, sum2);
        __m128 sum1 = _mm_add_ss(sum2, shuf);
        acc += _mm_cvtss_f32(sum1);
        for (; c < cols; ++c) {
            size_t idx = base + c;
            uint8_t byte = W->exp_codes[idx >> 1];
            uint8_t code = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t e = (code < 15) ? W->top_exps[code] : W->escapes[esc_idx++];
            uint8_t sm = W->sign_mant[idx];
            uint16_t bf = (uint16_t)(((uint16_t)((sm >> 7) & 1u) << 15) | ((uint16_t)e << 7) | (sm & 0x7Fu));
            acc += xeno_bf16_to_f32(bf) * x[c];
        }
#else
        for (size_t c = 0; c < cols; ++c) {
            size_t idx = base + c;
            uint8_t byte = W->exp_codes[idx >> 1];
            uint8_t code = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t e = (code < 15) ? W->top_exps[code] : W->escapes[esc_idx++];
            uint8_t sm = W->sign_mant[idx];
            uint16_t bf = (uint16_t)(((uint16_t)((sm >> 7) & 1u) << 15) | ((uint16_t)e << 7) | (sm & 0x7Fu));
            acc += xeno_bf16_to_f32(bf) * x[c];
        }
#endif
        y[r] = acc;
    }
}

static inline float xeno_gelu_f32(float x) {
    const float k0 = 0.7978845608f;
    const float k1 = 0.044715f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x3)));
}

static inline void xeno_jepa_predictor_forward(const xeno_bf16_packed_t *W1, const float *b1, const xeno_bf16_packed_t *W2, const float *b2, const float *x, float *hid_scratch, float *out) {
    xeno_jepa_gemv_bf16(W1, x, b1, hid_scratch);
    for (size_t i = 0; i < W1->rows; ++i) hid_scratch[i] = xeno_gelu_f32(hid_scratch[i]);
    xeno_jepa_gemv_bf16(W2, hid_scratch, b2, out);
}

static inline float xeno_jepa_sigreg_loss(const float *Z, size_t N, size_t D, float *dZ_out) {
    if (N == 0 || D == 0) return 0.0f;
    float *mean = (float *)calloc(D, sizeof(float));
    float *cov = (float *)calloc(D * D, sizeof(float));
    if (!mean || !cov) { free(mean); free(cov); return -1.0f; }
    for (size_t n = 0; n < N; ++n) {
        for (size_t d = 0; d < D; ++d) mean[d] += Z[n * D + d];
    }
    float inv_n = 1.0f / (float)N;
    for (size_t d = 0; d < D; ++d) mean[d] *= inv_n;
    for (size_t n = 0; n < N; ++n) {
        const float *zn = Z + n * D;
        for (size_t i = 0; i < D; ++i) {
            float zi = zn[i] - mean[i];
            for (size_t j = 0; j < D; ++j) cov[i * D + j] += zi * (zn[j] - mean[j]);
        }
    }
    for (size_t i = 0; i < D * D; ++i) cov[i] *= inv_n;
    float loss = 0.0f;
    for (size_t i = 0; i < D; ++i) {
        for (size_t j = 0; j < D; ++j) {
            float target = (i == j) ? 1.0f : 0.0f;
            float diff = cov[i * D + j] - target;
            loss += diff * diff;
        }
    }
    loss /= (float)D;
    if (dZ_out) {
        float scale = 4.0f / ((float)N * (float)D);
        for (size_t n = 0; n < N; ++n) {
            for (size_t i = 0; i < D; ++i) {
                float g = 0.0f;
                for (size_t j = 0; j < D; ++j) {
                    float target = (i == j) ? 1.0f : 0.0f;
                    g += (cov[i * D + j] - target) * (Z[n * D + j] - mean[j]);
                }
                dZ_out[n * D + i] = scale * g;
            }
        }
    }
    free(mean); free(cov);
    return loss;
}

#endif
