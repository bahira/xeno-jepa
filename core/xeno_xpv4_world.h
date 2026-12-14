#ifndef XENO_XPV4_WORLD_H
#define XENO_XPV4_WORLD_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define XENO_XPV4_HAS_AVX2 1
#else
#define XENO_XPV4_HAS_AVX2 0
#endif

#define XENO_XPV4_DIM 128
#define XENO_XPV4_CHUNK_SIZE 16
#define XENO_XPV4_SP_SIZE 256
#define XENO_XPV4_CHUNKS_PER_SP 16

typedef struct {
    int8_t lo_q[XENO_XPV4_DIM];
    int8_t hi_q[XENO_XPV4_DIM];
    float scale_k;
    float sum_abs_max_k;
    float center[XENO_XPV4_DIM];
    float radius;
    uint32_t count;
} xeno_xpv4_bound_t;

typedef struct {
    float *keys;
    float *values;
    uint32_t *next_idx;
    xeno_xpv4_bound_t *chunks;
    xeno_xpv4_bound_t *superpages;
    size_t n_states;
    size_t n_chunks;
    size_t n_superpages;
} xeno_xpv4_index_t;

typedef struct {
    size_t chunks_total;
    size_t chunks_evaluated;
    size_t chunks_pruned;
    size_t sp_pruned;
} xeno_xpv4_stats_t;

static inline float xeno_xpv4_dot_f32(const float *a, const float *b) {
#if XENO_XPV4_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (size_t d = 0; d < XENO_XPV4_DIM; d += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), acc1);
    }
    __m256 sum = _mm256_add_ps(acc0, acc1);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
    __m128 s1 = _mm_add_ss(s2, _mm_movehl_ps(s2, s2));
    return _mm_cvtss_f32(s1);
#else
    float acc = 0.0f;
    for (size_t d = 0; d < XENO_XPV4_DIM; ++d) acc += a[d] * b[d];
    return acc;
#endif
}

static inline float xeno_xpv4_norm2_f32(const float *a) {
    return sqrtf(xeno_xpv4_dot_f32(a, a));
}

static inline void xeno_xpv4_quantize_query(const float *q, int16_t *q_i16, float *scale_q, float *q_norm) {
    float max_abs = 0.0f;
    float n2 = 0.0f;
    for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
        float v = q[d];
        float av = fabsf(v);
        if (av > max_abs) max_abs = av;
        n2 += v * v;
    }
    float sq = (max_abs > 1e-12f) ? (max_abs / 32760.0f) : 1.0f;
    float inv_sq = 1.0f / sq;
    for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
        float scaled = q[d] * inv_sq;
        int32_t qi = (int32_t)lrintf(scaled);
        if (qi > 32767) qi = 32767;
        if (qi < -32767) qi = -32767;
        q_i16[d] = (int16_t)qi;
    }
    *scale_q = sq;
    *q_norm = sqrtf(n2);
}

static inline void xeno_xpv4_build_bound(const float *keys, size_t start, size_t count, xeno_xpv4_bound_t *b) {
    b->count = (uint32_t)count;
    float min_v[XENO_XPV4_DIM];
    float max_v[XENO_XPV4_DIM];
    for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
        float v0 = keys[start * XENO_XPV4_DIM + d];
        min_v[d] = v0;
        max_v[d] = v0;
    }
    for (size_t i = 1; i < count; ++i) {
        const float *k = keys + (start + i) * XENO_XPV4_DIM;
        for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
            if (k[d] < min_v[d]) min_v[d] = k[d];
            if (k[d] > max_v[d]) max_v[d] = k[d];
        }
    }
    float max_abs = 0.0f;
    for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
        float a0 = fabsf(min_v[d]);
        float a1 = fabsf(max_v[d]);
        if (a0 > max_abs) max_abs = a0;
        if (a1 > max_abs) max_abs = a1;
        b->center[d] = 0.5f * (min_v[d] + max_v[d]);
    }
    float sk = (max_abs > 1e-12f) ? (max_abs / 125.0f) : 1e-6f;
    float inv_sk = 1.0f / sk;
    b->scale_k = sk;
    float sum_abs_max = 0.0f;
    for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
        int32_t lo = (int32_t)floorf(min_v[d] * inv_sk);
        int32_t hi = (int32_t)ceilf(max_v[d] * inv_sk);
        if (lo < -127) lo = -127;
        if (lo > 127) lo = 127;
        if (hi < -127) hi = -127;
        if (hi > 127) hi = 127;
        b->lo_q[d] = (int8_t)lo;
        b->hi_q[d] = (int8_t)hi;
        int32_t abs_lo = lo < 0 ? -lo : lo;
        int32_t abs_hi = hi < 0 ? -hi : hi;
        sum_abs_max += (float)(abs_lo > abs_hi ? abs_lo : abs_hi);
    }
    b->sum_abs_max_k = sum_abs_max;
    float max_r2 = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        const float *k = keys + (start + i) * XENO_XPV4_DIM;
        float r2 = 0.0f;
        for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
            float diff = k[d] - b->center[d];
            r2 += diff * diff;
        }
        if (r2 > max_r2) max_r2 = r2;
    }
    b->radius = sqrtf(max_r2);
}

static inline float xeno_xpv4_eval_ub(const float *q_f32, const int16_t *q_i16, float scale_q, float q_norm, const xeno_xpv4_bound_t *b) {
#if XENO_XPV4_HAS_AVX2
    __m256i acc32 = _mm256_setzero_si256();
    __m256i zero16 = _mm256_setzero_si256();
    for (size_t d = 0; d < XENO_XPV4_DIM; d += 16) {
        __m128i lo8 = _mm_loadu_si128((const __m128i *)(b->lo_q + d));
        __m128i hi8 = _mm_loadu_si128((const __m128i *)(b->hi_q + d));
        __m256i lo16 = _mm256_cvtepi8_epi16(lo8);
        __m256i hi16 = _mm256_cvtepi8_epi16(hi8);
        __m256i qv = _mm256_loadu_si256((const __m256i *)(q_i16 + d));
        __m256i is_neg = _mm256_cmpgt_epi16(zero16, qv);
        __m256i chosen = _mm256_blendv_epi8(hi16, lo16, is_neg);
        __m256i prod = _mm256_madd_epi16(qv, chosen);
        acc32 = _mm256_add_epi32(acc32, prod);
    }
    __m128i hi128 = _mm256_extracti128_si256(acc32, 1);
    __m128i lo128 = _mm256_castsi256_si128(acc32);
    __m128i s4 = _mm_add_epi32(lo128, hi128);
    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1));
    int32_t box_i32 = _mm_cvtsi128_si32(s1);
#else
    int32_t box_i32 = 0;
    for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
        int16_t qv = q_i16[d];
        int8_t kv = (qv >= 0) ? b->hi_q[d] : b->lo_q[d];
        box_i32 += (int32_t)qv * (int32_t)kv;
    }
#endif
    float box_raw = (float)box_i32 * scale_q * b->scale_k;
    float box_margin = 0.55f * scale_q * b->scale_k * b->sum_abs_max_k + 1e-4f * fabsf(box_raw) + 1e-5f;
    float ub_box = box_raw + box_margin;
    float c_dot = xeno_xpv4_dot_f32(q_f32, b->center);
    float ub_ball = c_dot + q_norm * b->radius * 1.0001f + 1e-4f * fabsf(c_dot) + 1e-5f;
    return (ub_box < ub_ball) ? ub_box : ub_ball;
}

static inline int xeno_xpv4_init(xeno_xpv4_index_t *idx, const float *keys, const float *values, const uint32_t *next_idx, size_t n_states) {
    if (!idx || !keys || n_states == 0) return -1;
    memset(idx, 0, sizeof(*idx));
    idx->n_states = n_states;
    idx->n_chunks = (n_states + XENO_XPV4_CHUNK_SIZE - 1) / XENO_XPV4_CHUNK_SIZE;
    idx->n_superpages = (n_states + XENO_XPV4_SP_SIZE - 1) / XENO_XPV4_SP_SIZE;
    idx->keys = (float *)malloc(n_states * XENO_XPV4_DIM * sizeof(float));
    idx->values = (float *)malloc(n_states * sizeof(float));
    idx->next_idx = (uint32_t *)malloc(n_states * sizeof(uint32_t));
    idx->chunks = (xeno_xpv4_bound_t *)calloc(idx->n_chunks, sizeof(xeno_xpv4_bound_t));
    idx->superpages = (xeno_xpv4_bound_t *)calloc(idx->n_superpages, sizeof(xeno_xpv4_bound_t));
    if (!idx->keys || !idx->values || !idx->next_idx || !idx->chunks || !idx->superpages) {
        free(idx->keys); free(idx->values); free(idx->next_idx);
        free(idx->chunks); free(idx->superpages);
        memset(idx, 0, sizeof(*idx));
        return -1;
    }
    memcpy(idx->keys, keys, n_states * XENO_XPV4_DIM * sizeof(float));
    if (values) memcpy(idx->values, values, n_states * sizeof(float));
    else memset(idx->values, 0, n_states * sizeof(float));
    if (next_idx) memcpy(idx->next_idx, next_idx, n_states * sizeof(uint32_t));
    else for (size_t i = 0; i < n_states; ++i) idx->next_idx[i] = (uint32_t)i;
    for (size_t c = 0; c < idx->n_chunks; ++c) {
        size_t s = c * XENO_XPV4_CHUNK_SIZE;
        size_t cnt = (s + XENO_XPV4_CHUNK_SIZE <= n_states) ? XENO_XPV4_CHUNK_SIZE : (n_states - s);
        xeno_xpv4_build_bound(idx->keys, s, cnt, &idx->chunks[c]);
    }
    for (size_t sp = 0; sp < idx->n_superpages; ++sp) {
        size_t s = sp * XENO_XPV4_SP_SIZE;
        size_t cnt = (s + XENO_XPV4_SP_SIZE <= n_states) ? XENO_XPV4_SP_SIZE : (n_states - s);
        xeno_xpv4_build_bound(idx->keys, s, cnt, &idx->superpages[sp]);
    }
    return 0;
}

static inline void xeno_xpv4_free(xeno_xpv4_index_t *idx) {
    if (!idx) return;
    free(idx->keys);
    free(idx->values);
    free(idx->next_idx);
    free(idx->chunks);
    free(idx->superpages);
    memset(idx, 0, sizeof(*idx));
}

static inline size_t xeno_xpv4_search_argmax(const xeno_xpv4_index_t *idx, const float *q, float *best_score_out, xeno_xpv4_stats_t *stats) {
    int16_t q_i16[XENO_XPV4_DIM];
    float scale_q = 1.0f, q_norm = 0.0f;
    xeno_xpv4_quantize_query(q, q_i16, &scale_q, &q_norm);
    float best_score = -FLT_MAX;
    size_t best_i = 0;
    xeno_xpv4_stats_t st = { idx->n_chunks, 0, 0, 0 };
    for (size_t sp = 0; sp < idx->n_superpages; ++sp) {
        size_t c_start = sp * XENO_XPV4_CHUNKS_PER_SP;
        size_t c_end = c_start + XENO_XPV4_CHUNKS_PER_SP;
        if (c_end > idx->n_chunks) c_end = idx->n_chunks;
        float sp_ub = xeno_xpv4_eval_ub(q, q_i16, scale_q, q_norm, &idx->superpages[sp]);
        if (sp_ub < best_score) {
            st.sp_pruned++;
            st.chunks_pruned += (c_end - c_start);
            continue;
        }
        for (size_t c = c_start; c < c_end; ++c) {
            float ch_ub = xeno_xpv4_eval_ub(q, q_i16, scale_q, q_norm, &idx->chunks[c]);
            if (ch_ub < best_score) {
                st.chunks_pruned++;
                continue;
            }
            st.chunks_evaluated++;
            size_t base = c * XENO_XPV4_CHUNK_SIZE;
            size_t cnt = idx->chunks[c].count;
            for (size_t k = 0; k < cnt; ++k) {
                float sc = xeno_xpv4_dot_f32(q, idx->keys + (base + k) * XENO_XPV4_DIM);
                if (sc > best_score) {
                    best_score = sc;
                    best_i = base + k;
                }
            }
        }
    }
    if (best_score_out) *best_score_out = best_score;
    if (stats) *stats = st;
    return best_i;
}

static inline float xeno_xpv4_search_gibbs(const xeno_xpv4_index_t *idx, const float *q, float beta, xeno_xpv4_stats_t *stats) {
    float s_max = -FLT_MAX;
    xeno_xpv4_stats_t st_o1;
    xeno_xpv4_search_argmax(idx, q, &s_max, &st_o1);
    int16_t q_i16[XENO_XPV4_DIM];
    float scale_q = 1.0f, q_norm = 0.0f;
    xeno_xpv4_quantize_query(q, q_i16, &scale_q, &q_norm);
    float log_tol = logf(1e-11f / (float)(idx->n_states > 0 ? idx->n_states : 1));
    double num = 0.0;
    double den = 0.0;
    xeno_xpv4_stats_t st = { idx->n_chunks, 0, 0, 0 };
    for (size_t sp = 0; sp < idx->n_superpages; ++sp) {
        size_t c_start = sp * XENO_XPV4_CHUNKS_PER_SP;
        size_t c_end = c_start + XENO_XPV4_CHUNKS_PER_SP;
        if (c_end > idx->n_chunks) c_end = idx->n_chunks;
        float sp_ub = xeno_xpv4_eval_ub(q, q_i16, scale_q, q_norm, &idx->superpages[sp]);
        if (beta * (sp_ub - s_max) < log_tol) {
            st.sp_pruned++;
            st.chunks_pruned += (c_end - c_start);
            continue;
        }
        for (size_t c = c_start; c < c_end; ++c) {
            float ch_ub = xeno_xpv4_eval_ub(q, q_i16, scale_q, q_norm, &idx->chunks[c]);
            if (beta * (ch_ub - s_max) < log_tol) {
                st.chunks_pruned++;
                continue;
            }
            st.chunks_evaluated++;
            size_t base = c * XENO_XPV4_CHUNK_SIZE;
            size_t cnt = idx->chunks[c].count;
            for (size_t k = 0; k < cnt; ++k) {
                float sc = xeno_xpv4_dot_f32(q, idx->keys + (base + k) * XENO_XPV4_DIM);
                double w = exp((double)beta * (double)(sc - s_max));
                num += w * (double)idx->values[base + k];
                den += w;
            }
        }
    }
    if (stats) *stats = st;
    return (den > 0.0) ? (float)(num / den) : 0.0f;
}

#endif
