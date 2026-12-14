#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include "../core/xeno_xpv4_world.h"

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_f32(uint32_t *state) {
    return ((float)(xorshift32(state) & 0xFFFFu) / 32768.0f) - 1.0f;
}

int main(void) {
    const size_t N = 65536;
    const size_t N_CLUSTERS = 256;
    const size_t N_QUERIES = 32;
    const float BETA = 8.0f;
    uint32_t rng = 0xCAFEBABEu;

    float *centroids = (float *)malloc(N_CLUSTERS * XENO_XPV4_DIM * sizeof(float));
    float *keys = (float *)malloc(N * XENO_XPV4_DIM * sizeof(float));
    float *values = (float *)malloc(N * sizeof(float));
    if (!centroids || !keys || !values) return 1;

    for (size_t c = 0; c < N_CLUSTERS; ++c) {
        for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
            centroids[c * XENO_XPV4_DIM + d] = rand_f32(&rng) * 1.5f;
        }
    }
    for (size_t i = 0; i < N; ++i) {
        size_t c = i / 256;
        for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
            keys[i * XENO_XPV4_DIM + d] = centroids[c * XENO_XPV4_DIM + d] + rand_f32(&rng) * 0.04f;
        }
        values[i] = rand_f32(&rng);
    }

    xeno_xpv4_index_t idx;
    if (xeno_xpv4_init(&idx, keys, values, NULL, N) != 0) {
        fprintf(stderr, "FAIL: xeno_xpv4_init failed\n");
        return 2;
    }

    size_t argmax_matches = 0;
    size_t bound_violations = 0;
    double max_gibbs_err = 0.0;
    size_t total_chunks = 0;
    size_t total_pruned = 0;

    for (size_t qi = 0; qi < N_QUERIES; ++qi) {
        float q[XENO_XPV4_DIM];
        size_t target_c = (qi * 7u) % N_CLUSTERS;
        for (size_t d = 0; d < XENO_XPV4_DIM; ++d) {
            q[d] = centroids[target_c * XENO_XPV4_DIM + d] + rand_f32(&rng) * 0.02f;
        }

        int16_t q_i16[XENO_XPV4_DIM];
        float sq = 1.0f, qn = 0.0f;
        xeno_xpv4_quantize_query(q, q_i16, &sq, &qn);

        float oracle_max = -FLT_MAX;
        size_t oracle_idx = 0;
        for (size_t c = 0; c < idx.n_chunks; ++c) {
            float ch_ub = xeno_xpv4_eval_ub(q, q_i16, sq, qn, &idx.chunks[c]);
            float ch_max = -FLT_MAX;
            size_t base = c * XENO_XPV4_CHUNK_SIZE;
            for (size_t k = 0; k < idx.chunks[c].count; ++k) {
                float sc = xeno_xpv4_dot_f32(q, keys + (base + k) * XENO_XPV4_DIM);
                if (sc > ch_max) ch_max = sc;
                if (sc > oracle_max) {
                    oracle_max = sc;
                    oracle_idx = base + k;
                }
            }
            if (ch_ub + 1e-6f < ch_max) bound_violations++;
        }

        double o_num = 0.0, o_den = 0.0;
        for (size_t i = 0; i < N; ++i) {
            float sc = xeno_xpv4_dot_f32(q, keys + i * XENO_XPV4_DIM);
            double w = exp((double)BETA * (double)(sc - oracle_max));
            o_num += w * (double)values[i];
            o_den += w;
        }
        float oracle_gibbs = (float)(o_num / o_den);

        xeno_xpv4_stats_t st1, st2;
        float got_max = -FLT_MAX;
        size_t got_idx = xeno_xpv4_search_argmax(&idx, q, &got_max, &st1);
        if (got_idx == oracle_idx) argmax_matches++;

        float got_gibbs = xeno_xpv4_search_gibbs(&idx, q, BETA, &st2);
        double g_err = fabs((double)got_gibbs - (double)oracle_gibbs);
        if (g_err > max_gibbs_err) max_gibbs_err = g_err;

        total_chunks += st1.chunks_total + st2.chunks_total;
        total_pruned += st1.chunks_pruned + st2.chunks_pruned;
    }

    double prune_pct = 100.0 * (double)total_pruned / (double)total_chunks;
    printf("O1 Argmax exact: %zu/%zu\n", argmax_matches, N_QUERIES);
    printf("O2 Gibbs max_abs_err: %g\n", max_gibbs_err);
    printf("Bound violations: %zu\n", bound_violations);
    printf("Chunk pruning: %.2f%%\n", prune_pct);

    xeno_xpv4_free(&idx);
    free(centroids); free(keys); free(values);

    if (argmax_matches != N_QUERIES) return 3;
    if (bound_violations != 0) return 4;
    if (max_gibbs_err >= 1e-5) return 5;
    if (prune_pct <= 90.0) return 6;
    printf("PASS: XPv4 D=128 world model exact rollout tests\n");
    return 0;
}
