#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../core/xeno_jepa.h"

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
    uint32_t rng = 0x12345678u;
    const size_t D_in = 64, D_hid = 32, D_out = 64;
    size_t n1 = D_hid * D_in;
    size_t n2 = D_out * D_hid;
    uint16_t *w1_bf16 = (uint16_t *)malloc(n1 * sizeof(uint16_t));
    uint16_t *w1_rt = (uint16_t *)malloc(n1 * sizeof(uint16_t));
    uint16_t *w2_bf16 = (uint16_t *)malloc(n2 * sizeof(uint16_t));
    uint16_t *w2_rt = (uint16_t *)malloc(n2 * sizeof(uint16_t));
    for (size_t i = 0; i < n1; ++i) w1_bf16[i] = xeno_f32_to_bf16(rand_f32(&rng) * 0.25f);
    for (size_t i = 0; i < n2; ++i) w2_bf16[i] = xeno_f32_to_bf16(rand_f32(&rng) * 0.25f);
    w1_bf16[0] = 0x7F80u;
    w1_bf16[1] = 0x0001u;
    xeno_bf16_packed_t pW1, pW2;
    if (xeno_bf16_pack(w1_bf16, D_hid, D_in, &pW1) != 0) return 1;
    if (xeno_bf16_pack(w2_bf16, D_out, D_hid, &pW2) != 0) return 1;
    xeno_bf16_unpack(&pW1, w1_rt);
    xeno_bf16_unpack(&pW2, w2_rt);
    if (memcmp(w1_bf16, w1_rt, n1 * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "FAIL: W1 BF16 roundtrip memcmp != 0\n");
        return 2;
    }
    if (memcmp(w2_bf16, w2_rt, n2 * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "FAIL: W2 BF16 roundtrip memcmp != 0\n");
        return 3;
    }
    printf("PASS: BF16 Top-15 roundtrip memcmp == 0\n");
    w1_bf16[0] = xeno_f32_to_bf16(0.1f);
    w1_bf16[1] = xeno_f32_to_bf16(-0.1f);
    xeno_bf16_free(&pW1);
    if (xeno_bf16_pack(w1_bf16, D_hid, D_in, &pW1) != 0) return 1;
    float *x = (float *)malloc(D_in * sizeof(float));
    float *b1 = (float *)malloc(D_hid * sizeof(float));
    float *b2 = (float *)malloc(D_out * sizeof(float));
    float *hid = (float *)malloc(D_hid * sizeof(float));
    float *out = (float *)malloc(D_out * sizeof(float));
    float *ref_hid = (float *)malloc(D_hid * sizeof(float));
    float *ref_out = (float *)malloc(D_out * sizeof(float));
    for (size_t i = 0; i < D_in; ++i) x[i] = rand_f32(&rng);
    for (size_t i = 0; i < D_hid; ++i) b1[i] = rand_f32(&rng) * 0.1f;
    for (size_t i = 0; i < D_out; ++i) b2[i] = rand_f32(&rng) * 0.1f;
    xeno_jepa_predictor_forward(&pW1, b1, &pW2, b2, x, hid, out);
    for (size_t r = 0; r < D_hid; ++r) {
        float acc = b1[r];
        for (size_t c = 0; c < D_in; ++c) acc += xeno_bf16_to_f32(w1_bf16[r * D_in + c]) * x[c];
        ref_hid[r] = xeno_gelu_f32(acc);
    }
    for (size_t r = 0; r < D_out; ++r) {
        float acc = b2[r];
        for (size_t c = 0; c < D_hid; ++c) acc += xeno_bf16_to_f32(w2_bf16[r * D_hid + c]) * ref_hid[c];
        ref_out[r] = acc;
    }
    float max_err = 0.0f;
    for (size_t i = 0; i < D_out; ++i) {
        float e = fabsf(out[i] - ref_out[i]);
        if (e > max_err) max_err = e;
    }
    if (max_err >= 1e-5f) {
        fprintf(stderr, "FAIL: predictor max_abs_err = %g >= 1e-5\n", max_err);
        return 4;
    }
    printf("PASS: Predictor GEMV parity max_abs_err = %g < 1e-5\n", max_err);
    const size_t N = 4, D = 4;
    float Z_iso[16] = {1,1,1,1, 1,-1,-1,1, -1,1,-1,-1, -1,-1,1,-1};
    float Z_col[16] = {0};
    float dZ[16] = {0};
    float loss_iso = xeno_jepa_sigreg_loss(Z_iso, N, D, dZ);
    float loss_col = xeno_jepa_sigreg_loss(Z_col, N, D, NULL);
    if (loss_iso > 1e-5f || loss_col < 0.99f) {
        fprintf(stderr, "FAIL: SIGReg loss_iso=%g loss_col=%g\n", loss_iso, loss_col);
        return 5;
    }
    printf("PASS: SIGReg isotropy loss_iso=%g loss_col=%g\n", loss_iso, loss_col);
    xeno_bf16_free(&pW1); xeno_bf16_free(&pW2);
    free(w1_bf16); free(w1_rt); free(w2_bf16); free(w2_rt);
    free(x); free(b1); free(b2); free(hid); free(out); free(ref_hid); free(ref_out);
    return 0;
}
