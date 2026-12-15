#include "../core/xeno_jepa.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t rng = 0xC001D00Du;
static uint32_t next_u32(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
}
static float randf(void) {
    return ((float)(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
}
static float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)b << 16; return v.f;
}
int main(void) {
    const int M = 37, N = 131;
    float *w = (float *)malloc((size_t)M * N * sizeof(float));
    uint16_t *x = (uint16_t *)malloc((size_t)N * sizeof(uint16_t));
    float *got = (float *)malloc((size_t)M * sizeof(float));
    if (!w || !x || !got) return 2;
    for (int i = 0; i < M * N; ++i) w[i] = randf();
    for (int j = 0; j < N; ++j) {
        uint32_t bits; float f = randf() * 4.0f;
        __builtin_memcpy(&bits, &f, sizeof(bits));
        /* Round FP32 to BF16, round-to-nearest-even. */
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        x[j] = (uint16_t)(bits >> 16);
    }
    xeno_jepa_predict_bf16_avx2(w, x, got, M, N);
    for (int i = 0; i < M; ++i) {
        float ref = 0.0f;
        for (int j = 0; j < N; ++j) ref += w[(size_t)i * N + j] * bf16_to_f32(x[j]);
        if (fabsf(got[i] - ref) > 2e-5f * (1.0f + fabsf(ref))) {
            fprintf(stderr, "row %d mismatch: got %.9g ref %.9g\n", i, got[i], ref);
            return 1;
        }
    }
    xeno_jepa_predict_bf16_avx2(w, x, got, 0, N);
    puts("PASS: native BF16 x FP32 linear projection vs scalar oracle");
    free(w); free(x); free(got); return 0;
}
