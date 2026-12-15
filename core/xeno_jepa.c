#include "xeno_jepa.h"
#include <stddef.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* Row-major FP32 weights [m,n], BF16 input vector [n], FP32 output [m].
 * This is a native linear projection primitive, not a complete JEPA network.
 * Build with -mavx2 to enable the vectorized path; otherwise use scalar code.
 */
void xeno_jepa_predict_bf16_avx2(const float *w, const uint16_t *x,
                                  float *y, int m, int n) {
    if (!w || !x || !y || m <= 0 || n <= 0) return;
    for (int row = 0; row < m; ++row) {
        const float *wr = w + (size_t)row * (size_t)n;
        float sum = 0.0f;
        int j = 0;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        for (; j + 8 <= n; j += 8) {
            __m128i x16 = _mm_loadu_si128((const __m128i *)(const void *)(x + j));
            __m256i x32 = _mm256_cvtepu16_epi32(x16);
            x32 = _mm256_slli_epi32(x32, 16);
            __m256 xf = _mm256_castsi256_ps(x32);
            __m256 wf = _mm256_loadu_ps(wr + j);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(wf, xf));
        }
        {
            float lanes[8];
            _mm256_storeu_ps(lanes, acc);
            for (int k = 0; k < 8; ++k) sum += lanes[k];
        }
#endif
        for (; j < n; ++j) {
            union { uint32_t u; float f; } v;
            v.u = (uint32_t)x[j] << 16;
            sum += wr[j] * v.f;
        }
        y[row] = sum;
    }
}
