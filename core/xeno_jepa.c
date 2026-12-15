#include "xeno_jepa.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static float bf16_to_f32(uint16_t bits) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)bits << 16;
    return v.f;
}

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
            __m256i x32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(x16), 16);
            __m256 xf = _mm256_castsi256_ps(x32);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(wr + j), xf));
        }
        {
            float lanes[8];
            _mm256_storeu_ps(lanes, acc);
            for (int k = 0; k < 8; ++k) sum += lanes[k];
        }
#endif
        for (; j < n; ++j) sum += wr[j] * bf16_to_f32(x[j]);
        y[row] = sum;
    }
}

static float dot_f32(const float *a, const float *b, int n) {
    float sum = 0.0f;
    int j = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; j + 8 <= n; j += 8)
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a+j), _mm256_loadu_ps(b+j)));
    {
        float lanes[8];
        _mm256_storeu_ps(lanes, acc);
        for (int k=0;k<8;++k) sum += lanes[k];
    }
#endif
    for (;j<n;++j) sum += a[j]*b[j];
    return sum;
}

static float gelu_tanh(float x) {
    const float k = 0.7978845608028654f;
    const float c = 0.044715f;
    return 0.5f*x*(1.0f+tanhf(k*(x+c*x*x*x)));
}

void xeno_jepa_forward_bf16_avx2(const float *w1, const float *b1,
                                  const float *w2, const float *b2,
                                  const uint16_t *x, float *y,
                                  int d_in, int d_hid, int d_out) {
    if (!w1 || !w2 || !x || !y || d_in<=0 || d_hid<=0 || d_out<=0) return;
    float *h = (float *)malloc((size_t)d_hid*sizeof(float));
    if (!h) return;
    xeno_jepa_predict_bf16_avx2(w1,x,h,d_hid,d_in);
    for(int i=0;i<d_hid;++i) h[i]=gelu_tanh(h[i]+(b1?b1[i]:0.0f));
    for(int o=0;o<d_out;++o) {
        float v=dot_f32(w2+(size_t)o*d_hid,h,d_hid);
        y[o]=v+(b2?b2[o]:0.0f);
    }
    free(h);
}

/* SIGReg isotropy loss ||Cov(Z) - I||_F^2 / d, Z [n,d] given as BF16 rows.
 * Double accumulation; this is inference-only (no gradient). */
float xeno_jepa_sigreg_bf16(const uint16_t *z, int n, int d) {
    if (!z || n <= 0 || d <= 0) return 0.0f;
    double *mean = (double *)calloc((size_t)d, sizeof(double));
    double *cov = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (!mean || !cov) { free(mean); free(cov); return 0.0f; }
    for (int i = 0; i < n; ++i) {
        const uint16_t *row = z + (size_t)i * (size_t)d;
        for (int j = 0; j < d; ++j) mean[j] += (double)bf16_to_f32(row[j]);
    }
    for (int j = 0; j < d; ++j) mean[j] /= (double)n;
    for (int i = 0; i < n; ++i) {
        const uint16_t *row = z + (size_t)i * (size_t)d;
        for (int a = 0; a < d; ++a) {
            const double za = (double)bf16_to_f32(row[a]) - mean[a];
            for (int b = a; b < d; ++b)
                cov[(size_t)a * d + b] += za * ((double)bf16_to_f32(row[b]) - mean[b]);
        }
    }
    double total = 0.0;
    for (int a = 0; a < d; ++a) {
        for (int b = a; b < d; ++b) {
            double c = cov[(size_t)a * d + b] / (double)n;
            double delta = c - (a == b ? 1.0 : 0.0);
            total += (a == b) ? delta * delta : 2.0 * delta * delta;
        }
    }
    free(mean);
    free(cov);
    return (float)(total / (double)d);
}
