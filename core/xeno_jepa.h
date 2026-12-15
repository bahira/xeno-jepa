#ifndef XENO_JEPA_H
#define XENO_JEPA_H
#include <stdint.h>

/* Row-major FP32 weights [m,n], BF16 input [n], FP32 output [m].
 * AVX2 is selected at compile time when available; scalar fallback otherwise.
 * This primitive is one linear projection.
 */
void xeno_jepa_predict_bf16_avx2(const float* w, const uint16_t* x,
                                  float* y, int m, int n);

/* Two-layer inference path: W1[d_hid,d_in], optional b1[d_hid],
 * W2[d_out,d_hid], optional b2[d_out], BF16 input[d_in], FP32 output[d_out].
 * GELU uses the tanh approximation from the original PyTorch GELU definition.
 * No training, gradient, or native SIGReg implementation is provided.
 */
void xeno_jepa_forward_bf16_avx2(const float* w1, const float* b1,
                                  const float* w2, const float* b2,
                                  const uint16_t* x, float* y,
                                  int d_in, int d_hid, int d_out);

/* SIGReg isotropy loss ||Cov(Z) - I||_F^2 / d over BF16 rows Z[n,d].
 * Inference only: it returns a value, not a differentiable graph. */
float xeno_jepa_sigreg_bf16(const uint16_t* z, int n, int d);
#endif
