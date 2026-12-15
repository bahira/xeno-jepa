#ifndef XENO_JEPA_H
#define XENO_JEPA_H
#include <stdint.h>

/* Row-major FP32 weights [m,n], BF16 input [n], FP32 output [m].
 * AVX2 is selected at compile time when available; scalar fallback otherwise.
 * This primitive is one linear projection, not a complete JEPA architecture.
 */
void xeno_jepa_predict_bf16_avx2(const float* w, const uint16_t* x,
                                  float* y, int m, int n);
#endif
