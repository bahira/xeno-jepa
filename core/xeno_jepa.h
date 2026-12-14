#ifndef XENO_JEPA_H
#define XENO_JEPA_H
#include <stdint.h>
void xeno_jepa_predict_bf16_avx2(const float* w, const uint16_t* x, float* y, int m, int n);
#endif