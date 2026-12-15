#include "../core/xeno_jepa.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t rng=0xC001D00Du;
static uint32_t next_u32(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static float randf(void){return ((float)(next_u32()&0xFFFFu)/32768.0f)-1.0f;}
static float bf16_to_f32(uint16_t b){union{uint32_t u;float f;}v;v.u=(uint32_t)b<<16;return v.f;}
static float gelu_ref(float x){return 0.5f*x*(1.0f+tanhf(0.7978845608028654f*(x+0.044715f*x*x*x)));}
int main(void){
 const int M=37,N=131,H=37,O=19;
 float*w=malloc((size_t)M*N*sizeof(float));uint16_t*x=malloc((size_t)N*sizeof(uint16_t));float*got=malloc((size_t)M*sizeof(float));
 float*w1=malloc((size_t)H*N*sizeof(float)),*b1=malloc((size_t)H*sizeof(float)),*w2=malloc((size_t)O*H*sizeof(float)),*b2=malloc((size_t)O*sizeof(float)),*out=malloc((size_t)O*sizeof(float)),*hidden=malloc((size_t)H*sizeof(float));
 if(!w||!x||!got||!w1||!b1||!w2||!b2||!out||!hidden)return 2;
 for(int i=0;i<M*N;++i)w[i]=randf();
 for(int j=0;j<N;++j){uint32_t bits;float f=randf()*4.0f;__builtin_memcpy(&bits,&f,4);bits+=0x7FFFu+((bits>>16)&1u);x[j]=(uint16_t)(bits>>16);}
 xeno_jepa_predict_bf16_avx2(w,x,got,M,N);
 for(int i=0;i<M;++i){float ref=0;for(int j=0;j<N;++j)ref+=w[(size_t)i*N+j]*bf16_to_f32(x[j]);if(fabsf(got[i]-ref)>2e-5f*(1+fabsf(ref))){fprintf(stderr,"projection mismatch row %d\n",i);return 1;}}
 for(int i=0;i<H*N;++i)w1[i]=randf()*0.1f;
 for(int i=0;i<H;++i)b1[i]=randf()*0.1f;
 for(int i=0;i<O*H;++i)w2[i]=randf()*0.1f;
 for(int i=0;i<O;++i)b2[i]=randf()*0.1f;
 for(int i=0;i<H;++i){float s=b1[i];for(int j=0;j<N;++j)s+=w1[(size_t)i*N+j]*bf16_to_f32(x[j]);hidden[i]=gelu_ref(s);}
 for(int i=0;i<O;++i){float s=b2[i];for(int j=0;j<H;++j)s+=w2[(size_t)i*H+j]*hidden[j];out[i]=s;}
 xeno_jepa_forward_bf16_avx2(w1,b1,w2,b2,x,got,N,H,O);
 for(int i=0;i<O;++i)if(fabsf(got[i]-out[i])>3e-5f*(1+fabsf(out[i]))){fprintf(stderr,"forward mismatch row %d got %.9g ref %.9g\n",i,got[i],out[i]);return 1;}
 puts("PASS: native projection and two-layer JEPA forward vs scalar oracle");
 free(w);free(x);free(got);free(w1);free(b1);free(w2);free(b2);free(out);free(hidden);return 0;
}
