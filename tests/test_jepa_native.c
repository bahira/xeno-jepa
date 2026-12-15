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

 /* SIGReg oracle: same loss, independent formulation (raw moments minus
  * mean products, double precision, column-major accumulation). */
 {
  const int NR=97, DR=8;
  uint16_t *z=malloc((size_t)NR*DR*sizeof(uint16_t));
  if(!z)return 2;
  for(int i=0;i<NR*DR;++i){uint32_t bits;float f=randf()*2.0f;__builtin_memcpy(&bits,&f,4);bits+=0x7FFFu+((bits>>16)&1u);z[i]=(uint16_t)(bits>>16);}
  double mu[8]={0},raw[8][8]={{0}};
  for(int i=0;i<NR;++i)for(int j=0;j<DR;++j)mu[j]+=(double)bf16_to_f32(z[i*DR+j]);
  for(int j=0;j<DR;++j)mu[j]/=(double)NR;
  for(int i=0;i<NR;++i)for(int a=0;a<DR;++a)for(int b=0;b<DR;++b)raw[a][b]+=(double)bf16_to_f32(z[i*DR+a])*(double)bf16_to_f32(z[i*DR+b]);
  double ref=0;
  for(int a=0;a<DR;++a)for(int b=0;b<DR;++b){double c=raw[a][b]/(double)NR-mu[a]*mu[b];double delta=c-(a==b?1.0:0.0);ref+=delta*delta;}
  ref/=(double)DR;
  float got_sig=xeno_jepa_sigreg_bf16(z,NR,DR);
  if(fabs((double)got_sig-ref)>1e-3*(1.0+fabs(ref))){fprintf(stderr,"sigreg mismatch got %.9g ref %.9g\n",got_sig,ref);return 1;}
  xeno_jepa_sigreg_bf16(NULL,NR,DR);
  free(z);
 }
 puts("PASS: native projection, two-layer JEPA forward and SIGReg vs scalar oracle");
 free(w);free(x);free(got);free(w1);free(b1);free(w2);free(b2);free(out);free(hidden);return 0;
}
