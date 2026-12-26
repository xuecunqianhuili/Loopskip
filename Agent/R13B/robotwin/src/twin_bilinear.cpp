// Fixed RGB 640x480 to either RoboTwin view size. Unsigned pixels, separable
// linear kernel, signed 22-bit coefficients and intermediate uint8 rounding.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>

namespace {
using U=uint8_t;
constexpr int shift=22, bias=1<<(shift-1);
struct Kernel {
  int begin, count, weight[8];
  Kernel():begin(0),count(0),weight{} {}
  void create(int x, int n, int m) {
    double scale=double(n)/m, center=(x+0.5)*scale;
    begin=std::max(0,int(center-scale+0.5));
    count=std::min(n,int(center+scale+0.5))-begin;
    double values[8],total=0;
    for(int k=0;k<count;++k) {
      const double dx=std::abs((k+begin+0.5-center)*(1.0/scale));
      total+=(values[k]=std::max(0.0,1.0-dx));
    }
    for(int k=0;k<count;++k) weight[k]=int((values[k]/total)*(1<<shift)+0.5);
  }
};

template<int Factor> struct Bilinear {
  static constexpr int W=640/Factor, H=512/Factor;
  Kernel x[W], y[H];
  __m512i lut[3],lut2[3];
  Bilinear() {
    for(int i=0;i<W;++i)x[i].create(i,640,W);
    for(int i=0;i<H;++i)y[i].create(i,480,H);
    for(int j=0;j<3;++j) {
      U p[64],q[64];
      for(int b=0;b<16;++b) {
        const int byte=j*16+b;
        const int origin=(byte/3-j*16/3)*3*Factor+byte%3;
        for(int k=0;k<4;++k) {p[b*4+k]=origin+k*3;q[b*4+k]=origin+k*3+12;}
      }
      lut[j]=_mm512_loadu_si512(p);lut2[j]=_mm512_loadu_si512(q);
    }
  }
  static inline void edge(const U* in,U* out,const Kernel &k) {
    for(int c=0;c<3;++c) {
      int tmp=bias;
      for(int j=0;j<k.count;++j)tmp+=in[(k.begin+j)*3+c]*k.weight[j];
      out[c]=U(tmp>>shift);
    }
  }
  inline void horizontal(const U* in,U* out) const {
    edge(in,out,x[0]);
    int i=1;
    // At interior positions the scale is exactly 2 or 4. The 22-bit
    // coefficients reduce to [1,3,3,1]/8 or [1,3,5,7,7,5,3,1]/32.
    for(;i+16<W;i+=16) {
      const U* p=in+3*(Factor*i-Factor/2);
      for(int j=0;j<3;++j) {
        const U* q=p+3*Factor*(16*j/3);
        auto a=_mm512_loadu_si512(q), b=_mm512_loadu_si512(q+64);
        auto lane=_mm512_permutex2var_epi8(a,lut[j],b);
        __m512i v;
        if constexpr(Factor==2) {
          v=_mm512_dpbusd_epi32(_mm512_set1_epi32(4),lane,_mm512_set1_epi32(0x01030301));
          v=_mm512_srli_epi32(v,3);
        } else {
          v=_mm512_dpbusd_epi32(_mm512_set1_epi32(16),lane,_mm512_set1_epi32(0x07050301));
          v=_mm512_dpbusd_epi32(v,_mm512_permutex2var_epi8(a,lut2[j],b),_mm512_set1_epi32(0x01030507));
          v=_mm512_srli_epi32(v,5);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out+3*i+16*j),_mm512_cvtepi32_epi8(v));
      }
    }
    for(;i<W;++i)edge(in,out+3*i,x[i]);
  }
  void run(const U* src,U* dst,int stride) const {
    alignas(64) U tmp[8][3*W];
    int loaded=0;
    for(int i=0;i<H;++i) {
      const auto &k=y[i];
      while(loaded<k.begin+k.count) {
        horizontal(src+1920*loaded,tmp[loaded%8]);++loaded;
      }
      for(int x=0;x<3*W;x+=16) {
        auto value=_mm512_set1_epi32(bias);
        for(int j=0;j<k.count;++j) {
          const auto bytes=_mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp[(k.begin+j)%8]+x));
          auto samples=_mm512_cvtepu8_epi32(bytes);
          value=_mm512_add_epi32(value,_mm512_mullo_epi32(samples,_mm512_set1_epi32(k.weight[j])));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+stride*i+x),_mm512_cvtepi32_epi8(_mm512_srli_epi32(value,shift)));
      }
    }
  }
};
}
extern "C" void twin_bilinear(const uint8_t* src,uint8_t* dst,int head,int stride) {
  static const Bilinear<2> hi;
  static const Bilinear<4> wrist;
  if(head)hi.run(src,dst,stride);else wrist.run(src,dst,stride);
}
