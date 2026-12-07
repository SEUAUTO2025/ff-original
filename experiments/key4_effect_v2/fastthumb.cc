// Exact grayscale + separable fixed-point bilinear thumbnail. No OpenMP threads.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
struct Range{int start;std::vector<int> weight;};
static std::vector<Range> ranges(int in,int out){
 std::vector<Range> ranges; double scale=double(in)/out, span=std::max(1.,scale);
 for(int i=0;i<out;i++){
  double mid=(i+.5)*scale,sum=0.;
  int begin=std::max(0,int(mid-span+.5)),end=std::min(in,int(mid+span+.5));
  std::vector<double> buf;for(int p=begin;p<end;p++){double w=std::max(0.,1.-std::abs((p+.5-mid)*(1./span)));buf.push_back(w);sum+=w;}
  Range r{begin,{}};for(double w:buf)r.weight.push_back(int(.5+w/sum*(1<<22)));ranges.push_back(std::move(r));
 }
 return ranges;
}
struct Workspace{int w=0,h=0; std::vector<int> gray,mid;std::vector<Range> x,y;};
template<int n> static void rgbgray(const unsigned char *__restrict in,int * __restrict out,int w){
 for(int k=0;k<w;k++) out[k]=(19595*in[n*k]+38470*in[n*k+1]+7471*in[n*k+2]+32768)>>16;
}
static thread_local Workspace a;
extern "C" int thumbnail32(const unsigned char *data, const unsigned char *const *rows,int w,int h,int pix,double* dst){
 if((!data && !rows)||w<1||h<1||(pix!=1&&pix!=3&&pix!=4))return -1;
 if(a.w!=w||a.h!=h){a.w=w;a.h=h;a.gray.resize(w);a.mid.resize(h*32);a.x=ranges(w,32);a.y=ranges(h,18);}
 for(int y=0;y<h;y++){
  const unsigned char *row=rows?rows[y]:data+y*(size_t)w*pix;
  if(pix==4)rgbgray<4>(row,a.gray.data(),w);
  else if(pix==3)rgbgray<3>(row,a.gray.data(),w);
  else for(int p=0;p<w;p++)a.gray[p]=row[p];
  for(int x=0;x<32;x++){
   const auto &r=a.x[x];int sum=1<<21;auto g=a.gray.data()+r.start;auto k=r.weight.data();
   for(int j=0;j<(int)r.weight.size();j++)sum+=g[j]*k[j];
   a.mid[y*32+x]=std::clamp(sum>>22,0,255);
  }
 }
 for(int y=0;y<18;y++){
  const auto &r=a.y[y];int s[32];std::fill(s,s+32,1<<21);
  for(int k=0;k<(int)r.weight.size();k++){auto v=&a.mid[(k+r.start)*32];int w=r.weight[k];for(int x=0;x<32;x++)s[x]+=v[x]*w;}
  for(int x=0;x<32;x++)dst[y*32+x]=std::clamp(s[x]>>22,0,255)/255.;
 }
 return 0;
}
