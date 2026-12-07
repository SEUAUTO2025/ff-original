#include <algorithm>
#include <cmath>
// Project finite footprints or depth-connected source triangles. Perspective-correct source coordinates
// allow independent target RGB consistency checks. Nearest target z always wins.
extern "C" void surface(const float* vertex,const float* source_z,int h,int w,int H,int W,int step,
                        int point,float edge,float* depth,float* sx,float* sy){
 auto put=[&](int x,int y,float z,float u,float v){int t=y*W+x;
     if(depth[t]==0||depth[t]>z){depth[t]=z;sx[t]=u;sy[t]=v;}};
 if(point){
   for(int i=0;i<h*w;i++){const float* p=vertex+3*i;float u=p[0],v=p[1],z=p[2];
     if(!(z>1.e-5f&&u>-2&&v>-2&&u<W+1&&v<H+1))continue;
     int x=std::floor(u),y=std::floor(v);
     for(int b=y;b<=y+1;b++)for(int a=x;a<=x+1;a++)
       if(a>=0&&a<W&&b>=0&&b<H&&(1-std::abs(a-u))*(1-std::abs(b-v))>.02f)
         put(a,b,z,float(i%w),float(i/w));}
   return;
 }
 auto face=[&](int i,int j,int k){
   float near=std::min({source_z[i],source_z[j],source_z[k]});
   float far=std::max({source_z[i],source_z[j],source_z[k]});
   if(!(near>1.e-5f&&far<(1.f+edge)*near))return;
   const float* a=vertex+3*i;const float* b=vertex+3*j; const float* c=vertex+3*k;
   if(std::min({a[2],b[2],c[2]})<1.e-4f)return;
   float den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
   if(!(den>.02f))return; // source faces are clockwise in image coordinates. Reject reversed surfaces.
   int left=std::max(0,(int)std::ceil(std::min({a[0],b[0],c[0]})));
   int right=std::min(W-1,(int)std::floor(std::max({a[0],b[0],c[0]})));
   int top=std::max(0,(int)std::ceil(std::min({a[1],b[1],c[1]})));
   int bottom=std::min(H-1,(int)std::floor(std::max({a[1],b[1],c[1]})));
   float au=float(i%w*step+step/2),av=float(i/w*step+step/2),bu=float(j%w*step+step/2),bv=float(j/w*step+step/2),cu=float(k%w*step+step/2),cv=float(k/w*step+step/2);
   for(int y=top;y<=bottom;y++)for(int x=left;x<=right;x++){
     float s=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/den;
     float t=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/den;
     float r=1.f-s-t;if(std::min({s,t,r})<-.0001f)continue;
     s/=a[2];t/=b[2];r/=c[2];float z=1.f/(s+t+r);
     put(x,y,z,(s*au+t*bu+r*cu)*z,(s*av+t*bv+r*cv)*z);
   }
 };
 for(int y=0;y<h-1;y++)for(int x=0;x<w-1;x++){
   int a=y*w+x,b=a+1,c=a+w,d=c+1;
   if(std::abs(source_z[a]-source_z[d])<std::abs(source_z[b]-source_z[c])){face(a,b,d);face(a,d,c);}
   else {face(a,b,c);face(b,d,c);}
 }
}
