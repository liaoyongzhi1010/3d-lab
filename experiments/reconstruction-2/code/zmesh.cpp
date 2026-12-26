// Input is a row-major H x W x 4 array of (u, v, destination z, source z).
// The two triangles within each source cell never bridge a source depth jump.
#include <algorithm>
#include <cmath>
extern "C" void zmesh(int H,int W,const double* q,const float* rgb,float* z,float* out) {
    auto triangle=[&](int i,int j,int k){
        const double *a=q+4*i,*b=q+4*j,*c=q+4*k;
        double lo=std::min({a[3],b[3],c[3]}), hi=std::max({a[3],b[3],c[3]});
        if (!(lo>0 && hi<1.06*lo && std::min({a[2],b[2],c[2]})>.01)) return;
        double dx=b[0]-a[0],dy=b[1]-a[1],ex=c[0]-a[0],ey=c[1]-a[1];
        double det=dx*ey-dy*ex;
        if (!(det>1e-8)) return;
        int x0=std::max(0,(int)std::ceil(std::min({a[0],b[0],c[0]})-1e-6));
        int y0=std::max(0,(int)std::ceil(std::min({a[1],b[1],c[1]})-1e-6));
        int x1=std::min(W-1,(int)std::floor(std::max({a[0],b[0],c[0]})+1e-6));
        int y1=std::min(H-1,(int)std::floor(std::max({a[1],b[1],c[1]})+1e-6));
        for (int y=y0;y<=y1;y++) for (int x=x0;x<=x1;x++){
            double u=((x-a[0])*ey-(y-a[1])*ex)/det;
            double v=((y-a[1])*dx-(x-a[0])*dy)/det;
            double t=1-u-v;
            if(std::min({t,u,v})< -1e-6) continue;
            t/=a[2]; u/=b[2]; v/=c[2];
            double depth=1/(t+u+v);
            int l=y*W+x;
            if(depth>=z[l]) continue;
            z[l]=depth;
            for(int ch=0;ch<3;ch++)
                out[3*l+ch]=depth*(t*rgb[3*i+ch]+u*rgb[3*j+ch]+v*rgb[3*k+ch]);
        }
    };
    for(int y=0;y<H-1;y++) for(int x=0;x<W-1;x++){
        int a=y*W+x;
        triangle(a,a+1,a+W); triangle(a+W+1,a+W,a+1);
    }
}
