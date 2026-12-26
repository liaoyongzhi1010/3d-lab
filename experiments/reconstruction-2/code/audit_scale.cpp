// CPU check of two scale-based proxies on frozen Flash3D Gaussians.
// Outputs predicted RGB, source-independent opacity, and three composited scale channels.
// Unit-size pixels, half-offset centers, front-to-back over operation.
#include <algorithm>
#include <cmath>
#include <vector>
#include <numeric>
extern "C" void splat(int n,int h,int w,const float* pc,const double* K,const double* T,float* out){
    const double fx=K[0],fy=K[4];
    std::vector<int> idx(n);
    std::vector<float> depth(n);
    std::iota(idx.begin(),idx.end(),0);
    for(int i=0;i<n;i++){
        const float* p=pc+i*23;
        depth[i]=T[8]*p[0]+T[9]*p[1]+T[10]*p[2]+T[11];
    }
    std::sort(idx.begin(),idx.end(),[&](int i,int j){return depth[i]<depth[j];});
    for(int i:idx){
        const float* p=pc+i*23;
        const float op=p[10];
        double z=depth[i];
        if(z<=.2 || op<1./255.)continue;
        double x=(T[0]*p[0]+T[1]*p[1]+T[2]*p[2]+T[3])/z;
        double y=(T[4]*p[0]+T[5]*p[1]+T[6]*p[2]+T[7])/z;
        double u=fx*x+K[2]-.5,v=fy*y+K[5]-.5;
        double a=p[3],b=p[4],c=p[5],d=p[6];
        double R[3][3]={{1-2*(c*c+d*d),2*(b*c-a*d),2*(b*d+a*c)},
                        {2*(b*c+a*d),1-2*(b*b+d*d),2*(c*d-a*b)},
                        {2*(b*d-a*c),2*(c*d+a*b),1-2*(c*c+b*b)}};
        x=std::clamp(x,-.65*w/fx,.65*w/fx);
        y=std::clamp(y,-.65*h/fy,.65*h/fy);
        double A=.3,B=0,C=.3;
        for(int k=0;k<3;k++){
            double du=0,dv=0;
            for(int j=0;j<3;j++){
                du+=(T[j]-x*T[8+j])*R[j][k];
                dv+=(T[4+j]-y*T[8+j])*R[j][k];
            }
            du*=p[7+k]*fx/z;dv*=p[7+k]*fy/z;
            A+=du*du;B+=du*dv;C+=dv*dv;
        }
        double det=A*C-B*B,cut=2*std::log(op*255);
        if(det<=0) continue;
        double dx=std::sqrt(cut*A),dy=std::sqrt(cut*C);
        int l=std::max(0,int(std::ceil(u-dx))),r=std::min(w-1,int(std::floor(u+dx)));
        int t=std::max(0,int(std::ceil(v-dy))),bot=std::min(h-1,int(std::floor(v+dy)));
        if(l>r||t>bot) continue;
        double dir[3],len=0;
        for(int k=0;k<3;k++){
            dir[k]=p[k]+T[k]*T[3]+T[4+k]*T[7]+T[8+k]*T[11];
            len+=dir[k]*dir[k];
        }
        double rgb[3];
        for(int k=0;k<3;k++){
            rgb[k]=std::max(0.,.5+.2820947918*p[11+k]+.4886025119/std::sqrt(len)*
                           (-dir[1]*p[14+k]+dir[2]*p[17+k]-dir[0]*p[20+k]));
        }
        for(int j=t;j<=bot;j++)for(int k=l;k<=r;k++){
            float* o=out+7*(j*w+k);
            double rem=1-o[3];
            if(rem<.0001) continue;
            double X=k-u,Y=j-v;
            double m=(C*X*X-2*B*X*Y+A*Y*Y)/det;
            if(m>cut) continue;
            double alpha=std::min(.99,op*std::exp(-.5*m)),weight=rem*alpha;
            if(rem-weight<.0001)continue;
            o[3]+=weight;
            for(int ch=0;ch<3;ch++){
                o[ch]+=rgb[ch]*weight;
                o[4+ch]+=p[7+ch]*weight;
            }
        }
    }
}
