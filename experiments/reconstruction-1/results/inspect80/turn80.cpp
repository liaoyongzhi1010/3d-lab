// CPU preview only. Full-resolution anisotropic Gaussian splatting via the
// perspective Jacobian, SH0/SH1 colors and front-to-back transmittance.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
using namespace std;
struct Input {float p[3],axis[9],rgb[3],sh[9],a;};
struct Draw {float u,v,A,B,C,color[3],a,rx,ry;};
struct Order {float z;int n;};
constexpr int L=320;
extern "C" void render(const Input* points, int n, const float* m, float f, int fs, uint8_t* output) {
    vector<Draw> list;
    vector<Order> order;
    list.reserve(n); order.reserve(n);
    const float t=160.f/f*1.3f;
    for(int i=0;i<n;i++){
        const Input& p=points[i];
        auto dot=[&](int r,const float* x){return m[r]*x[0]+m[r+1]*x[1]+m[r+2]*x[2];};
        float z=dot(8,p.p)+m[11],x=dot(0,p.p)+m[3],y=dot(4,p.p)+m[7];
        if(z<.01f)continue;
        float k=f/z,u=x*k+160,v=y*k+160;
        float tx=clamp(x/z,-t,t),ty=clamp(y/z,-t,t),a=.3f,b=0,c=.3f;
        for(int j=0;j<9;j+=3){
            float r=dot(8,p.axis+j);
            float q=k*(dot(0,p.axis+j)-tx*r), s=k*(dot(4,p.axis+j)-ty*r);
            a+=q*q; b+=q*s; c+=s*s;
        }
        float det=a*c-b*b;
        if(det<=0)continue;
        float rx=ceilf(3.34f*sqrtf(a)),ry=ceilf(3.34f*sqrtf(c));
        if(u+rx<0||u-rx>=L||v+ry<0||v-ry>=L)continue;
        Draw g{u,v,c/det,-b/det,a/det,{},p.a,rx,ry};
        float inv=.4886025119029199f/sqrtf(x*x+y*y+z*z);
        float dx=(m[0]*x+m[4]*y+m[8]*z)*inv;
        float dy=(m[1]*x+m[5]*y+m[9]*z)*inv;
        float dz=(m[2]*x+m[6]*y+m[10]*z)*inv;
        for(int j=0;j<3;j++){
            auto sh=p.sh+3*j;
            float val=p.rgb[j]-dy*sh[0]+dz*sh[1]-dx*sh[2];
            g.color[j]=fs==2?val:max(0.f,val);
        }
        order.push_back({z,(int)list.size()});
        list.push_back(g);
    }
    sort(order.begin(), order.end(), [](auto&a,auto&b){return a.z<b.z;});
    struct Pixel{float c[3]={0,0,0},T=1;};
    vector<Pixel> image(L*L);
    for(auto ix:order){
        const Draw&g=list[ix.n];
        int x0=max(0,(int)(g.u-g.rx)),x1=min(L-1,(int)(g.u+g.rx));
        int y0=max(0,(int)(g.v-g.ry)),y1=min(L-1,(int)(g.v+g.ry));
        for(int j=y0;j<=y1;j++){
            float y=j+.5f-g.v;
            for(int i=x0;i<=x1;i++){
                auto& p=image[j*L+i];
                if(p.T<.0001f)continue;
                float x=i+.5f-g.u;
                float q=(g.A*x+2*g.B*y)*x+g.C*y*y;
                if(q>11.1f)continue;
                float a=min(fs==1?.99f:.999f,g.a*expf(-.5f*q));
                if(a<1.f/255)continue;
                float w=p.T*a;
                p.T-=w;
                for(int h=0;h<3;h++)p.c[h]+=w*g.color[h];
            }
        }
    }
    for(auto&p:image) for(float v:p.c)
        *output++=uint8_t(nearbyintf(clamp(v*255.f+p.T*(fs==1?127.5f:128.f),0.f,255.f)));
}
