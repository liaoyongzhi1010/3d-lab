// Independent CPU visualization for inspection. Foreground silhouettes only; nominal cameras.
// Feed six RGB images, 320 by 320, through stdin. Output a support code (0 background,
// 1 supported, 2 lacks support) for each pixel. Not used as a training or selection signal.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace std;
constexpr int N=320, K=N*N, R=3;
unsigned char rgb[6][K][3],mask[6][K],nearby[6][K],pred[6][K];
double med(vector<double>&v){sort(v.begin(),v.end());return (v[v.size()/2-1]+v[v.size()/2])/2;}
void segment(int j){
 vector<int> ids;for(int i=0;i<N;i++){ids.push_back(i);ids.push_back(K-i-1);ids.push_back(i*N);ids.push_back((i+1)*N-1);}
 double bg[3];for(int c=0;c<3;c++){vector<double> x;for(int i:ids)x.push_back(rgb[j][i][c]);bg[c]=med(x);}
 auto dist=[&](int i){double z=0;for(int c=0;c<3;c++){double d=bg[c]-rgb[j][i][c];z+=d*d;}return sqrt(z/3);};
 vector<double> ds;for(int i:ids)ds.push_back(dist(i));double th=max(12.,6*med(ds));
 vector<bool> active(K,false);for(int i=0;i<K;i++)active[i]=(dist(i)>th);
 for(int i=0;i<K;i++)if(active[i]){
  vector<int> q={i};active[i]=false;
  for(size_t h=0;h<q.size();h++){int u=q[h];for(int y=max(0,u/N-1);y<=min(N-1,u/N+1);y++)for(int x=max(0,u%N-1);x<=min(N-1,u%N+1);x++)if(active[y*N+x]){active[y*N+x]=false;q.push_back(y*N+x);}}
  if(q.size()>=48)for(int p:q)mask[j][p]=1;
 }
 for(int i=0;i<K;i++)if(mask[j][i])for(int y=max(0,i/N-R);y<=min(N-1,i/N+R);y++)for(int x=max(0,i%N-R);x<=min(N-1,i%N+R);x++)nearby[j][y*N+x]=1;
}
struct Vec{double x,y,z; Vec operator+(Vec r)const{return{x+r.x,y+r.y,z+r.z};}Vec operator*(double k)const{return{x*k,y*k,z*k};}double dot(Vec r)const{return x*r.x+y*r.y+z*r.z;}Vec cross(Vec r)const{return{y*r.z-z*r.y,z*r.x-x*r.z,x*r.y-y*r.x};}};
int main(){
 if(fread(rgb,1,sizeof(rgb),stdin)!=sizeof(rgb))return 1;
 Vec X[6],Y[6],Z[6];double rad=acos(-1.)/180,f=160/tan(rad*47.1/2);
 for(int j=0;j<6;j++){
  segment(j);double a=(30+60*j)*rad,e=(j%2?-20:30)*rad;
  Z[j]={-cos(e)*cos(a),-cos(e)*sin(a),-sin(e)};X[j]={-sin(a),cos(a),0};Y[j]=Z[j].cross(X[j]);
 }
 for(int j=0;j<6;j++)for(int i=0;i<K;i++)if(mask[j][i]){
  Vec orig=Z[j]*-2, ray=Z[j]+X[j]*((i%N-159.5)/f)+Y[j]*((i/N-159.5)/f);
  pred[j][i]=2;
  for(int t=0;t<144;t++){
   int l=(t%2)?71-t/2:72+t/2;
   Vec p=orig+ray*(.9+2.2*l/143.);bool ok=true;
   for(int r=1;r<6;r++){int k=(j+r)%6;
    double z=p.dot(Z[k])+2;if(z<.05){ok=false;break;}
    int x=floor(160+f*p.dot(X[k])/z),y=floor(160+f*p.dot(Y[k])/z);
    if(x<0||x>=N||y<0||y>=N||!nearby[k][y*N+x]){ok=false;break;}
   }
   if(ok){pred[j][i]=1;break;}
  }
 }
 return fwrite(pred,1,sizeof(pred),stdout)==sizeof(pred)?0:1;
}
