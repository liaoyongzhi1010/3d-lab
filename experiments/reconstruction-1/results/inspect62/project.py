"""Test-time projection onto a shared silhouette volume. Inference reads input, D and F only."""
from pathlib import Path
import sys,time,hashlib,json,math
import numpy as np,cv2
from PIL import Image
from scipy import ndimage as ndi
from numba import njit
cv2.setNumThreads(1)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def tiles(a):
    return a.reshape((3,320,2,320)+a.shape[2:]).swapaxes(1,2).reshape((6,320,320)+a.shape[2:])
def grid(a):return a.reshape(3,2,320,320,3).swapaxes(1,2).reshape(960,640,3)
def cameras():
    axes=[]
    for az,el in np.deg2rad([(30,30),(90,-20),(150,30),(210,-20),(270,30),(330,-20),(0,0)]):
        z=-np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        x=np.cross([0.,0.,-1.],z);x/=np.linalg.norm(x)
        axes.append([x,np.cross(z,x),z])
    return np.array(axes,'f')
E=cameras()
f=160./np.tan(np.deg2rad(47.1)/2)
def sample(a,x,y,fill=0):
    return cv2.remap(a,x.astype('f'),y.astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=fill)
def sdf(m):
    d=lambda v:cv2.distanceTransform(v.astype('uint8'),cv2.DIST_L2,5)
    return d(m)-d(~m)
def fg(im):
    border=np.concatenate([im[0],im[-1],im[:,0],im[:,-1]])
    diff=lambda x:np.mean((x.astype('f')-np.median(border,axis=0))**2,axis=-1)**.5
    m=diff(im)>max(12.,6*np.median(diff(border)))
    n,c,t,_=cv2.connectedComponentsWithStats(m.astype('uint8'))
    keep=t[:,4]>=48;keep[0]=False
    return keep[c]
def shape(source,depth,imgs,n,mode):
    # Plane sweep along source camera rays with depth restricted to the object box.
    zz=np.linspace(1.25,2.75,n,dtype='f')
    y,x=np.mgrid[:n,:n].astype('f')
    u=(x+.5)*320/n-.5;v=(y+.5)*320/n-.5
    s=sample(sdf(source),u,v)
    ys,xs=np.nonzero(s>-4)
    U=(u[ys,xs]-159.5)/f;V=(v[ys,xs]-159.5)/f
    dist=[]
    for m,im in zip(depth,imgs):
        a=sdf(m);b=sdf(fg(im))
        dist.append(a if mode=='prior' else np.clip(a,-22,22)*.55+np.clip(b,-22,22)*.45)
    result=np.full((n,n,n),-3.,'f')
    for st in range(0,len(ys),3000):
        j=slice(st,st+3000)
        X=2-zz[None];Y=U[j,None]*zz[None];Z=-V[j,None]*zz[None]
        z=[]
        for e,d in zip(E,dist):
            pr=lambda a:e[a,0]*X+e[a,1]*Y+e[a,2]*Z
            scale=f/(pr(2)+2.)
            z.append(sample(d,pr(0)*scale+159.5,pr(1)*scale+159.5,-38))
        # Allow one contradictory camera.
        q=np.partition(np.stack(z),1,axis=0)[1]
        a=s[ys[j],xs[j],None]
        if mode!='unbound':
            q=np.minimum(q,a)
        result[ys[j],xs[j]]=np.clip(q,-4,4)
    result=ndi.gaussian_filter(result,(.83,.83,1.03))
    result[:,:,[0,-1]]=-3
    return result
@njit(inline='always')
def readvol(V,x,y,z,foc):
    n=V.shape[0]
    k=(2.-x-1.25)*(n-1)/1.5
    u=(y*foc/(2.-x)+160.)*n/320-.5
    v=(-z*foc/(2.-x)+160.)*n/320-.5
    if k<0 or k>=n-1 or u<0 or u>=n-1 or v<0 or v>=n-1:return -4.
    a=int(v);b=int(u);c=int(k)
    i=v-a;j=u-b;l=k-c
    return (((1-l)*V[a,b,c]+l*V[a,b,c+1])*(1-j)+((1-l)*V[a,b+1,c]+l*V[a,b+1,c+1])*j)*(1-i)+(((1-l)*V[a+1,b,c]+l*V[a+1,b,c+1])*(1-j)+((1-l)*V[a+1,b+1,c]+l*V[a+1,b+1,c+1])*j)*i
@njit(cache=True)
def trace(V,R,foc):
    out=np.zeros((len(R),320,320),np.float32)
    for m in range(len(R)):
        for v in range(320):
            for u in range(320):
                a=(u-159.5)/foc;b=(v-159.5)/foc
                rx=R[m,0,0]*a+R[m,1,0]*b+R[m,2,0]
                ry=R[m,0,1]*a+R[m,1,1]*b+R[m,2,1]
                rz=R[m,0,2]*a+R[m,1,2]*b+R[m,2,2]
                s=2/(1+a*a+b*b)
                d=s*s-3.19/(1+a*a+b*b)
                if d<=0:continue
                d=math.sqrt(d)
                t=s-d;end=s+d
                while t<end:
                    val=readvol(V,rx*t-2*R[m,2,0],ry*t-2*R[m,2,1],rz*t-2*R[m,2,2],foc)
                    if val>0:
                        lo=t-.009;hi=t
                        for r in range(6):
                            z=(lo+hi)*.5
                            if readvol(V,rx*z-2*R[m,2,0],ry*z-2*R[m,2,1],rz*z-2*R[m,2,2],foc)>0:hi=z
                            else:lo=z
                        out[m,v,u]=hi
                        break
                    t+=.009 if val< -2 else .004
    return out
def radiance(depth,images,masks,source_only=False):
    # For a surface point, use all visible observations regardless of rendering direction.
    smaps=[sdf(m) for m in masks]
    tex=[im[tuple(ndi.distance_transform_edt(~m,return_distances=False,return_indices=True))] for im,m in zip(images,masks)]
    outputs=[]
    for k,z in enumerate(depth[:6]):
        y,x=np.nonzero(z)
        out=np.full((320,320,3),128,'uint8')
        if len(y)==0:raise ValueError('empty projection')
        pos=np.stack([(x-159.5)/f,(y-159.5)/f,np.ones(len(y))],1).astype('f')*z[y,x,None]
        pos[:,2]-=2.;pos=pos@E[k]
        results=[];ws=[]
        def val(a,u,v):return sample(a,u[:,None],v[:,None])[:,0]
        for j,e in enumerate(E):
            p=pos@e.T;p[:,2]+=2.
            u,v=(p[:,:2]*f/p[:,2:]+159.5).T
            color=val(tex[j],u,v).astype('f')
            delta=np.abs(p[:,2]-val(depth[j],u,v))
            w=np.exp(-np.minimum(10.,(delta/.042)**2))*np.clip((val(smaps[j],u,v)+.5)/4,0,1)
            results.append(color)
            ws.append(w)
        colors=np.stack(results);w=np.stack(ws)
        src=colors[-1]
        w[-1]=w[-1]*2.5+.75
        if source_only:w[:-1]=0.
        c=(colors*w[:,:,None]).sum(0)/w.sum(0)[:,None]
        norm=np.sqrt(((colors-c[None])**2).mean(2))
        w*=1./(1+(norm/52.)**2)
        c=(colors*w[:,:,None]).sum(0)/w.sum(0)[:,None]
        out[y,x]=np.clip(c+.5,0,255).astype('uint8')
        outputs.append(out)
    return grid(np.stack(outputs))
def infer(d,mode='joint',n=192):
    out=d/(mode+'.png')
    if out.with_suffix('.json').exists():return
    t=time.time()
    def load(k):return np.asarray(Image.open(d/(k+'.png')))
    c=cv2.resize(load('input'),(320,320),interpolation=cv2.INTER_AREA)
    mask=c[:,:,3]>127
    fixed=tiles(load('F')[:,:,:3])
    dep=tiles(load('D')[:,:,3])>127
    vol=shape(mask,dep,fixed,n,mode)
    if mode!='unbound':
        nonzero=(vol.max(2)>0).astype('uint8')
        coverage=(nonzero>0).sum()/max(1,(cv2.resize(mask.astype('uint8'),(n,n))>0).sum())
    else:coverage=0
    z=trace(vol,E,f)
    rgb=radiance(z,[*fixed,c[:,:,:3]],[*(fg(x) for x in fixed),mask],mode=='source')
    Image.fromarray(rgb).save(out)
    rec=dict(id=d.name,mode=mode,inputs={a:sha(d/(a+'.png')) for a in ['input','F','D']},code=sha(Path(__file__)),rgb=sha(out),coverage=float(coverage),seconds=time.time()-t,volume=n)
    out.with_suffix('.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(d.name,mode,round(time.time()-t,2),round(float(coverage),3))
if __name__=='__main__':
    for i in (sys.argv[2:] or sorted(d.name for d in Path('cases').iterdir())):infer(Path('cases')/i,sys.argv[1])
