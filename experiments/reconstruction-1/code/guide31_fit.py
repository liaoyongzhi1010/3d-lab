"""Test-time chair-specific structural proxy. Inputs are calibrated RGBA and SI xyz, opacity.
The box grammar assumes a level rectangular seat, four square feet and evenly spaced posts.
No mesh, identity-dependent dimension, generated target, or GT depth is an input.
"""
import sys,json,shutil,itertools
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
import trimesh as tm,open3d as o3
from pipeline import cameras,encode
from guide31 import paths
def runs(m):
    return (np.flatnonzero(np.diff(np.r_[False,m,False])).reshape(-1,2))
def fit(input_file,si,allow_merge=True,init_angle=.25):
    x=np.asarray(Image.open(input_file)).astype(float)
    sz=len(x);r,g,b,a=x.transpose(2,0,1)
    red=(r>2*g)&(a>127); blue=(b>1.35*r)&(a>127); wood=(a>127)&~(red|blue)
    def bounds(m):
        v,u=np.where(m)
        return np.array([u.min(),u.max()+1,v.min(),v.max()+1],float)
    rail=bounds(red);seat=bounds(wood)
    # Bright plane transitions identify front faces, even where projected parts touch.
    y0,y1=rail[2:].astype(int)
    ids=[]
    for v in range(int(.3*y0+.7*y1),int(.1*y0+.9*y1)):
        sample=r[v]*red[v]
        bright=sample>0.93*sample.max()
        ids.append(len([1 for u,vv in runs(bright) if vv-u>=3]))
    n=int(np.median(ids));assert 2<=n<=12
    legs=[]
    for lo,hi in runs(blue.any(0)):
        if hi-lo>4:legs.append([lo,hi,np.where(blue[:,lo:hi])[0].max()+1])
    assert len(legs)==4 or (allow_merge and len(legs)==3),legs
    legs=np.asarray(legs)
    f=cameras(size=sz)[1][0,0,0];ctr=sz/2
    if si is None:
        dims=np.array([init_angle,.35,.2])
    else:
        with np.load(si) as h:cloud=h['xyz'][h['opacity'].reshape(-1)>.15]
        top=cloud[cloud[:,2]>np.quantile(cloud[:,2],.69)]
        u=np.linalg.eigh(np.cov(top[:,:2].T))[1][:,-1];u*=np.sign(u[0])
        theta=np.arctan2(-u[1],u[0])
        lo,hi=np.quantile(cloud[:,:2]@u,[.04,.96])
        dims=np.array([theta,(hi-lo)*.48,np.ptp(np.quantile(cloud[:,:2]@[np.sin(theta),np.cos(theta)],[.05,.95]))*.42])
    # Camera points along -x. Fit leg projections using their horizontal intervals and bottoms.
    corners=np.array(list(itertools.product([-.5,.5],repeat=3)))
    def frame(t):return np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1.]])
    def project(P):
        return np.stack((P[...,1],-P[...,2]),axis=-1)*f/(2-P[...,:1])+ctr
    def proj(center,size,t):
        xy=project((center+corners*size)@frame(t))
        return np.array([xy[:,0].min(),xy[:,0].max(),xy[:,1].min(),xy[:,1].max()])
    def resid(par,pair=None):
        t,w,l,th,h=par
        spans=sorted([proj([sx*w,sy*l,-h/2],[th,th,h],t)[[0,1,3]].tolist() for sx,sy in itertools.product([-1,1],repeat=2)])
        if pair is not None:
            # The union of two touching projected legs is one blue interval.
            a,b=spans[pair:pair+2]
            joint=[a[0],max(a[1],b[1]),max(a[2],b[2])]
            gap=max(0,b[0]-a[1]-1)
            seen=spans[:pair]+[joint]+spans[pair+2:]
            return np.r_[(np.array(seen)-legs).ravel(),gap,(par[:3]-dims)*[5,6,6]]
        return np.r_[(np.array(spans)-legs).ravel(),(par[:3]-dims)*[5,6,6]]
    pair=None
    if len(legs)==3:
        # Enumerate the occluded pair and possible initial poses using only the input.
        trials=[]
        for i,ang in itertools.product(range(3),[dims[0],.2,.5,.9,1.23]):
            t0=np.clip([ang,*dims[1:],.07,.4],[.01,.15,.07,.03,.18],[1.4,.55,.27,.13,.6])
            trial=least_squares(resid,t0,args=(i,),bounds=([0,.1,.04,.02,.12],[1.56,.7,.4,.18,.75]),loss='soft_l1',max_nfev=150)
            trials.append((trial.cost,i,trial.x))
        _,pair,par=min(trials,key=lambda x:x[0])
    else:
        par=least_squares(resid,np.clip(np.r_[dims,.07,.4],[.05,.15,.07,.03,.18],[.8,.55,.27,.13,.6]),bounds=([0,.1,.04,.02,.12],[1.15,.7,.4,.18,.75]),loss='soft_l1').x
    theta,w,l,t,h=par
    def seat_obj(p):
        sw,sl,zt,zb=p
        return np.r_[proj([0,0,(zt+zb)/2],[2*sw,2*sl,zt-zb],theta)-seat,10*(sw-w-.7*t),10*(sl-l-.7*t)]
    sw,sl,zt,zb=least_squares(seat_obj,[w+t,l+t,0,-.1]).x
    # Fit rail and slats by matching their visible silhouette and first upper edge.
    def railobj(p):
        rw,off,up=p
        top=proj([0,-off,up-t/2],[rw*2,t,t],theta)
        return np.r_[top[:3]-rail[:3],(off-l)*48,(rw-sw)*36]
    rw,off,up=least_squares(railobj,[sw,l,.4]).x
    edge=np.where(red[:,int(rail[0])+2])[0]
    ht=np.clip(len(edge)*(2-w*np.cos(theta))/f,.75*t,1.5*t)
    items=[]
    def box(pos,size):
        t0=tm.creation.box(size);t0.vertices=(t0.vertices+pos)@frame(theta);items.append(t0)
    box([0,0,(zt+zb)/2],[2*sw,2*sl,zt-zb])
    for i,j in itertools.product([-1,1],repeat=2):
        box([i*w,j*l,(zb-h)/2],[t,t,h+zb])
    box([0,-off,up-ht/2],[2*rw,ht,ht])
    width=min(.89*t,.58*2*rw/n)
    for p in np.linspace(-rw+.65*t,rw-.65*t,n):
        box([p,-off,(zt+up-ht)/2],[width,width,up-ht-zt+.001])
    return tm.util.concatenate(items),dict(posts=n,initial=dims.tolist(),legs=par.tolist(),seat=[sw,sl,zt,zb],rail=[rw,off,up,ht],width=width,observed=len(legs),pair=pair,leg_error=float(np.abs(resid(par,pair)[:legs.size]).mean()))
def render(c,ablate=False):
    img,o,d=paths(c)
    geom,meta=fit(img,None if ablate else d/'r18/predicted.npz')
    print(c,meta,flush=True)
    if ablate:
        d=d/'no_si';d.mkdir(exist_ok=True)
        shutil.copyfile(d.parent/'reference.png',d/'reference.png')
    dst=d/'fit_input/r18'
    dst.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(d/'reference.png',dst.parent/'reference.png')
    geom.export(d/'proxy.ply')
    (d/'parameters.json').write_text(json.dumps(meta,indent=2))
    sc=o3.t.geometry.RaycastingScene(nthreads=2)
    sc.add_triangles(o3.core.Tensor(np.asarray(geom.vertices,'f')),o3.core.Tensor(np.asarray(geom.faces,'uint32')))
    E,K=cameras()
    z=np.stack([sc.cast_rays(sc.create_rays_pinhole(o3.core.Tensor(k),o3.core.Tensor(e),320,320),nthreads=2)['t_hit'].numpy() for e,k in zip(E,K)])
    mask=np.isfinite(z);z[~mask]=0
    np.savez_compressed(dst/'geometry.npz',depth=z,mask=mask)
    encode(z,mask).save(d/'adjusted.png')
if __name__=='__main__':
    for c in sys.argv[1:]:
        if c.startswith('W'):render(c,'--ablate' in sys.argv)
