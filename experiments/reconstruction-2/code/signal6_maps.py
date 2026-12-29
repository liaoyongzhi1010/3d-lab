"""Source projection and temporal consistency. Never reads target photographs."""
from stretch3_prepare import *
from focus4_pcd import keypose
from unittest.mock import patch
from hq25_post import center
import gate,time,hashlib
dest=root/'results/signal6'
def grades(src,z,K0,K,T,a,neighbors):
    k0,k=K0.copy(),K.copy()
    k0[0,2]+=28;k[0,2]+=28
    y,x=np.mgrid[:320,:568].astype('f')
    with patch.multiple(gate,W=568,xx=x,yy=y):
        ref,s,e=[q[:,28:-28] for q in gate.project(src,z,k0,k,T)]
    observed=np.exp(-gate.error(a,ref)/.08)
    timecheck=np.mean([gate.temporal(a[:,:,::-1],b[:,:,::-1]) for b in neighbors],0)
    return np.stack([s,e,observed,timecheck]).astype(np.float16)
def weight(arr,name):
    seen,edge,source,temp=arr.astype('f')
    if name=='Equal':return np.ones_like(source)
    a=source if name in ('Photo','Both') else 1.
    b=temp if name in ('Flow','Both') else 1.
    return np.where(edge>.5,.12,np.where(seen>.5,a,b)).astype('f')
def run(r):
    tick=time.monotonic()
    d,src,old,K,T,_=setup(r)
    out=dest/d.name
    out.mkdir(exist_ok=True,parents=True)
    s=keypose(d)[0]
    cam=np.load(s/'poses.npz')
    meta=json.loads((s/'video/complete.json').read_text())
    assert meta['seed']==123
    im=f.rgb(src/'wide.png')
    z=np.load(src/'wide_depth.npy')
    z[:,28:-28]=np.load(paths(r['n'],False)[1]/'depth_layers.npy')[0]
    frames=[None]+[f.rgb(s/'video'/f'{j:02}.png') for j in range(1,25)]
    manifest={}
    for j in range(1,25):
        neighbors=[frames[i] for i in (j-1,j+1) if 1<=i<=24]
        m=grades(im,z,cam['K'][0],cam['K'][j],cam['T'][j],frames[j],neighbors)
        assert np.isfinite(m).all()
        np.save(out/f'm{j}.npy',m)
        manifest[j]=digest(s/'video'/f'{j:02}.png')
    # Secondary diagnostic at exact end-camera of a separate 1024 render-guided video.
    a,b=[center(old/'video'/f'{j:02}.png') for j in (24,23)]
    val=grades(im,z,K[0],K[24],T[24],a,[b])
    assert np.array_equal((val[0]+val[1])==0,np.load(d/'24.npz')['reg']==2)
    np.save(out/'monitor.npy',val)
    rec=dict(n=r['n'],scene=d.name,seconds=time.monotonic()-tick,seed=123,source=digest(src/'wide.pt'),
             video=manifest,cameras=digest(s/'poses.npz'),sha=digest(Path(__file__)))
    (out/'maps.json').write_text(json.dumps(rec,indent=2))
    print(d.name,rec['seconds'],flush=True)
if __name__=='__main__':
    for row in cases():run(row)
