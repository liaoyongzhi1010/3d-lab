"""One visible RGBA view -> one Gaussian field -> six distinct camera-Z maps. No GT access."""
from pathlib import Path
import torch,numpy as np,sys,time,math,json,hashlib
from PIL import Image
from pipeline import LAB,cameras,encode,ANGLES,seed_all
from gsplat import rasterization
X=LAB/'results/pilot-v1/report/depth34'
F=X.parent/'depth35'
CASES=['T10','W116','W118','T11','T12','W101','W117','W98']
def ft(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
def src(c):
    x=ft(np.array(Image.open(X/c/'input.png')).astype('f'))/255
    assert x.shape==(640,640,4)
    return x[:,:,:3]*x[:,:,3:]+1.-x[:,:,3:],x[:,:,3]>.5
def where(c):
    d=F/c;d.mkdir(exist_ok=True,parents=True)
    return d
def save(c,tag,depth,mask,meta):
    d=where(c)
    assert depth.shape==mask.shape==(6,320,320)
    assert np.isfinite(depth[mask]).all() and mask.any((1,2)).all()
    depth=np.where(mask,depth,0.).astype('f')
    np.savez_compressed(d/(tag+'.npz'),mask=mask,depth=depth)
    grid=encode(depth,mask)
    assert grid.size==(640,960)
    grid.save(d/(tag+'.png'))
    meta.update(angles=ANGLES,area=mask.sum((1,2)).tolist(),input_sha256=hashlib.sha256((X/c/'input.png').read_bytes()).hexdigest())
    (d/(tag+'.json')).write_text(json.dumps(meta,indent=2))
    print('SIX',c,tag,meta['area'],flush=True)
def raster(params,e,k,w):
    xyz,q,s,o=params
    z,a,_=rasterization(xyz.contiguous(),q.contiguous(),s.contiguous(),o.flatten().contiguous(),torch.zeros_like(xyz),e.contiguous(),k.contiguous(),w,w,render_mode='ED',near_plane=.05,far_plane=10.)
    return z[...,0],a[...,0]
def project(c,tag,params,meta):
    v,k=map(ft,cameras())
    z,a=raster(params,v,k,320)
    meta.update(n=len(params[0]))
    save(c,tag,z.cpu().numpy(),(a>.5).cpu().numpy(),meta)
def ref_cam(w):
    return ft([[[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]]]),ft(cameras(size=w)[1][:1])
def cache(c,tag,p):
    tmp=where(c)/(tag+'-field.pt')
    torch.save(tuple(x.detach().cpu() for x in p),tmp)
def field(c,tag):
    return torch.load(where(c)/(tag+'-field.pt'),weights_only=True,map_location='cuda')
