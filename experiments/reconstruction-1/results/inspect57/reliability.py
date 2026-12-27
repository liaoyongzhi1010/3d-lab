"""Render the exact unmodified confidence from chapter47. Ground truth never enters this module."""
from pathlib import Path
import sys,json,os,hashlib
import numpy as np
from PIL import Image
import torch
from gsplat import rasterization
from pipeline import cameras
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def ft(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32).contiguous()
def load_case(i,group):
    gen=group=='generation'
    src=Path(os.environ['PRE'])/i if gen else Path('../inspect55/data')/i
    old=Path(os.environ['OLD'])/i
    gs=next(d/'gs_raw.npz' for d in (src,Path(os.environ['PRE'])/i,old) if (d/'gs_raw.npz').exists())
    if gen:
        meta=read(src/'P.json')
        archive=gs.parent/'raw.npz'
        assert sha(archive)==meta['weights'] and sha(src/'input.png')==meta['input']
    else:
        meta=read(src/'render.json')
        archive=src/'signals.npz'
        assert sha(archive)==meta['signals'] and sha(src/'input.png')==meta['input'] and sha(gs)==meta['gs']
    return src,gs,archive
@torch.inference_mode()
def process(i,group):
    gen=group=='generation'
    dest=Path('gen' if gen else 'data')/i
    dest.mkdir(exist_ok=True,parents=True)
    src,gs,archive=load_case(i,group)
    record=dest/'record.json';out=dest/'confidence.npz';code=sha(Path(__file__))
    if record.exists():
        r=read(record)
        if r['code']==code and r['gs']==sha(gs) and r['archive']==sha(archive) and r['result']==sha(out):return
    with Image.open(src/'input.png') as im:
        assert im.size==(640,640) and im.mode=='RGBA'
        mask=ft(np.asarray(im.getchannel('A'),dtype='f')/255)
    with np.load(gs) as d:x,q,s,o=[ft(d[k]) for k in ('xyz','rotation','scale','opacity')]
    assert len(x)==16384 and o.ndim==1
    v=ft([[[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]]])
    k=ft(cameras(size=640)[1][:1])
    dep,a,_=rasterization(x,q,s,o,torch.zeros_like(x),v,k,640,640,render_mode='ED',near_plane=.05,far_plane=10.)
    uvz=(x@v[0,:3,:3].T+v[0,:3,3])@k[0].T
    uv=(uvz[:,:2]/uvz[:,2:]).floor().long()
    u,y=uv.clamp(0,639).T
    inside=(uv==uv.clamp(0,639)).all(-1)&(mask[y,u]>.5)
    delta=uvz[:,2]-dep[0,y,u,0]
    support=torch.where(inside,.42+.58*torch.exp(-.5*(delta/.06)**2)*a[0,y,u,0],.10)
    rows=[]
    for E,K in zip(*map(ft,cameras())):
        z=x@E[2,:3]+E[2,3]
        r,alpha,_=rasterization(x,q,s,o,torch.stack([z,z*z,support],1),E[None],K[None],320,320,near_plane=.05,far_plane=10.)
        values=r[0]/alpha[0].clamp_min(1.e-6)
        sigma=(values[...,1]-values[...,0].square()).clamp_min(0).sqrt()
        rows.append(torch.stack([values[...,0],alpha[0,...,0],sigma,values[...,2]]))
    z,a,sigma,support=torch.stack(rows,1).cpu().numpy()
    m=a>.5;C=a*support*np.exp(-sigma/.105);depth=np.where(m,z,0)
    assert np.isfinite(C).all() and C.min()>=0 and C.max()<=1.0001
    with np.load(archive) as h:
        old=h['depth'] if gen else h['tgs']
        assert np.array_equal(old>0,m)
        err=float(np.abs(old-depth).max())
        assert err<1.e-5
        cferr=float(np.abs(h['confidence']-C).max()) if gen else None
        if gen:assert cferr<1.e-5,cferr
    fields=dict(alpha=a,dispersion=sigma,support=support,confidence=C)
    if gen:fields['tgs']=depth
    np.savez_compressed(out,**{k:np.ascontiguousarray(np.where(m,v,0),dtype='<f4') for k,v in fields.items()})
    record.write_text(json.dumps(dict(id=i,group=group,input=sha(src/'input.png'),gs=sha(gs),archive=sha(archive),result=sha(out),
       depth_diff=err,confidence_diff=cferr,device=torch.cuda.get_device_name(),code=code),indent=2)+'\n')
    print(i,group,err,cferr,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for g in ('dev','test','generation'):
        inputs=list(read(g+'.json')) if g!='generation' else (os.environ['DEV47']+' '+os.environ['ADD47']).split()
        assert len(inputs)=={'dev':5,'test':30,'generation':26}[g]
        for name in inputs:process(name,g)
