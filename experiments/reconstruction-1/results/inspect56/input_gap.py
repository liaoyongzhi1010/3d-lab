"""Read-only source evidence on frozen Gaussians. Does not load GT, labels, or old detection masks."""
from pathlib import Path
from PIL import Image
import os,sys,json,hashlib
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from gsplat import rasterization
from pipeline import cameras

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def tensor(a):return torch.as_tensor(a,device='cuda',dtype=torch.float32).contiguous()
def enclosed(m):
    return np.logical_and(np.maximum.accumulate(m,1),np.maximum.accumulate(m[:,::-1],1)[:,::-1])
def source_gap(m):
    return (enclosed(m)|enclosed(m.T).T)&(distance_transform_edt(~m)>2.)
def pick(thick,m,evidence):
    selected=np.zeros_like(m)
    for s,fg,ev,flag in zip(thick,m,evidence,selected):
        pix=np.flatnonzero(fg)
        order=np.lexsort((pix,-s.flat[pix],-ev.flat[pix].astype('i')))
        flag.flat[pix[order[:round(.2*len(pix))]]]=1
    return selected

def camera():
    src=np.array([[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]],dtype='f')
    return src,cameras(size=640)[1][0]
def project(x,gap):
    E,K=map(tensor,camera())
    uvz=(x@E[:3,:3].T+E[:3,3])@K.T
    uv=(uvz[:,:2]/uvz[:,2:]).floor().long()
    valid=(uvz[:,2]>.05)&(uv.min(1).values>=0)&(uv.max(1).values<640)
    u,v=uv.clamp(0,639).T
    return valid & (tensor(gap)[v,u]>.5)
@torch.inference_mode()
def render(gs,gap,depth):
    with np.load(gs) as f:
        x,q,s,o=[tensor(f[k]) for k in ('xyz','rotation','scale','opacity')]
    assert len(x)==16384 and o.ndim==1
    tag=project(x,gap)
    data=[];err=0.
    for E,K,d in zip(*map(tensor,cameras()),depth):
        z=x@E[2,:3]+E[2,3]
        feat=torch.stack((tag.float(),z,torch.ones_like(z)),1)
        y,a,_=rasterization(x,q,s,o,feat.contiguous(),E[None],K[None],320,320,near_plane=.05,far_plane=10.)
        y=y[0]/a[0].clamp_min(1e-8);m=a[0,...,0]>.5
        assert np.array_equal(m.cpu().numpy(),d>0)
        assert float((y[m][:,2]-1.).abs().max())<1.e-5
        err=max(err,float((y[...,1][m]-tensor(d)[m]).abs().max()))
        data.append(torch.where(m,y[...,0].clamp(0,1),0.))
    assert err<1e-5
    return torch.stack(data).cpu().numpy(),err,int(tag.sum())

def main():
    assert 'A6000' in torch.cuda.get_device_name()
    script=sha(Path(__file__))
    for split in ['dev','test']:
        for i in read(split+'.json'):
            src=Path('../inspect55/data')/i;dest=Path('data')/i
            dest.mkdir(parents=True,exist_ok=True)
            output=dest/'detection.npz';info=dest/'record.json'
            orig=read(src/'render.json')
            if info.exists() and read(info)['script']==script and sha(output)==read(info)['archive']:continue
            gs=next(f for f in (src/'gs_raw.npz',Path(os.environ['PRE'])/i/'gs_raw.npz',Path(os.environ['OLD'])/i/'gs_raw.npz') if f.exists())
            assert sha(gs)==orig['gs'] and sha(src/'signals.npz')==orig['signals']
            assert sha(src/'input.png')==orig['input']
            with Image.open(src/'input.png') as im:
                assert im.mode=='RGBA' and im.size==(640,640)
                mask=np.asarray(im.getchannel('A'))>127
            with np.load(src/'signals.npz') as f:
                depth=f['tgs'];thick=f['thick']
            gap=source_gap(mask)
            fraction,err,centers=render(gs,gap,depth)
            assert np.isfinite(fraction).all()
            fg=depth>0; evidence=fraction>.5
            combined=pick(thick,fg,evidence)
            base=pick(thick,fg,np.zeros_like(evidence))
            assert not ((evidence|combined|base)&~fg).any()
            np.savez_compressed(output,gap=gap.astype('u1'),share=fraction.astype('<f4'),evidence=evidence.astype('u1'),
                     combined=combined.astype('u1'),thick=base.astype('u1'))
            rec=dict(id=i,device=torch.cuda.get_device_name(),split=split,input=orig['input'],gs=orig['gs'],signals=orig['signals'],
                     gap_pixels=int(gap.sum()),centers=centers,evidence=int(evidence.sum()),depth_error=err,
                     script=script,archive=sha(output))
            info.write_text(json.dumps(rec,indent=2)+'\n')
            print(i,rec['gap_pixels'],centers,rec['evidence'],flush=True)
if __name__=='__main__':main()
