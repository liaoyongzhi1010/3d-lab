"""Read-only feature renders from the frozen TGS scene. No target geometry or semantic labels."""
from pathlib import Path
import hashlib,json,os
import torch
import numpy as np
from scipy.spatial import cKDTree
from pipeline import cameras
from gsplat import rasterization

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ft(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda').contiguous()
def variation(x,o):
    # 16 nearest visible-capable centers, including the query when eligible.
    xyz=x[o>=1/255].astype('float64')
    assert len(xyz)>=16
    idx=cKDTree(xyz).query(x,k=16,workers=1)[1]
    p=xyz[idx];p-=p.mean(1,keepdims=True)
    eig=np.linalg.eigvalsh(np.swapaxes(p,1,2)@p)
    return (eig[:,0]/eig.sum(1).clip(1e-15)).clip(0.,1./3)
@torch.inference_mode()
def run(i):
    src=Path(os.environ['PRE'])/i
    if not (src/'gs_raw.npz').exists():src=Path(os.environ['OLD'])/i
    primary=i in ['X082','N10','N24']
    if primary:h=json.loads((Path('../inspect53/data')/i/'source.json').read_text())
    else:
        original=json.loads((Path(os.environ['PRE'])/i/'F.json').read_text())
        h={'sha_gs':sha(src/'gs_raw.npz'),'sha_raw':original['weights']}
    assert sha(src/'gs_raw.npz')==h['sha_gs'] and sha(src/'raw.npz')==h['sha_raw']
    with np.load(src/'gs_raw.npz') as gs:
        variation3d=ft(variation(gs['xyz'],gs['opacity'].reshape(-1)))
        x,q,s,o=[ft(gs[k]) for k in ['xyz','rotation','scale','opacity']]
    assert o.ndim==1 and len(x)==16384
    V,K=map(ft,cameras())
    with np.load(src/'raw.npz') as z:
        d,a,m=ft(z['depth']),ft(z['alpha']),ft(z['mask'])>.5
    scale=s.max(1).values
    result=[];alpha_err=[];depth_err=[]
    for j in range(6):
        z=x@V[j,2,:3]+V[j,2,3]
        # Center for FP32 precision. The variance is invariant to constant translation.
        t=z-2.
        def project(features):
            sums,alpha,_=rasterization(x,q,s,o,features.contiguous(),V[j:j+1].contiguous(),K[j:j+1].contiguous(),
                   320,320,near_plane=.05,far_plane=10.)
            return sums[0]/alpha[0].clamp_min(1e-8),alpha[0,...,0]
        r,alpha=project(torch.stack((t,t*t,scale),1))
        p,alpha2=project(torch.stack((variation3d,z,torch.ones_like(z)),1))
        assert torch.equal(alpha,alpha2) and torch.equal(alpha>.5,m[j])
        assert (p[...,2][m[j]]-1).abs().max()<1.e-5
        alpha_err.append(float((alpha-a[j]).abs().max()))
        depth_err.append(float((p[...,1][m[j]]-d[j][m[j]]).abs().max()))
        assert (r[...,0]+2-p[...,1])[m[j]].abs().max()<1.e-4
        var=(r[...,1]-r[...,0].square()).clamp_min(0.)
        fields=torch.stack((r[...,2],var,p[...,0]),dim=0)
        fields[:,~m[j]]=0.
        result.append(fields)
    assert max(alpha_err)<1e-4 and max(depth_err)<1e-4
    res=torch.stack(result).cpu().numpy()
    assert np.isfinite(res).all() and res.min()>=0
    root=Path('data')/i;root.mkdir(exist_ok=True,parents=True)
    dest=root/'signals.npz'
    np.savez_compressed(dest,**{k:np.ascontiguousarray(res[:,b],dtype='<f4') for b,k in enumerate(['scale','variance','shape'])})
    rec=dict(id=i,device=torch.cuda.get_device_name(),gs_hash=h['sha_gs'],raw_hash=h['sha_raw'],script=sha(Path(__file__)),
          centers=len(x),alpha_maxdiff=alpha_err,depth_maxdiff=depth_err,sha=sha(dest))
    (root/'probe.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(i,rec['device'],max(alpha_err),max(depth_err),res.shape,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for i in ['X082','N10','N24']+list(json.loads(Path('extra.json').read_text())):run(i)
