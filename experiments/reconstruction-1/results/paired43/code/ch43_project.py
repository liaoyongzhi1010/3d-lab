"""Build sparse splat weights from the predicted 3DGS, independent of diffusion and all targets."""
from mv41_base import *
from depth35_core import ft,cameras,rasterization
from gsplat.cuda._wrapper import rasterize_to_indices_in_range
import torch, numpy as np, time
import torch.nn.functional as F

@torch.no_grad()
def project_one(field,E,K):
    x,q,s,o=field
    # Rasterize at 4x latent resolution and integrate 16 samples per latent cell.
    size=160
    features=torch.stack([x[:,0]+.5,x[:,1]+.5,x[:,2]+.5],1)
    rendered,alpha,m=rasterization(x,q,s,o,features,E[None].contiguous(),K[None].contiguous(),
        size,size,packed=False,tile_size=16,near_plane=.05,far_plane=10.)
    mu=m['means2d'];cov=m['conics'];op=o.reshape(1,-1).contiguous()
    gid,pix,_=rasterize_to_indices_in_range(0,100000,torch.ones((1,size,size),device='cuda'),mu,
        cov,op,size,size,16,m['isect_offsets'],m['flatten_ids'])
    # Group each pixel without changing the front-to-back order provided by gsplat.
    order=torch.argsort(pix,stable=True)
    pix=pix[order].long();gid=gid[order].long()
    assert len(gid)>0 and gid.max()<len(x)
    u=pix%size;v=pix//size
    dx,dy=(mu[0,gid]-torch.stack([u+.5,v+.5],dim=1)).T
    a,b,c=cov[0,gid].T
    z=.5*(a*dx.square()+c*dy.square())+b*dx*dy
    opacity=(o[gid]*torch.exp(-z)).clamp(0,.999)
    logt=torch.log1p(-opacity.double())
    starts=torch.ones_like(pix,dtype=torch.bool);starts[1:]=pix[1:]!=pix[:-1]
    offset=starts.long().cumsum(0)-1
    prefix=logt.cumsum(0)-logt
    weight=opacity*torch.exp(prefix-prefix[starts][offset]).float()
    # Independent reconstruction of a diagnostic feature image and alpha.
    check=torch.zeros((size*size,4),device='cuda')
    check.index_add_(0,pix,torch.cat([weight[:,None]*features[gid],weight[:,None]],1))
    target=torch.cat([rendered,alpha],-1).reshape(-1,4)
    mae=(check-target).abs().mean().item()
    assert mae<.0005,('splat mismatch',mae)
    ij=torch.stack([(v//4)*40+u//4,gid])
    P=torch.sparse_coo_tensor(ij,weight/16.,(1600,len(x))).coalesce()
    return P.indices().cpu().numpy().astype('int32'),P.values().cpu().numpy(),mae

@torch.no_grad()
def make(net,c):
    tick=time.monotonic()
    d=D/c
    if (d/'links.json').exists():
        assert sha(d/'input.png')==read(d/'links.json')['input']
        return
    with np.load(d/'gs_raw.npz') as z:
        field=tuple(ft(z[k]).contiguous() for k in ('xyz','rotation','scale','opacity'))
    v,k=map(ft,cameras(size=160));m=len(field[0]);assert m>0
    rows=[];cols=[];ws=[];errors=[]
    for j in range(6):
        ij,w,err=project_one(field,v[j],k[j])
        keep=w>1.e-6
        rows.append(ij[0,keep]+1600*j);cols.append(ij[1,keep]);ws.append(w[keep]);errors.append(err)
    rows=np.concatenate(rows);cols=np.concatenate(cols);weights=np.concatenate(ws)
    with np.load(d/'raw.npz') as z:
        def pooled(name):return z[name].reshape(6,40,8,40,8).mean((2,4)).astype('f')
        conf=pooled('confidence');alpha=pooled('alpha')
    mass=np.bincount(rows,weights,minlength=9600).reshape(6,40,40)
    delta=float(np.abs(mass-alpha).mean())
    assert delta<.035,delta
    np.savez_compressed(d/'links.npz',pixel=rows,gaussian=cols,w=weights,conf=conf,alpha=alpha,n=m)
    rec=dict(input=sha(d/'input.png'),depth=sha(d/'raw.png'),links=sha(d/'links.npz'),gaussians=m,
        entries=len(rows),render_mae=errors,alpha_mae=delta,seconds=time.monotonic()-tick)
    (d/'links.json').write_text(json.dumps(rec,indent=2))
    print('PROJECT',c,len(rows),round(max(errors),7),round(delta,5),flush=True)
if __name__=='__main__':
    src=Path(os.environ['PREV'])
    for i in sys.argv[1:]:
        p=src/i
        if not (p/'gs_raw.npz').exists():p=src/i.split('s')[0]
        d=D/i;d.mkdir(parents=True,exist_ok=True)
        for key in ('input.png','source.json','reference.png','fit.json','raw.png','gs_raw.npz','raw.npz'):
            a=src/i/key
            if not a.exists():a=p/key
            if not (d/key).exists():shutil.copyfile(a,d/key)
            else:assert sha(d/key)==sha(a)
        assert sha(d/'gs_raw.npz')==read(d/'fit.json')['raw']['field_sha']
        assert sha(d/'raw.png')==read(d/'fit.json')['raw']['condition_sha']
        make(None,i)
        with np.load(d/'raw.npz') as z:
            h=z['mask']
            entry=dict(raw_sha=sha(d/'raw.npz'),source=sha(d/'input.png'),alpha_area=h.mean(),avg_conf=z['confidence'][h].mean().item())
        dump(d/'meta43.json',entry)
