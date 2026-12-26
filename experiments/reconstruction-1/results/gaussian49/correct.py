"""Splat opacity correction from projected conflicts, with a source-view guard."""
from mv41_base import *
from real37_geometry import ft,ref_cam,cameras,raster,rasterization
from pipeline import encode
from metric import free_space
import torch

pre=Path(os.environ['PRE'])
out=Path(os.environ['OUT'])

def attribution(p,e,k,maps):
    # d(sum_p L_p render_p)/d(color_i) = sum_p L_p T_ip alpha_ip.
    # Dummy RGB planes are independent probes. No color or image generator is fitted.
    x,q,s,o=p
    n=maps.shape[1]
    probe=torch.zeros_like(x,requires_grad=True)
    rgb,_,_=rasterization(x,q,s,o,probe,e.contiguous(),k.contiguous(),n,n,near_plane=.05,far_plane=10.)
    return torch.autograd.grad(rgb,probe,maps.contiguous())[0].T

def iou(a,m):
    return float(((a>.5)&m).sum()/((a>.5)|m).sum().clamp_min(1))

def refine(p,se,sk,a,r,initial):
    # Minimise source soft-IoU loss with one conflict-weighted quadratic prior.
    # A conflicted splat prefers smaller opacity but the input can override this.
    x,q,s,o=p
    prior=(o-r).clamp_min(0.)
    logits=torch.logit(o.clamp(1e-6,1-1e-6)).requires_grad_()
    opt=torch.optim.Adam([logits],lr=.16)
    for step in range(32):
        opt.zero_grad(set_to_none=True)
        op=logits.sigmoid()
        _,b=raster((x,q,s,op),se,sk,640)
        loss=1.-(a*b).sum()/(a+b-a*b).sum().clamp_min(1.)
        loss=loss+.1*(op-prior).square().sum()/o.sum()
        loss.backward()
        opt.step()
    target=logits.detach().sigmoid()
    attempts=[]
    for scale in [1.,.5,.25,0.]:
        op=(o+scale*(target-o)).clamp(0.,1.).contiguous()
        _,b=raster((x,q,s,op),se,sk,640)
        quality=iou(b,a)
        attempts.append([scale,quality])
        if quality>=initial:break
    return op,scale,attempts,quality

def run(i,key):
    tic=time.perf_counter()
    src=pre/i; dest=out/i;dest.mkdir(parents=True,exist_ok=True)
    f=src if (src/'gs_raw.npz').exists() else Path(os.environ['OLD'])/i
    base=read(src/'F.json')
    assert sha(src/'input.png')==base['input'] and sha(src/'raw.png')==base['depth'] and sha(f/'raw.npz')==base['weights']
    with np.load(f/'gs_raw.npz') as gs:
        p=tuple(ft(gs[t]).contiguous() for t in ('xyz','rotation','scale','opacity'))
    x,q,s,o=p
    assert o.ndim==1
    e,k=map(ft,cameras());se,sk=ref_cam(640)
    a=ft(np.asarray(Image.open(src/'input.png').convert('RGBA'))[...,3].astype('f'))[None]>127
    _,sa=raster(p,se,sk,640)
    d,b=raster(p,e,k,320);m=b>.5
    with np.load(f/'raw.npz') as raw:
        assert (m!=(ft(raw['mask'])>.5)).float().mean()<1e-4
        assert (d[m]-ft(raw['depth'])[m]).abs().mean()<1e-4
    before,counts=free_space(d,m,e,k)
    neg=(counts>=2).float()
    bad,total,_=attribution(p,e,k,torch.stack((neg,m.float(),torch.zeros_like(d)),dim=-1))
    # The input is double resolution. Express its visible contribution in 320px units.
    good,bg,_=attribution(p,se,sk,torch.stack((a.float(),(~a).float(),torch.zeros_like(sa)),dim=-1))/4
    r=(bad/total.clamp_min(1e-6)).clamp(0,1)
    # Do not touch splats that are at least as prominent on the observed object
    # as in an average target view. Require meaningful multi-view mass.
    protect=(good>=total/6)|(total<.05)
    penalty=torch.where(protect,0.,r)
    initial=iou(sa,a)
    attempts=[]
    if key=="R":
        op,scale,attempts,quality=refine(p,se,sk,a,r,initial)
        h=(x,q,s,op)
    else:
        for scale in [.9,.45,.225,0.]:
            op=(o*(1.-scale*penalty)).contiguous()
            h=(x,q,s,op)
            _,sb=raster(h,se,sk,640)
            quality=iou(sb,a)
            attempts.append([scale,quality])
            if quality>=initial-.001:break
        assert torch.all(op<=o) and torch.equal(op[protect],o[protect])
    z,c=raster(h,e,k,320);mask=c>.5
    assert mask.any((1,2)).all()
    after,_=free_space(z,mask,e,k)
    dst=dest/(key+'_d.png')
    if torch.equal(op,o):shutil.copyfile(src/'raw.png',dst)
    else:encode(z.cpu().numpy(),mask.cpu().numpy()).save(dst)
    idx=torch.where(op!=o)[0]
    # Sparse replacement vector for exact replay in original GS order.
    np.savez_compressed(dest/(key+'_opacity.npz'),index=idx.cpu().numpy().astype('int32'),opacity=op[idx].cpu().numpy())
    dump(dest/(key+'_d.json'),dict(id=i,input=base['input'],sha=sha(dst),orig=base['depth'],field=sha(f/'gs_raw.npz'),
        patch=sha(dest/(key+'_opacity.npz')),total=len(o),affected=len(idx),protected=int(protect.sum()) if key=='O' else 0,
        strength=scale,attempts=attempts,source_before=initial,source_after=quality,
        before=before,after=after,area=int(m.sum()),lost=int((m&~mask).sum()),gained=int((~m&mask).sum()),
        opacity_loss=float((o-op).sum()/o.sum()),device=torch.cuda.get_device_name(),seconds=time.perf_counter()-tic))
    print(i,scale,len(idx),int((m&~mask).sum()),round(before,5),round(after,5),flush=True)

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    assert sys.argv[1] in ('O','R')
    for i in sys.argv[2:]:run(i,sys.argv[1])
