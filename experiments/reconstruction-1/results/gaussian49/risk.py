"""Tie all six guidance maps by re-rendering the same per-splat conflict score."""
from correct import *
import torch.nn.functional as fn

def risk(i):
    src=pre/i;dest=out/i;dest.mkdir(parents=True,exist_ok=True)
    f=src if (src/'gs_raw.npz').exists() else Path(os.environ['OLD'])/i
    with np.load(f/'gs_raw.npz') as gs:
        p=tuple(ft(gs[t]).contiguous() for t in ('xyz','rotation','scale','opacity'))
    e,k=map(ft,cameras())
    d,a=raster(p,e,k,320);m=a>.5
    _,cnt=free_space(d,m,e,k)
    bad,total,_=attribution(p,e,k,torch.stack(((cnt>=2).float(),m.float(),torch.zeros_like(d)),dim=-1))
    r=(bad/total.clamp_min(1e-6)).clamp(0,1)
    col=r[:,None].repeat(1,3)
    rgb,alpha,_=rasterization(*p,col,e,k,320,320,near_plane=.05,far_plane=10.)
    # Same mean gate on the same spatial support for the uniform control.
    w=(rgb[...,0]/alpha[...,0].clamp_min(1e-6)*m)[:,None]
    u=fn.max_pool2d(w,8,8)
    gate=.75*(1.-(u*2).clamp(0,1))
    mask=fn.max_pool2d(m[:,None].float(),8,8)
    matched=.75-(.75-gate).sum((2,3),keepdim=True)/mask.sum((2,3),keepdim=True)*mask
    assert (gate.mean((2,3))-matched.mean((2,3))).abs().max()<1e-6
    np.savez_compressed(dest/'risk.npz',G=gate.cpu().numpy(),U=matched.cpu().numpy())
    dump(dest/'risk.json',dict(id=i,field=sha(f/'gs_raw.npz'),depth=sha(src/'raw.png'),risk=sha(dest/'risk.npz'),means=gate.mean((1,2,3)).tolist()))
    print(i,float(gate.mean()),flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for i in sys.argv[1:]:risk(i)
