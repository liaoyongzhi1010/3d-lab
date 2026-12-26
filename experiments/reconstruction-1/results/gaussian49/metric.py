"""One-sided depth conflicts. All views read the same unmodified depth field."""
from mv41_base import *
from real37_geometry import ft,ref_cam,cameras,raster
from pipeline import encode
import torch
from torch.nn.functional import max_pool2d
pre=Path(os.environ['PRE']);out=Path(os.environ['OUT'])
@torch.inference_mode()
def free_space(dep,m,e,k):
    # Depth array is in camera coordinates, before per-view normalisation.
    # Nearest valid surface over a 3x3 footprint handles rounding near silhouettes.
    n=dep.shape[-1]
    fg=m.flatten(1)
    near=-max_pool2d(-torch.where(m,dep,torch.full_like(dep,1.e3))[:,None],3,1,1)[:,0].flatten(1)
    v,u=torch.meshgrid(torch.arange(n,device='cuda'),torch.arange(n,device='cuda'),indexing='ij')
    uv=torch.stack((u+.5,v+.5,torch.ones_like(u)),-1).view(-1,3)
    counts=torch.zeros_like(dep)
    vals=[]
    for a in range(6):
        ray=uv[fg[a]] @ torch.linalg.inv(k[a]).T
        xyz=(ray*dep[a][m[a]][:,None]-e[a,:3,3]) @ e[a,:3,:3]
        rest=[j for j in range(6) if j!=a]
        uvz=(xyz[None] @ e[rest,:3,:3].transpose(1,2)+e[rest,:3,3][:,None,:]) @ k[rest].transpose(1,2)
        z=uvz[:,:,2]
        x,y=(uvz[:,:,:2]/z[:,:,None]).floor().long().unbind(-1)
        valid=(x>=0)&(x<n)&(y>=0)&(y<n)&(z>.05)
        obs=near[rest].gather(1,(y*n+x).clamp(0,n*n-1))
        # Background is empty, depths behind the first surface are allowed (occlusion).
        bad=valid & (z+2*z/k[0,0,0]<obs)
        counts[a][m[a]]=bad.float().sum(0)
        vals.append((bad.float().sum(1)/valid.sum(1).clamp_min(1)).mean())
    return float(torch.stack(vals).mean()),counts
