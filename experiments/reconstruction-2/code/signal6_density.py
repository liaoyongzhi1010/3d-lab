"""Small-budget gradient-guided density control with persistent Adam state."""
import torch
from axis5_probe import quaternion_to_matrix

class Stats:
    def __init__(self,pc):
        self.grad,self.seen,self.radius=pc['xyz'].new_zeros((3,len(pc['xyz'])))
    @torch.no_grad()
    def add(self,view):
        valid=view['visibility_filter']
        g=view['viewspace_points'].grad[:,:2].norm(dim=-1)
        assert torch.isfinite(g).all()
        self.grad+=g*valid
        self.seen+=valid
        torch.maximum(self.radius,view['radii'].float(),out=self.radius)
    @torch.no_grad()
    def update(self,pc,anchor,opt,step):
        avg=self.grad/self.seen.clamp_min(1)
        alpha=pc['opacity'].sigmoid().flatten()
        ok=self.seen>=4
        prune=ok&(alpha<.005)
        ids=torch.where(ok&~prune&(avg>=.0002))[0]
        n_candidates=len(ids)
        if len(ids)>4096:ids=ids[avg[ids].topk(4096).indices]
        split=self.radius[ids]>=7
        keep=~prune
        keep[ids]=False
        keep=torch.where(keep)[0]
        idx=torch.cat([keep,ids,ids])
        n=len(ids)
        shift=torch.zeros_like(pc['xyz'][ids])
        scale=pc['scaling'][ids].exp()
        if n:
            q=torch.arange(n,device=ids.device)
            ax=scale.argmax(1)
            vec=quaternion_to_matrix(pc['rotation'][ids])[q,:,ax]
            shift[split]=(vec*scale[q,ax,None]*.45)[split]
            scale[q[split],ax[split]]*=.625
        delta=torch.cat([shift,-shift])
        for (k,t),pg in zip(list(pc.items()),opt.param_groups):
            assert pg['params'][0] is t
            value=t[idx].clone()
            if n:
                if k=='xyz':value[len(keep):]+=delta
                if k=='scaling':value[len(keep):]=torch.cat([scale,scale]).log()
                if k=='opacity':
                    a=1-(1-alpha[ids]).sqrt()
                    value[len(keep):,0]=torch.logit(torch.cat([a,a]),eps=1e-6)
            state=opt.state.pop(t)
            for sk in ['exp_avg','exp_avg_sq']:
                b=state[sk][idx].clone()
                b[len(keep):]=0
                state[sk]=b
            v=value.requires_grad_(True)
            pc[k]=pg['params'][0]=v
            opt.state[v]=state
        origin=anchor[idx].clone()
        origin[len(keep):]=pc['xyz'][len(keep):]
        event=dict(step=step,before=len(anchor),after=len(idx),pruned=int(prune.sum()),
                   split=int(split.sum()),cloned=int((~split).sum()),eligible=n_candidates,max_grad=avg.max().item())
        assert len(idx)==len(anchor)+n-int(prune.sum())
        self.__init__(pc)
        return origin,event
