"""A second, pre-set single trajectory ablation: transfer local foreground contrast.
G exchanges vectors. K exchanges their distances to per-view background, keeping local direction.
K never reads G, selector outputs or evaluation images.
"""
from den39_run import Exchange,run,torch,load_pipe,CASES,SEEDS,D

class Contrast(Exchange):
    def update(self,u):
        z=u.reshape(6,40,40,4)
        # Generated backgrounds in Zero123++ are homogeneous. Robust estimate per view.
        border=torch.cat([z[:,1],z[:,-2],z[:,:,1],z[:,:,-2]],1)
        bg=border.median(1).values[:,None,:]
        y=(z.reshape(6,-1,4)-bg).reshape(-1,4)
        own=torch.sparse.mm(self.lift,y).reshape(6,self.n,4)
        mag=own.square().mean(2,keepdim=True).sqrt()
        weighted=mag*self.views
        peers=(weighted.sum(0,keepdim=True)-weighted)/self.other.clamp_min(1.e-6)
        gap=peers-mag
        # Ignore small disagreements. Use the current view's feature direction wherever
        # it exists, with a small peer vector only for nearly absent observations.
        pull=gap.sign()*(gap.abs()-.075).clamp(0.,.65)
        own_dir=own/mag.clamp_min(.12)
        v=own*self.views
        peer_vec=(v.sum(0,keepdim=True)-v)/self.other.clamp_min(1.e-6)
        rescue=(1-mag/.30).clamp(0,1)
        direction=(1-rescue)*own_dir+rescue*peer_vec/peers.clamp_min(.12)
        residual=torch.sparse.mm(self.back,(direction*pull).reshape(-1,4))
        return residual/self.cover.clamp_min(.30)

    def test(self):
        # Constant full-image perturbations are intentionally removed with the background.
        residual=self.update(torch.full((9600,4),.5,device='cuda'))
        assert float(residual.abs().max())<1.e-4
        u=torch.zeros((6,40,40,4),device='cuda')
        u[0,3:-3,3:-3]=.75
        moved=float(self.update(u.reshape(-1,4))[1600:].abs().max())
        assert moved>1.e-6
        return dict(constant_max=float(residual.abs().max()),peer_signal=moved,footprint=self.footprint)

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(True)
    for seed in SEEDS:
        for c in CASES:
            d=D/c
            run(pipe,Contrast(d),d,seed,'K',.80)
