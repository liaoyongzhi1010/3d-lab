"""Direct single-run Gaussian consensus for the Euler ancestral step of Zero123++ v1.1.
Never read generated baselines, target views or labels to calculate a denoising update.
"""
from mv41_base import *
from suite import load_pipe, seed_all
import torch, numpy as np, time, math, inspect
from functools import wraps

def unpack(x):
    assert tuple(x.shape)==(1,4,120,80)
    return x.reshape(4,3,40,2,40).permute(1,3,2,4,0).reshape(9600,4)
def pack(u):
    return u.reshape(3,2,40,40,4).permute(4,0,2,1,3).reshape(1,4,120,80)

def csr(row,col,value,n,m):
    order=torch.argsort(row*m+col)
    ptr=torch.cat([row.new_zeros(1),row.bincount(minlength=n).cumsum(0)])
    return torch.sparse_csr_tensor(ptr,col[order],value[order],size=(n,m),device=row.device)

class Exchange:
    """Rows of P integrate front-to-back splats into 40x40 cells per view.
    Each target receives contributions only from the other five views.
    """
    def __init__(self,d):
        rec=read(d/'links.json')
        assert rec['input']==sha(d/'input.png') and rec['depth']==sha(d/'raw.png')
        assert rec['links']==sha(d/'links.npz')
        with np.load(d/'links.npz') as z:
            n=self.n=int(z['n'])
            ix,ig=[torch.as_tensor(z[k],device='cuda',dtype=torch.long) for k in ('pixel','gaussian')]
            w,conf,alpha=[torch.as_tensor(z[k],device='cuda',dtype=torch.float32).flatten() for k in ('w','conf','alpha')]
        g=ix.div(1600,rounding_mode='floor')*n+ig
        # Aggregate a view's features on Gaussian IDs. Don't give a large projected
        # splat unlimited influence. Ignore almost transparent and mixed pixels.
        trust=(conf/alpha.clamp_min(.08)).clamp(0,1).sqrt()*alpha.clamp(0,1)
        weight=w*trust[ix]
        norm=torch.zeros(n*6,device='cuda').index_add_(0,g,weight)
        self.lift=csr(g,ix,weight/norm[g].clamp_min(1.e-9),6*n,9600)
        views=(norm/(norm+.025)).view(6,n,1)
        self.views=views
        self.other=views.sum(0,keepdim=True)-views
        reliable=(self.other/.65).clamp(0,1).flatten()
        self.back=csr(ix,g,w*reliable[g]*trust[ix],9600,6*n)
        self.trace=[]
        self.cover=torch.sparse.mm(self.back,torch.ones(6*n,1,device='cuda'))
        self.footprint=float((self.cover>.025).float().mean())
        assert self.footprint>0
    def update(self,u):
        own=torch.sparse.mm(self.lift,u).view(6,self.n,4)
        weighted=own*self.views
        peers=(weighted.sum(0,keepdim=True)-weighted)/self.other.clamp_min(1.e-6)
        # Change in the same Gaussian's latent, not the raw pixel difference.
        # Subtracting the local lift avoids blurring within a single image.
        delta=peers-own
        delta=delta*torch.clamp(.58/delta.square().mean(-1,keepdim=True).clamp_min(1.e-10).sqrt(),max=1.)
        return torch.sparse.mm(self.back,delta.reshape(-1,4))
    def test(self):
        a=torch.arange(38400,device='cuda').reshape(1,4,120,80)
        assert torch.equal(pack(unpack(a)),a)
        constant=torch.full((9600,4),.5,device='cuda')
        residual=self.update(constant)
        assert residual.abs().max()<1.e-4,float(residual.abs().max())
        # Perturb one view only. At least one other view must respond.
        u=torch.zeros_like(constant);u[:1600,:]=.5
        moved=self.update(u)[1600:].abs().max().item()
        assert moved>1.e-6
        return dict(constant_max=float(residual.abs().max()),peer_signal=moved,footprint=self.footprint)
    def install(self,scheduler,strength):
        original=scheduler.step
        self.trace=[]
        @wraps(original)
        def step(model_output,timestep,sample,*args,**kwargs):
            j=len(self.trace)
            assert torch.isclose(timestep.cpu().float(),scheduler.timesteps[j].cpu().float(),atol=.01)
            sigma=float(scheduler.sigmas[j])
            if scheduler.config.prediction_type=='v_prediction':
                skip=1./(sigma*sigma+1.)
                coef=-sigma*math.sqrt(skip)
            elif scheduler.config.prediction_type=='epsilon':
                skip=1.
                coef=-sigma
            else:raise ValueError(scheduler.config.prediction_type)
            # Smooth mid-trajectory window. No exchange during final texture refinement.
            phase=(j-2)/26.
            gain=strength*math.sin(math.pi*phase)**2 if 0.<phase<1. else 0.
            trace=dict(index=j,sigma=sigma,gain=gain)
            if gain>0:
                clean=sample.float()*skip+model_output.float()*coef
                correction=self.update(unpack(clean))*gain
                corrected=(model_output.float()+pack(correction)/coef).to(model_output.dtype)
                trace.update(rms=float(correction.square().mean().sqrt()),max_change=float(correction.abs().max()),
                             modified=int((corrected!=model_output).sum()))
                model_output=corrected
            self.trace.append(trace)
            return original(model_output,timestep,sample,*args,**kwargs)
        scheduler.step=step
        return original



class LocalExchange(Exchange):
    """Trust only other views with close viewing directions and similar local evidence."""
    def __init__(self,d):
        super().__init__(d)
        # Approximate dot products of six unit viewing directions with slight angular tolerance.
        from pipeline import ANGLES
        az,e=torch.deg2rad(torch.tensor(ANGLES,device='cuda',dtype=torch.float32)).T
        v=torch.stack([e.cos()*az.cos(),e.cos()*az.sin(),e.sin()],dim=1)
        self.angular=((v@v.T+.40)/.8).clamp(0,1).fill_diagonal_(0)
    def update(self,u):
        own=torch.sparse.mm(self.lift,u).view(6,self.n,4)
        # Robust kernels discourage opposite-side and semantically distant contributions.
        delta=own[None,:,:,:]-own[:,None,:,:]
        err=delta.square().mean(-1,keepdim=True)
        weight=self.angular[:,:,None,None]*self.views[None,:,:,:]/(1+err/.36)
        mass=weight.sum(1)
        step=(delta*weight).sum(1)/mass.clamp_min(.35)
        clip=.40/step.square().mean(-1,keepdim=True).clamp_min(1.e-9).sqrt()
        return torch.sparse.mm(self.back,(step*clip.clamp(max=1)).reshape(-1,4))

def supported(d,trace):
    from torch.nn.functional import interpolate,max_pool2d,avg_pool2d
    with np.load(d/'raw.npz') as q:
        a=torch.tensor(q['alpha'],device='cuda',dtype=torch.float32)[:,None]
        c=torch.tensor(q['confidence'],device='cuda',dtype=torch.float32)[:,None]
    # Extend confident support slightly across the silhouette, skip empty space.
    w=avg_pool2d(max_pool2d(c.clamp(0,1),7,1,3),5,1,2)
    maps={}
    def hook(module,args,out):
        j=len(trace); gain=.18*max(0,math.cos(math.pi*j/46.))**2
        trace.append(gain)
        def boost(x):
            a,b=x.shape[-2:]
            assert a%3==0 and b%2==0
            if (a,b) not in maps:
                z=interpolate(w,size=(a//3,b//2),mode='area')
                maps[a,b]=z.reshape(3,2,a//3,b//2).permute(0,2,1,3).reshape(1,1,a,b).to(x)
            return x*(1+gain*maps[a,b])
        return [boost(x) for x in out[0]],boost(out[1])
    return hook
@torch.inference_mode()
def run(pipe,c,m):
    d=D/c; info=read(d/'source.json'); s=info['seed']
    dst=d/(m+'.png'); dep=d/'raw.png'; ref=d/'reference.png'
    assert sha(dep)==read(d/'fit.json')['raw']['condition_sha']
    assert sha(ref)==info['reference_sha'] and sha(d/'input.png')==info['input_sha']
    if dst.with_suffix('.json').is_file():
        a=read(dst.with_suffix('.json'))
        assert a['rgb']==sha(dst) and s==a['seed'] and a['depth']==sha(dep)
        return
    pipe.unet.conditioning_scale=.50
    meta=dict(case=c,arm=m,input=info['input_sha'],depth=sha(dep),reference=sha(ref),seed=s,steps=36,device=torch.cuda.get_device_name())
    prev=None;link=None;h=None
    if m=='D':
        link=Exchange(d);meta.update(test=link.test(),links=sha(d/'links.npz'),strength=.55,scale=.50)
        prev=link.install(pipe.scheduler,.55)
    elif m in ('G','R'):
        meta.update(scale=.50,schedule=[],weights=sha(d/'raw.npz'))
        h=pipe.unet.controlnet.register_forward_hook(supported(d,meta['schedule']))
        if m=='G':
            link=LocalExchange(d);meta.update(test=link.test(),links=sha(d/'links.npz'),strength=.48)
            prev=link.install(pipe.scheduler,.48)
    else:
        raise ValueError(m)
    seed_all(s)
    tic=time.monotonic()
    try:
        im=pipe(Image.open(ref),depth_image=Image.open(dep).convert('RGBA'),num_inference_steps=36).images[0]
    finally:
        if prev:pipe.scheduler.step=prev
        if h:h.remove()
    assert im.size==(640,960)
    if link is not None:
        assert len(link.trace)==36 and sum(t.get('modified',0)>0 for t in link.trace)>0
        meta['exchange']=link.trace
    if h is not None:assert len(meta['schedule'])==36
    im.save(dst)
    dump(dst.with_suffix('.json'),dict(**meta,rgb=sha(dst),seconds=time.monotonic()-tic))
    print('DONE',c,m,s,round(time.monotonic()-tic,1),flush=True)

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(True)
    for i in sys.argv[2:]:
        for m in sys.argv[1]:run(pipe,i,m)
