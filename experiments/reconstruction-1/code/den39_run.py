"""Direct single-run Gaussian consensus for the Euler ancestral step of Zero123++ v1.1.
Never read generated baselines, target views or labels to calculate a denoising update.
"""
from den39_plan import *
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

@torch.inference_mode()
def run(pipe,link,d,seed,arm='G',strength=.55,reference=None):
    reference=reference or (d/'input.png')
    index=arm+str(seed)
    f=d/(index+'.json')
    out=d/(index+'.png')
    if f.exists():
        assert sha(out)==read(f)['rgb'] and read(f)['strength']==strength
        return
    cfg=dict(case=d.name,seed=seed,arm=arm,strength=strength,scale=.5,steps=36,
        input=sha(d/'input.png'),reference=sha(reference),depth=sha(d/'raw.png'),links=sha(d/'links.npz'),test=link.test(),
        prediction=pipe.scheduler.config.prediction_type,device=torch.cuda.get_device_name())
    seed_all(seed)
    pipe.unet.conditioning_scale=.5
    prev=link.install(pipe.scheduler,strength)
    start=time.monotonic()
    try:
        im=pipe(Image.open(reference),depth_image=Image.open(d/'raw.png').convert('RGBA'),
            num_inference_steps=36).images[0]
    finally:
        pipe.scheduler.step=prev
    assert im.size==(640,960) and len(link.trace)==36
    changed=sum(q.get('modified',0)>0 for q in link.trace)
    assert changed==(25 if strength>0 else 0),changed
    tmp=out.with_suffix('.partial.png')
    im.save(tmp);tmp.replace(out)
    cfg.update(trace=link.trace,active=changed,seconds=time.monotonic()-start,rgb=sha(out))
    if not strength:
        b=d/f'B{seed}.png'
        cfg['zero_equal']=np.array_equal(np.array(Image.open(b)),np.array(im))
        assert cfg['zero_equal'],'disabled hook not identical'
    f.write_text(json.dumps(cfg,indent=2))
    print('PASS',d.name,index,changed,round(link.footprint,3),round(cfg['seconds'],2),flush=True)

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(True)
    seeds=SEEDS if len(sys.argv)==1 else [int(s) for s in sys.argv[1].split(',')]
    for seed in seeds:
        for c in CASES:
            d=D/c
            link=Exchange(d)
            if c==CASES[0] and seed==42:run(pipe,link,d,42,'Z',0.)
            run(pipe,link,d,seed)
