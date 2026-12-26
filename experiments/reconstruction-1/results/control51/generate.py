"""Frozen control with in-trajectory on/off probes. No RGB target, labels or unconditioned output."""
from mv41_base import *
from suite import seed_all,load_pipe
from infer46 import tiled
import torch
from torch.nn.functional import avg_pool2d
pre=Path(os.environ['PRE'])
out=Path(os.environ['OUT'])
PROBES=(5,11,17,23)
CFG=4.

def cfg(out):
    x=out[0].float()
    assert x.shape==(2,4,120,80)
    return x[:1]+CFG*(x[1:]-x[:1])

def six(t):
    return t.reshape(4,3,40,2,40).permute(1,3,0,2,4).reshape(6,4,40,40)

def conditions(path):
    # Only occupancy from the frozen depth image. No TGS confidence, opacity, or GT.
    a=np.array(Image.open(path).convert('RGBA'))[...,3]
    mask=torch.as_tensor(a>127,device='cuda',dtype=torch.float32)
    mask=mask.reshape(3,320,2,320).permute(0,2,1,3).reshape(6,1,320,320)
    fg=(avg_pool2d(mask,8,8)>=.25).float()
    assert (fg.sum((2,3))>0).all()
    return fg

def measure(delta,fg):
    # Relative v-prediction response per camera. Normalizing eliminates the common
    # time-dependent scalar converting a paired v difference to an x0 difference.
    mag=six(delta).square().mean(1,keepdim=True).sqrt()
    avg=(mag*fg).sum((2,3),keepdim=True)/fg.sum((2,3),keepdim=True)
    relative=mag/avg.clamp_min(1e-6)
    risk=fg*(relative-.5).clamp(0,.8)
    assert risk.isfinite().all()
    return risk,relative

def uniform(q,m):
    b=m*q.sum((2,3),keepdim=True)/m.sum((2,3),keepdim=True)
    assert (q.mean((2,3))-b.mean((2,3))).abs().max()<1e-6
    return b

def apply_risk(kwargs,risk):
    args=dict(kwargs)
    # Keep the 10x10 and 5x5 residuals in each view unchanged.
    w={s:tiled(1-risk,3*s,2*s) for s in (40,20)}
    res=[]
    for x in args['down_block_res_samples']:
        dim=x.shape[-2]//3
        res.append(x*w[dim].to(x) if dim in w else x)
    assert [x.shape[-2]//3 for x in res]==[40]*3+[20]*3+[10]*3+[5]*3
    args['down_block_res_samples']=res
    return args

@torch.inference_mode()
def one(pipe,i,key):
    src=pre/i;d=out/i;d.mkdir(exist_ok=True,parents=True)
    weights=(src if (src/'raw.npz').exists() else Path(os.environ['OLD'])/i)/'raw.npz'
    f=read(src/'F.json');ref=src/'reference.png';dep=src/'raw.png'
    assert sha(weights)==f['weights'] and sha(dep)==f['depth']
    assert f['reference']==sha(ref) and f['input']==sha(src/'input.png')
    assert f['arm']=='F' and f['steps']==36 and (f.get('base')==.75 or f.get('amp')==[0.,0.,0.])
    dest=d/(key+'.png'); meta=dest.with_suffix('.json')
    if meta.exists():
        info=read(meta)
        assert info['rgb']==sha(dest) and info['code']==sha(Path(__file__)) and info['reference']==sha(ref)
        return
    fg=conditions(dep)
    if key=='U':
        assert read(d/'D.json')['maps']==sha(d/'maps.npz')
        with np.load(d/'maps.npz') as z:
            saved=torch.as_tensor(z['risk'],device='cuda')
            assert np.array_equal(z['fg'],fg.cpu().numpy())
    model=pipe.unet.unet
    forward=model.forward
    risks=[];effects=[];trace=[];risk=None
    def paired(*args,**kwargs):
        nonlocal risk
        step=len(trace)+1
        if step in PROBES:
            if key=='U':
                risk=uniform(saved[PROBES.index(step)],fg)
            else:
                # Reset random draws used in the noisy reference encoder. The actual
                # pass consumes exactly one draw, as in the frozen comparison.
                start=torch.cuda.get_rng_state()
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    on=forward(*args,**kwargs)
                    end=torch.cuda.get_rng_state()
                assert torch.equal(start,torch.cuda.get_rng_state())
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    off=forward(*args,**dict(kwargs,down_block_res_samples=None,mid_block_res_sample=None))
                    assert torch.equal(end,torch.cuda.get_rng_state())
                assert torch.equal(start,torch.cuda.get_rng_state())
                risk,delta=measure(cfg(on)-cfg(off),fg)
                effects.append(delta)
            risks.append(risk)
        trace.append(step)
        if risk is None or key=='Z':return forward(*args,**kwargs)
        return forward(*args,**apply_risk(kwargs,risk))
    model.forward=paired
    seed_all(f['seed']);torch.cuda.synchronize()
    tic=time.perf_counter()
    try:
        img=pipe(Image.open(ref),depth_image=Image.open(dep).convert('RGBA'),guidance_scale=CFG,num_inference_steps=36).images[0]
    finally:
        model.forward=forward
    torch.cuda.synchronize();elapsed=time.perf_counter()-tic
    assert len(trace)==36 and len(risks)==4 and img.size==(640,960)
    img.save(dest)
    if key=='Z':
        assert sha(dest)==f['rgb'],('probe neutrality failed',i,sha(dest),f['rgb'])
    if key=='D':
        np.savez_compressed(d/'maps.npz',fg=fg.cpu().numpy(),risk=torch.stack(risks).cpu().numpy(),
                            effect=torch.stack(effects).cpu().numpy())
    scales=.75*(1.-torch.stack(risks))
    avg=scales.mean((2,3,4))
    if key=='U':
        target=torch.as_tensor(read(d/'D.json')['means'],device='cuda')
        assert (avg-target).abs().max()<1.e-6
    dump(meta,dict(id=i,arm=key,seed=f['seed'],steps=len(trace),device=torch.cuda.get_device_name(),cfg=CFG,base=.75,
         input=f['input'],reference=sha(ref),depth=sha(dep),weights=sha(weights),rgb=sha(dest),probes=PROBES,
         means=avg.tolist() if key!='Z' else [[.75]*6]*4,seconds=elapsed,code=sha(Path(__file__)),
         maps=sha(d/'maps.npz') if key!='Z' else None))
    print(i,key,round(elapsed,2),round(float(avg.mean()),4),flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(True)
    pipe.unet.conditioning_scale=.75
    assert pipe.scheduler.config.prediction_type=='v_prediction'
    if 'Z' in sys.argv[1]:one(pipe,sys.argv[2],'Z')
    for i in sys.argv[2:]:
        for key in sys.argv[1].replace('Z',''):
            assert key in ('D','U')
            one(pipe,i,key)
