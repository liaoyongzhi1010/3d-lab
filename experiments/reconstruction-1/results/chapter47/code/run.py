"""Matched schedule test. Model inputs are the source crop, frozen TGS depth, and projected confidence only."""
from mv41_base import *
from suite import load_pipe,seed_all
from torch.nn.functional import avg_pool2d
import torch
from infer46 import tiled

def generate(pipe,c,key,archived=None):
    d=D/c
    d.mkdir(exist_ok=True)
    src=d if c in os.environ['ADD47'].split() else Path(os.environ['OLD'])/c
    r=read(src/'source.json')
    ref=src/'reference.png'
    depth=src/'raw.png'
    assert sha(ref)==r['reference_sha'] and sha(src/'input.png')==r['input_sha']
    assert key in ['P','T','F','Z']
    cache={};trace=[]
    if archived is None:
        with np.load(src/'raw.npz') as z:
            a=torch.tensor(z['confidence'],device='cuda',dtype=torch.float32)[:,None]
        assert a.shape==(6,1,320,320) and a.isfinite().all() and a.min()>=0 and a.max()<=1.001
        a=avg_pool2d(a.clamp(0,1),8,8)
        origin=sha(src/'raw.npz')
    else:
        data=read(archived)
        a=torch.tensor(data['values'],device='cuda',dtype=torch.float32).reshape(6,1,40,40)
        origin=data['origin']
    amp=.125*(1+a-a.mean((2,3),keepdim=True)) if key=='P' else torch.full_like(a,.125 if key=='T' else 0.)
    assert amp.min()>=0 and amp.max()<=.25 and torch.allclose(amp.mean((2,3)),torch.full((6,1),.125 if key in 'PT' else 0.,device='cuda'),atol=1e-6)
    assert torch.allclose((.75+amp)+(.75-amp),torch.full_like(amp,1.5))
    stats=dict(id=c,arm=key,seed=int(r['seed']),steps=36,depth=sha(depth),reference=sha(ref),input=r['input_sha'],
               weights=origin,device=torch.cuda.get_device_name(),amp=[float(amp.min()),float(amp.mean()),float(amp.max())])
    if (d/(key+'.json')).exists():
        prev=read(d/(key+'.json'))
        assert all(stats[k]==prev[k] for k in stats) and prev['rgb']==sha(d/(key+'.png'))
        return
    if key=='P':
        a8=(a*255).round().byte().cpu().numpy().reshape(3,2,40,40).transpose(0,2,1,3).reshape(120,80)
        Image.fromarray(a8).save(d/'confidence.png')
    def hook(module,args,out):
        early=len(trace)<18
        def apply_residual(x):
            h,w=x.shape[-2:]
            idx=early,h,w
            if idx not in cache:
                cache[idx]=tiled(.75+amp if early else .75-amp,h,w).to(x)
            return x*cache[idx]
        res=[apply_residual(x) for x in out[0]],apply_residual(out[1])
        trace.append(len(res[0])+1)
        return res
    pipe.unet.conditioning_scale=.75 if key=='F' else 1.
    handle=None if key=='F' else pipe.unet.controlnet.register_forward_hook(hook)
    seed_all(int(r['seed']))
    torch.cuda.synchronize()
    start=time.monotonic()
    try:
        with torch.inference_mode():
            im=pipe(Image.open(ref),depth_image=Image.open(depth).convert('RGBA'),num_inference_steps=36).images[0]
    finally:
        if handle:handle.remove()
    torch.cuda.synchronize()
    assert im.size==(640,960)
    if key!='F':assert trace==[13]*36,trace
    dest=d/(key+'.png')
    im.save(dest)
    dump(dest.with_suffix('.json'),dict(**stats,rgb=sha(dest),seconds=time.monotonic()-start,trace=trace))
    if key=='Z':assert sha(dest)==sha(Path(os.environ['HIST'])/c/'F.png')
    print('DONE',c,key,round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(True)
    pipe.set_progress_bar_config(disable=True)
    for c in sys.argv[1:]:
        for key in ('FTP' if c in os.environ['ADD47'].split() else 'ZTP' if c=='H05' else 'TP'):
            generate(pipe,c,key)
