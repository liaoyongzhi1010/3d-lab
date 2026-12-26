"""One reference and one TGS depth condition per arm. No target or baseline pixels in inference."""
from mv41_base import *
from suite import load_pipe,seed_all
from torch.nn.functional import avg_pool2d, interpolate
import torch

def scale_map(folder,base,delta):
    with np.load(folder/'raw.npz') as q:
        a,c,m=[torch.as_tensor(q[k],device='cuda',dtype=torch.float32)[:,None] for k in ('alpha','confidence','mask')]
    assert a.shape==c.shape==m.shape==(6,1,320,320) and ((a>.5)==m).all()
    a,c,m=[avg_pool2d(v,8,8) for v in (a,c,m)]
    rim=(m>0)&(m<1); inside=m==1
    shift=torch.where(rim,a,torch.where(inside,c-1,torch.zeros_like(m)))
    w=base+delta*shift
    assert (w[rim]>=base).all() and (w[inside]<=base).all() and (w[m==0]==base).all()
    assert torch.isfinite(w).all() and shift.abs().max()<=1.0001
    return w,dict(edge_cells=int(rim.sum()),inside_cells=int(inside.sum()),edge_mean=float(w[rim].mean()),
                   inside_mean=float(w[inside].mean()),minimum=float(w.min()),maximum=float(w.max()),mean=float(w.mean()))

def tiled(w,y,x):
    assert y%3==0 and x%2==0
    a,b=y//3,x//2
    u=interpolate(w,(a,b),mode='area')
    v=u.reshape(3,2,a,b).permute(0,2,1,3).reshape(1,1,y,x)
    assert torch.equal(v.view(3,a,2,b).permute(0,2,1,3).reshape(6,1,a,b),u)
    return v

def attach(pipe,w,log):
    cache={}
    def hook(module,args,out):
        def apply(h):
            size=tuple(h.shape[-2:])
            if size not in cache:cache[size]=tiled(w,*size).to(h)
            return h*cache[size]
        result=([apply(h) for h in out[0]],apply(out[1]))
        log.append(len(result[0])+1)
        return result
    return pipe.unet.controlnet.register_forward_hook(hook)

@torch.inference_mode()
def generate(pipe,case,key):
    d=D/case; d.mkdir(exist_ok=True,parents=True)
    src=Path(os.environ['OLD'])/case; info=read(src/'source.json')
    ref=src/'reference.png';dep=src/'raw.png';s=info['seed'];dst=d/(key+'.png')
    assert info['reference_sha']==sha(ref) and info['input_sha']==sha(src/'input.png')
    assert read(src/'fit.json')['raw']['condition_sha']==sha(dep)
    assert read(src/'meta43.json')['raw_sha']==sha(src/'raw.npz')
    assert key in ('D','F','V','Q','L','U')
    base={'D':.50,'F':.75,'V':.50,'Q':.75,'L':.25,'U':1.}[key]
    delta=.10 if key in ('D','Q') else 0.
    meta=dict(case=case,arm=key,input=info['input_sha'],reference=sha(ref),depth=sha(dep),weights=sha(src/'raw.npz'),
              seed=s,steps=36,base=base,delta=delta,device=torch.cuda.get_device_name())
    if dst.with_suffix('.json').exists():
        cached=read(dst.with_suffix('.json'))
        assert sha(dst)==cached['rgb'] and all(cached[k]==v for k,v in meta.items())
        return
    pipe.unet.conditioning_scale=base
    h=None;trace=[]
    if key in ('D','Q','V'):
        w,meta['map']=scale_map(src,base,delta)
        if key=='V':assert torch.all(w==base)
        pipe.unet.conditioning_scale=1.
        h=attach(pipe,w,trace)
        if key=='D':
            z=np.rint((w[:,0].cpu().numpy()-.4)*1275).clip(0,255).astype('uint8')
            im=Image.fromarray(z.reshape(3,2,40,40).transpose(0,2,1,3).reshape(120,80))
            im.save(d/'gate.png')
    seed_all(s)
    torch.cuda.synchronize()
    start=time.monotonic()
    try:
        im=pipe(Image.open(ref),depth_image=Image.open(dep).convert('RGBA'),num_inference_steps=36).images[0]
    finally:
        if h:h.remove()
    torch.cuda.synchronize();elapsed=time.monotonic()-start
    assert im.size==(640,960)
    if h:assert len(trace)==36 and min(trace)>1
    im.save(dst)
    dump(dst.with_suffix('.json'),dict(**meta,rgb=sha(dst),seconds=elapsed,forward_hooks=len(trace),residuals=trace[:1]))
    print('DONE',case,key,s,round(elapsed,2),flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(True)
    pipe.set_progress_bar_config(disable=True)
    for case in sys.argv[2:]:
        for key in sys.argv[1]:generate(pipe,case,key)
