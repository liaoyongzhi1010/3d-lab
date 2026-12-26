"""Two matched-mean residual controls. No extra candidates, GT or network updates."""
from mv41_base import *
from infer46 import tiled
from suite import load_pipe,seed_all
import torch
pre=Path(os.environ['PRE']);out=Path(os.environ['OUT'])

@torch.inference_mode()
def run(pipe,i,key):
    src=pre/i;d=out/i
    base=read(src/'F.json');risk=read(d/'risk.json')
    ref=src/'reference.png';dep=src/'raw.png'
    assert base['reference']==sha(ref) and base['depth']==sha(dep)==risk['depth']
    assert sha(d/'risk.npz')==risk['risk'] and base['input']==sha(src/'input.png')
    with np.load(d/'risk.npz') as z:w=torch.as_tensor(z[key],device='cuda')
    trace=[];cache={}
    def hook(module,args,res):
        def apply(t):
            h,b=t.shape[-2:]
            if h//3<20:return t
            if (h,b) not in cache:cache[h,b]=tiled(w/.75,h,b).to(t)
            return t*cache[h,b]
        trace.append([x.shape[-2]//3 for x in [*res[0],res[1]]])
        return [apply(t) for t in res[0]],apply(res[1])
    seed_all(base['seed'])
    handle=pipe.unet.controlnet.register_forward_hook(hook)
    try:
        pic=pipe(Image.open(ref),depth_image=Image.open(dep).convert('RGBA'),num_inference_steps=36).images[0]
    finally:handle.remove()
    assert len(trace)==36 and all(len(t)==13 and t==trace[0] for t in trace)
    assert sorted(cache)==[(60,40),(120,80)]
    dst=d/(key+'.png')
    pic.save(dst)
    dump(dst.with_suffix('.json'),dict(arm=key,input=base['input'],seed=base['seed'],depth=sha(dep),risk=risk['risk'],steps=36,
        reference=sha(ref),rgb=sha(dst),scales=trace[0],base=.75,device=torch.cuda.get_device_name()))
    print(i,key,trace[0],flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(True);pipe.unet.conditioning_scale=.75
    for i in sys.argv[1:]:
        for key in 'GU':run(pipe,i,key)
