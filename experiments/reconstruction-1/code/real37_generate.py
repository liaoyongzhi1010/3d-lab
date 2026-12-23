"""Identical RGB reference and seed across arms. Only the depth and its residual strengths change."""
from suite import load_pipe,seed_all,LAB
import json,time,sys,hashlib,math
import numpy as np,torch
from PIL import Image
import torch.nn.functional as fn
D=LAB/'results/pilot-v1/report/real37'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hook(w,trace,floor=.34):
    cache={}
    def go(model,args,out):
        q=max(0,(len(trace)/35.-.48)/.52)
        gain=.22+.22*(1+math.cos(math.pi*q))
        trace.append(gain)
        def weight(r):
            h,b=r.shape[-2:]
            if (h,b) not in cache:
                assert h%3==0 and b%2==0
                pm=fn.interpolate(w,size=(h//3,b//2),mode='area')
                m=pm.reshape(3,2,h//3,b//2).permute(0,2,1,3).reshape(1,1,h,b)
                cache[h,b]=(floor+(1-floor)*m).to(r)
            return r*cache[h,b]*gain
        return [weight(t) for t in out[0]],weight(out[1])
    return go
@torch.inference_mode()
def run(pipe,c,arm,seed):
    d=D/c;ref=d/'input.png';key=arm+str(seed)
    out=d/(key+'.png');meta=d/(key+'.json')
    kind={'A':None,'B':'raw','C':'opt','D':'opt','E':'raw','F':'opt'}[arm]
    cfg=dict(case=c,seed=seed,arm=arm,steps=36,reference=sha(ref),depth=sha(d/(kind+'.png')) if kind else None)
    assert cfg['reference']==json.loads((d/'source.json').read_text())['sha_input']
    if meta.exists():
        old=json.loads(meta.read_text())
        assert old['rgb']==sha(out) and all(old[k]==v for k,v in cfg.items())
        return
    args={};handle=None;trace=[]
    if kind:
        args['depth_image']=Image.open(d/(kind+'.png')).convert('RGBA')
        pipe.unet.conditioning_scale=1. if arm in 'DEF' else .5
        cfg['scale']=pipe.unet.conditioning_scale
    if arm in 'DEF':
        f=d/'stable-weight.png' if arm=='F' else d/(kind+'-weight.png');cfg['weight']=sha(f)
        w=np.array(Image.open(f),dtype='f')/255
        w=w.reshape(3,320,2,320).transpose(0,2,1,3).reshape(6,1,320,320)
        handle=pipe.unet.controlnet.register_forward_hook(hook(torch.tensor(w,device='cuda'),trace,.06 if arm=='F' else .34))
    seed_all(seed);start=time.monotonic()
    try:im=pipe(Image.open(ref),num_inference_steps=36,**args).images[0]
    finally:
        if handle:handle.remove()
    assert im.size==(640,960) and (not handle or len(trace)==36)
    tmp=out.with_suffix('.partial.png');im.save(tmp);tmp.replace(out)
    cfg.update(rgb=sha(out),gain=trace,seconds=time.monotonic()-start)
    meta.write_text(json.dumps(cfg,indent=2))
    print('DONE',c,key,round(cfg['seconds'],2),flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    arms=sys.argv[1];assert arms=='A' or 'A' not in arms
    pipe=load_pipe(arms!='A')
    for seed in map(int,sys.argv[2].split(',')):
        for obj in sys.argv[3:]:
            for arm in arms:run(pipe,obj,arm,seed)
