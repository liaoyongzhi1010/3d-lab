"""Zero123++ v1.1, fixed noise and 36 steps. Residual-only spatial and temporal control."""
from depth34_prepare import F,CASES,Image,seed_all,torch,np,json,sys,sha,time
from suite import load_pipe
import torch.nn.functional as nn
def gate_hook(weight,record,balanced):
    cache={}
    def hook(model,inputs,out):
        i=len(record)
        t=i/35.
        gain=.68 if t<=.42 else .12+.56*.5*(1+np.cos(np.pi*(t-.42)/.58))
        if balanced:
            # Sustain the low-frequency spatial constraint into the middle of sampling.
            gain=.64 if t<.6 else .32+.16*(1.+np.cos(np.pi*(t-.6)/.4))
        record.append(float(gain))
        def weighted(x):
            size=x.shape[-2:]
            if size not in cache:
                cf=nn.interpolate(weight,size=size,mode='area').to(x)
                if balanced:
                    reliability=cf[:,0:1]
                    background=1-cf[:,1:2]
                    cache[size]=.24+.76*torch.maximum(reliability,background*.74)
                else:cache[size]=.23+.77*cf
            return x*cache[size]*float(gain)
        return ([weighted(x) for x in out[0]],weighted(out[1]))
    return hook
@torch.inference_mode()
def gen(c,arm,seed):
    d=F/c;dest=d/f'{arm}{seed}.png'
    if dest.exists():return
    pipe=load_pipe(arm!='A')
    adaptive=arm in ['D','Q','E','K']
    cond={'B':'SI','C':'R','D':'R','P':'P','Q':'P','E':'R','K':'K'}.get(arm)
    kw={};weights=[];handle=None
    if arm!='A':
        kw['depth_image']=Image.open(d/(cond+'.png')).convert('RGBA')
        pipe.unet.conditioning_scale=1. if adaptive else .5
        if adaptive:
            w=np.asarray(Image.open(d/(cond+'conf.png')),dtype='f')/255
            balanced=arm=='E'
            if balanced:
                mask=np.asarray(kw['depth_image'].getchannel('A'),dtype='f')/255
                feat=np.stack([w,mask])
            else:feat=w[None]
            handle=pipe.unet.controlnet.register_forward_hook(gate_hook(torch.tensor(feat[None],device='cuda'),weights,balanced))
    seed_all(seed);tic=time.monotonic()
    try:im=pipe(Image.open(d/'reference.png'),num_inference_steps=36,**kw).images[0]
    finally:
        if handle:handle.remove()
    assert im.size==(640,960) and (not adaptive or len(weights)==36),len(weights)
    tmp=dest.with_suffix('.partial.png');im.save(tmp)
    record=dict(seed=seed,case=c,arm=arm,steps=36,weights=weights,seconds=time.monotonic()-tic,
                condition=sha(d/(cond+'.png')) if cond else None,input=sha(d/'input.png'),sha256=sha(tmp))
    dest.with_suffix('.json').write_text(json.dumps(record,indent=2))
    tmp.replace(dest)
    print('DONE',c,arm,seed,round(record['seconds'],1),len(weights),flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in sys.argv[3:] or CASES:
        for a in sys.argv[1]:gen(c,a,int(sys.argv[2]))
