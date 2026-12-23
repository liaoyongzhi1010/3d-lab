"""Single image, paired sampling. No target images, ground truth or assessment labels."""
from depth34_prepare import F as X,sha
from suite import load_pipe,seed_all
import sys,json,time,shutil,math
import torch,numpy as np
import torch.nn.functional as nn
from PIL import Image
F=X.parent/'depth35'
D=X.parent/'tgs36'
def schedule(mode,p):
    if mode in ('F','G'):
        # Preserve more late detail, with the same time schedule for the temporal-only control.
        t=min(1.,max(0.,(p-.54)/.46))
        return .32+.28*.5*(1+math.cos(math.pi*t))
    # Spatial weights are reduced in late steps to let reference appearance re-enter.
    t=min(1.,max(0.,(p-.44)/.56))
    high,low=(.72,.13)
    return low+(high-low)*.5*(1+math.cos(math.pi*t))
def gate(mode,weights,trace):
    cache={}
    def hook(module,args,out):
        i=len(trace)
        gain=schedule(mode,i/35.)
        trace.append(gain)
        def apply(r):
            size=r.shape[-2:]
            if size not in cache:
                h,w=size
                # Pool within each camera separately, even for 12 x 8 bottleneck features.
                assert h%3==0 and w%2==0
                c=nn.interpolate(weights,size=(h//3,w//2),mode='area')
                c=c.reshape(3,2,h//3,w//2).permute(0,2,1,3).reshape(1,1,h,w)
                if mode=='G':
                    c=torch.ones_like(c)
                cache[size]=((.60+.40*c) if mode in ('F','G') else (.24+.76*c)).to(r)
            return r*cache[size]*gain
        return ([apply(r) for r in out[0]],apply(out[1]))
    return hook
@torch.inference_mode()
def run(pipe,c,arm,seed):
    d=D/c;d.mkdir(exist_ok=True,parents=True)
    source=X/c/'input.png';ref=X/c/'reference.png'
    if not (d/'input.png').exists():shutil.copyfile(source,d/'input.png')
    assert sha(d/'input.png')==sha(source)==json.loads((F/c/'tgs.json').read_text())['input_sha256']
    mode={'A':None,'B':'raw','C':'raw','D':'fit','E':'fit','F':'fit','G':'fit','H':'seat','I':'seat'}[arm]
    depth=None if not mode else (F/c/'tgs.png' if mode=='raw' else d/(mode+'.png'))
    conf=d/(mode+'-weight.png') if arm in 'CEFGI' else None
    info=dict(case=c,arm=arm,seed=seed,reference=sha(ref),source=sha(source),steps=36,condition=sha(depth) if mode else None,weight=sha(conf) if conf else None)
    name=arm+str(seed)
    dest=d/(name+'.png');log=dest.with_suffix('.json')
    if log.exists():
        prev=json.loads(log.read_text())
        assert all(prev[k]==v for k,v in info.items()) and sha(dest)==prev['rgb']
        return
    if arm=='A' and (X/c/(name+'.png')).exists():
        shutil.copyfile(X/c/(name+'.png'),dest)
        info.update(cached='depth34')
    elif arm=='B' and seed==42:
        prev=json.loads((F/c/'tgs-rgb.json').read_text())
        assert prev['ref']==sha(ref) and prev['condition']==sha(depth)
        assert prev['scale']==.5 and prev['seed']==seed and prev['steps']==36
        shutil.copyfile(F/c/'tgs-rgb.png',dest)
        assert sha(dest)==prev['rgb']
        info.update(cached='depth35',scale=.5)
    else:
        kw={};tracker=[];handle=None
        if mode:
            kw['depth_image']=Image.open(depth).convert('RGBA')
            assert kw['depth_image'].size==(640,960)
            pipe.unet.conditioning_scale=1. if conf else .5
            info['scale']=pipe.unet.conditioning_scale
        if conf:
            w=np.asarray(Image.open(conf).convert('L'),dtype='f')/255.
            if arm in 'FI':
                # Reintroduce the exterior negative space, which has well separated alpha.
                # An opaque-to-transparent transition keeps the lower reliability of mixed layers.
                with np.load(d/(mode+'.npz')) as g:
                    alpha=g['alpha']
                alpha=alpha.reshape(3,2,320,320).transpose(0,2,1,3).reshape(960,640)
                w=np.maximum(w,.88*np.clip(1.-2.*alpha,0.,1.))
                Image.fromarray(np.rint(255*w).astype('uint8')).save(d/(mode+'-protect.png'))
                info['protected']=sha(d/(mode+'-protect.png'))
            w=w.reshape(3,320,2,320).transpose(0,2,1,3).reshape(6,1,320,320)
            handle=pipe.unet.controlnet.register_forward_hook(gate('F' if arm=='I' else arm,torch.tensor(w,device='cuda'),tracker))
        seed_all(seed);start=time.monotonic()
        try:im=pipe(Image.open(ref),num_inference_steps=36,**kw).images[0]
        finally:
            if handle:handle.remove()
        assert im.size==(640,960) and (not conf or len(tracker)==36)
        info.update(seconds=time.monotonic()-start,gain=tracker)
        temp=dest.with_suffix('.part.png');im.save(temp);temp.replace(dest)
    info.update(rgb=sha(dest))
    log.write_text(json.dumps(info,indent=2))
    print(c,name,info.get('cached',round(info.get('seconds',0),2)),flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    arms,seeds=sys.argv[1:3];cases=sys.argv[3:]
    for control in [False,True]:
        which=[a for a in arms if (a!='A')==control]
        if not which:continue
        pipe=load_pipe(control)
        for seed in map(int,seeds.split(',')):
            for c in cases:
                for a in which:run(pipe,c,a,seed)
        del pipe
        torch.cuda.empty_cache()
