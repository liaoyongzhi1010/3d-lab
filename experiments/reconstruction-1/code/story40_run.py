"""Paired cohort. All 12 objects at one seed, two prior failures at two additional seeds.
No targets read during generation. Each branch runs one joint six-view trajectory.
"""
from den39_plan import LAB,read,sha
from suite import ROOT,DATA,load_pipe,seed_all
from pathlib import Path
import numpy as np,torch,shutil,sys,json,time
from PIL import Image
F=ROOT/'report/story40'
CASES=['W'+str(i) for i in [116,118,117,119,120,121,122,123,112,113,114,115]]
PAIRS=[(c,42) for c in CASES]+[(c,s) for s in [123,2026] for c in CASES[:2]]
OLD=ROOT/'report/den39-cases'
def copy(p,dst):
    if not dst.exists():shutil.copyfile(p,dst)
    assert sha(p)==sha(dst)
def write(p,info):
    tmp=p.with_suffix('.temp')
    tmp.write_text(json.dumps(info,indent=2))
    tmp.replace(p)
def prepare():
    from real37_geometry import predict,model_tgs,project,ft
    import den39_project as link
    link.D=F
    net=model_tgs()
    for c in CASES:
        d=F/c; d.mkdir(parents=True,exist_ok=True)
        obj=ROOT/'visible31'/c[1:]
        copy(DATA/'visible31'/c[1:]/'input.png',d/'input.png')
        copy(obj/'reference.png',d/'reference.png')
        im=Image.open(d/'input.png').convert('RGBA')
        fg=im.crop(im.getchannel('A').getbbox())
        n=round(max(fg.size)/.65);ref=Image.new('RGBA',(n,n))
        ref.paste(fg,((n-fg.width)//2,(n-fg.height)//2))
        assert np.array_equal(np.asarray(ref),np.asarray(Image.open(d/'reference.png')))
        if (OLD/c/'links.json').exists():
            for f in ['raw.png','raw.npz','links.json','links.npz','B42.json','B42.png','G42.json','G42.png']:
                copy(OLD/c/f,d/f)
            for f in ['input.png','reference.png']:assert sha(OLD/c/f)==sha(d/f)
        else:
            if not (d/'raw.png').exists():
                g=predict(net,im)
                project(d,'raw',g,ft(np.asarray(im.getchannel('A'),dtype='f')/255))
            link.make(net,c)
        src=obj/'A/42/views.png'
        if src.exists():
            copy(src,d/'A42.png')
            write(d/'A42.json',dict(arm='A',seed=42,steps=36,input=sha(d/'input.png'),reference=sha(d/'reference.png'),rgb=sha(src)))
        print('READY',c,n,src.exists(),flush=True)
@torch.inference_mode()
def generate(arms):
    from den39_run import Exchange,run
    control=arms!='A'
    assert control==('A' not in arms)
    pipe=load_pipe(control)
    for c,s in PAIRS:
        d=F/c
        for a in arms:
            label=a+str(s)
            dst=d/(label+'.png');meta=d/(label+'.json')
            ref=d/'reference.png'
            if meta.exists():
                m=read(meta)
                assert sha(dst)==m['rgb'] and m['seed']==s and sha(ref)==m['reference']
                continue
            if a=='G':
                run(pipe,Exchange(d),d,s,reference=ref)
                continue
            args={};hook=None;trace=[]
            cfg=dict(arm=a,seed=s,steps=36,reference=sha(ref),input=sha(d/'input.png'),device=torch.cuda.get_device_name())
            if control:
                dep=d/('raw.png' if a=='B' else 'cal.png')
                pipe.unet.conditioning_scale=.5
                cfg.update(depth=sha(dep),scale=.5)
                args['depth_image']=Image.open(dep).convert('RGBA')
                if a=='D':
                    from real37_generate import hook as adapt
                    with np.load(d/'cal.npz') as z:w=torch.tensor(z['weight'],device='cuda')[:,None]
                    pipe.unet.conditioning_scale=1.
                    hook=pipe.unet.controlnet.register_forward_hook(adapt(w,trace))
                    cfg.update(scale=1.,schedule='real37')
            seed_all(s);t=time.monotonic()
            try:im=pipe(Image.open(ref),num_inference_steps=36,**args).images[0]
            finally:
                if hook:hook.remove()
            assert im.size==(640,960) and (not hook or len(trace)==36)
            im.save(dst);cfg.update(rgb=sha(dst),duration=time.monotonic()-t,trace=trace)
            write(meta,cfg)
            print('GEN',c,label,round(cfg['duration'],2),flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    if sys.argv[1]=='prepare':prepare()
    else:generate(sys.argv[1])
