"""Condition substitution only. F=archived TGS, SI & TR use distinct frozen front ends.
All branches share the reference, 6 target cameras, seed, scheduler, and strength.
"""
from pathlib import Path
import hashlib,json,os,time,sys
import torch,numpy as np
from PIL import Image
from warm import preload
from suite import seed_all
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def tags():
    for r in read('plan.json'):
        yield r['id'],r['seed'],r
def fn(i,a):
    return Path('../inspect65/bases')/i/'raw.png' if a=='F' else Path('prior')/i/({'SI':'si','TR':'tre','FL':'flat'}[a]+'.png')
def run(pipe,i,n,r,a):
    f=Path('../inspect65/runs')/f'{i}-{n}'/'F.png'
    ref=Path('../inspect65/bases')/i/'reference.png'
    assert sha(f)==r['F'][1] and sha(ref)==r['reference'] and sha(fn(i,'F'))==r['depth']
    p=fn(i,a);d=Path('runs')/f'{i}-{n}-{a}';d.mkdir(exist_ok=True,parents=True)
    if a=='FL':
        z=np.array(Image.open(fn(i,'F')).convert('RGBA'))
        for y in (0,320,640):
            for x in (0,320):
                tile=z[y:y+320,x:x+320];fg=tile[:,:,3]>0
                tile[fg,:3]=round(tile[fg,0].mean())
        Image.fromarray(z).save(p)
    if a in ('SI','TR'):assert read(p.with_suffix('.json'))['input_sha256']==sha(ref.with_name('input.png'))
    if (d/'meta.json').exists():
        m=read(d/'meta.json');assert sha(p)==m['depth'] and sha(d/'rgb.png')==m['rgb'];return
    im=Image.open(ref);cond=Image.open(p).convert('RGBA')
    assert cond.size==(640,960)
    pipe.unet.conditioning_scale=.75;seed_all(n)
    tic=time.monotonic()
    with torch.inference_mode():
        x=pipe(im,depth_image=cond,num_inference_steps=36,guidance_scale=4.).images[0]
    x.save(d/'rgb.png')
    meta=dict(id=i,seed=n,arm=a,reference=sha(ref),depth=sha(p),tgs_depth=r['depth'],strength=.75,cfg=4,steps=36,device=torch.cuda.get_device_name(),rgb=sha(d/'rgb.png'),script=sha(__file__),seconds=round(time.monotonic()-tic,3))
    if a=='F':
        assert np.array_equal(np.array(x),np.array(Image.open(f)))
        meta['replay']=True
    tmp=d/'meta.part';tmp.write_text(json.dumps(meta,indent=1));tmp.replace(d/'meta.json')
    print('DONE84',d.name,meta['seconds'],flush=True)
if __name__=='__main__':
    arms=sys.argv[1:];assert arms and set(arms)<=set(['SI','TR','FL'])
    pipe=preload(True)
    task=list(tags())
    run(pipe,*task[0],'F')
    for i,n,r in task:
        for a in arms:run(pipe,i,n,r,a)
