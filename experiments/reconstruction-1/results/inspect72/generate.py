"""Matched Zero123++ v1.1 interventions on previously fixed inputs and seeds."""
from common import *
from PIL import Image
import torch
from suite import seed_all
from warm import preload

def generate(pipe,i,n,arm):
    b,d=base(i),folder(i,n)
    c=Path('conditions')/i
    p=d/(arm+'.png')
    meta=p.with_suffix('.json')
    depth=c/(arm+'.png') if arm!='F' else b/'raw.png'
    r=read(c/'meta.json')
    f=read(Path('../inspect65/runs',d.name,'F.json'))
    assert f['steps']==36 and f['seed']==n and f['reference']==sha(b/'reference.png')==r['reference']
    assert f['depth']==r['depth']==sha(b/'raw.png')
    assert sha(depth)==r.get(arm,r['depth'])
    assert f['rgb']==sha(Path('../inspect65/runs',d.name,'F.png'))
    # Earlier archives do not use a scale field. Verify each known generator.
    if 'scale' in f or 'base' in f:
        assert f.get('base',f.get('scale'))==.75 and f.get('delta',0)==0
    elif 'amp' in f:
        assert f['amp']==[0.,0.,0.] and f['trace']==[] and f['weights']==r['raw']
    else:
        assert i=='N10' and n in (123,2026) and f['strength'] is None
        assert f['origin']=='../inspect58/extra/'+d.name+'/F.json'
        assert read(f['origin'])['rgb']==f['rgb']
    if meta.exists():
        q=read(meta)
        assert q['seed']==n and q['rgb']==sha(p) and q['reference']==f['reference'] and q['depth']==sha(depth)
        return
    d.mkdir(exist_ok=True,parents=True)
    seed_all(n)
    pipe.unet.conditioning_scale=.75
    t=time.monotonic()
    with torch.inference_mode():
        im=pipe(Image.open(b/'reference.png'),depth_image=Image.open(depth).convert('RGBA'),num_inference_steps=36).images[0]
    assert im.size==(640,960)
    im.save(p.with_suffix('.part'),format='PNG')
    p.with_suffix('.part').replace(p)
    q=dict(id=i,arm=arm,seed=n,reference=sha(b/'reference.png'),depth=sha(depth),rgb=sha(p),steps=36,scale=.75,
       script=sha(__file__),device=torch.cuda.get_device_name(),F_sha=f['rgb'],seconds=round(time.monotonic()-t,2),
       peakMiB=int(torch.cuda.max_memory_reserved()/2**20))
    if arm=='F':
        import numpy as np
        ref=Image.open(Path('../inspect65/runs',d.name,'F.png'))
        q['F_replay_absdiff']=float(np.abs(np.asarray(im,dtype='f')-np.asarray(ref,dtype='f')).mean())
        print('F replay MAE',q['F_replay_absdiff'])
        assert q['F_replay_absdiff']<1
    dump(meta,q)
    print('GENERATED',d.name,arm,q['seconds'],q['peakMiB'],flush=True)
if __name__=='__main__':
    items=list(tasks())[int(sys.argv[1]):int(sys.argv[2])]
    arms=sys.argv[3]
    assert set(arms)<=set('BPUGF')
    todo=[(i,n,a) for i,n in items for a in arms if not (folder(i,n)/(a+'.json')).exists()]
    if todo:
        pipe=preload(True)
        for i,n,a in todo:generate(pipe,i,n,a)
