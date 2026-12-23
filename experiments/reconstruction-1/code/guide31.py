"""Prediction-first experiment. Only RGB and the predicted geometry are used for B."""
from pathlib import Path
from types import SimpleNamespace as S
import sys,json,shutil,hashlib,time
import numpy as np
from PIL import Image
from suite import LAB,ROOT,DATA,predict,record,synth,seed_all,torch
F=ROOT/'report/guide31'
def paths(c):
    split,name=('repairpool','BUNNY_RATTLE') if c=='G17' else ('visible31',c[1:])
    obj=ROOT/split/name
    dest=F/c
    dest.mkdir(exist_ok=True,parents=True)
    return DATA/split/name/'input.png',obj,dest
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def depth(c):
    import gsplat
    image,o,d=paths(c)
    b=d/'r18'
    b.mkdir(exist_ok=True)
    if (b/'stats.json').exists():return
    log=json.loads((o/'A/42/generate.json').read_text())
    assert log['input_sha256']==sha(image) and log['sha256']==sha(o/'A/42/views.png')
    assert log['options']['steps']==36 and log['options']['seed']==42
    for name,f in [('input.png',image),('reference.png',o/'reference.png'),('A.png',o/'A/42/views.png')]:shutil.copyfile(f,d/name)
    orig=gsplat.rasterization
    def capture(*args,**kw):
        out=orig(*args,**kw)
        np.savez_compressed(b/'predicted.npz',**{n:a.detach().cpu().numpy() for n,a in zip(['xyz','rotation','scales','opacity'],args[:4])},alpha=out[1][...,0].cpu().numpy())
        return out
    gsplat.rasterization=capture
    seed_all(42)
    try:stats=predict(S(out=b,image=image,radius=1.8,alpha=.5,foreground=.65))
    finally:gsplat.rasterization=orig
    assert np.array_equal(np.asarray(Image.open(b/'reference.png')),np.asarray(Image.open(d/'reference.png')))
    stats.update(input=sha(image),A=sha(d/'A.png'),seed=42,steps=36)
    (b/'stats.json').write_text(json.dumps(stats,indent=2))
    shutil.copyfile(b/'depth.png',d/'SI.png')
    print('SI',c,stats['pixels'],flush=True)
def gen(c,group):
    img,o,d=paths(c)
    scales={'B':.5,'GTdepth':.5,'strong':1.,'weak':.25,'fit':.5}
    a=S(seed=42,steps=36,arm={'GTdepth':'C'}.get(group,group),out=d,dest=d/group,image=img,gt=d/'eval.npz',
        scale=scales[group],shared=False,shift=False)
    if group=='fit':a.out=d/'fit_input'
    record(a,'generate',synth)
    if group=='B':assert (a.dest/'condition.png').read_bytes()==(d/'SI.png').read_bytes()
    shutil.copyfile(a.dest/'views.png',d/(group+'.png'))
    print('GEN',c,group,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in sys.argv[2:]:
        if sys.argv[1]=='depth':depth(c)
        else:gen(c,sys.argv[1])
