"""Prepare paired inputs and run the released single-image Gaussian predictor. No target or view labels."""
from pathlib import Path
import sys,json,shutil,time,hashlib
from types import SimpleNamespace as S
from suite import DATA,ROOT,predict,seed_all,cameras,encode
from PIL import Image
import torch,numpy as np
F=ROOT/'report/depth34'
CASES=['T10','W116','W118','T11','W117','W98','W101','T12']
def origin(c):
    rel=('tracks3' if c[0]=='T' else 'visible31')+'/'+c[1:]
    return DATA/rel,ROOT/rel
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prep(c):
    img,o=origin(c);d=F/c; d.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(img/'input.png',d/'input.png')
    shutil.copyfile(o/'reference.png',d/'reference.png')
    for seed in (42,123,2026,314,2718):
        for arm in 'AB':
            src=o/arm/str(seed)
            if c[0]=='W' and seed==42 and arm=='B':src=ROOT/'report/guide31'/c/'B'
            if not (src/'generate.json').is_file():continue
            info=json.loads((src/'generate.json').read_text())
            if info['options']['steps']!=36 or info['options']['seed']!=seed:continue
            assert info['input_sha256']==sha(d/'input.png') and info['sha256']==sha(src/'views.png')
            shutil.copyfile(src/'views.png',d/f'{arm}{seed}.png')
    print('CACHE',c,[p.stem for p in d.glob('A*.png')],flush=True)
def predict_one(c):
    import gsplat
    d=F/c;b=d/'si';b.mkdir(exist_ok=True)
    if (b/'points.npz').exists() and (d/'SI.png').exists():return
    old=gsplat.rasterization
    def cap(*a,**kw):
        out=old(*a,**kw)
        np.savez_compressed(b/'points.npz',**{n:u.detach().cpu().numpy() for n,u in zip(('x','q','s','op'),a)},alpha=out[1][...,0].cpu().numpy())
        return out
    gsplat.rasterization=cap
    try:
        seed_all(42)
        stats=predict(S(out=b,image=d/'input.png',radius=1.8,alpha=.5,foreground=.65))
    finally:gsplat.rasterization=old
    assert np.array_equal(np.asarray(Image.open(b/'reference.png')),np.asarray(Image.open(d/'reference.png')))
    shutil.copyfile(b/'depth.png',d/'SI.png')
    (d/'si.json').write_text(json.dumps(dict(**stats,sha=sha(d/'input.png'))))
    print('SI',c,stats,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in CASES:prep(c)
    for c in CASES:
        predict_one(c)
        d=F/c
        img,o=origin(c)
        if (d/'B42.png').exists():
            src=o/'B/42' if c.startswith('T') else ROOT/'report/guide31'/c/'B'
            assert json.loads((src/'generate.json').read_text())['options']['scale']==.5
            assert sha(src/'condition.png')==sha(d/'SI.png')
