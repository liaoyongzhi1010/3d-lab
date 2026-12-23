"""Test the role of SI initialization with the exact same fitted-depth + mask protocol."""
from guide31 import paths,record,synth,S,torch,shutil,sys
import numpy as np
import json
from PIL import Image

def draw(c):
    img,_,d=paths(c)
    a=S(seed=42,steps=36,arm='fit',out=d/'no_si/fit_input',dest=d/'nosimask',
        image=img,scale=.5,shared=False,shift=False)
    record(a,'generate',synth)
    shutil.copyfile(a.dest/'views.png',d/'nosimask.png')

def score(c):
    import rembg,guide31_eval
    _,_,d=paths(c)
    m=np.load(d/'no_si/fit_input/r18/geometry.npz')['mask']
    before=rembg.remove
    calls=[]
    def remove(x,session):
        im=before(x,session=session)
        alpha=np.asarray(im)[...,3]
        cleaned=np.minimum(alpha,m[len(calls)].astype('uint8')*255)
        im.putalpha(Image.fromarray(cleaned))
        calls.append(True)
        return im
    try:
        rembg.remove=remove
        guide31_eval.run(c,['nosimask'])
    finally:rembg.remove=before
    assert len(calls) in (0,6)

def proxy(c):
    import trimesh
    from visible31 import shapes
    from mesh31_inspect import load,canonical,distances
    _,_,d=paths(c)
    gt=trimesh.util.concatenate([t for t,col,k in shapes(int(c[1:]))])
    _,p,_=canonical(gt,np.eye(3))
    _,q,_=canonical(load(d/'proxy.ply'),np.eye(3))
    row=distances(q,p)
    (d/'proxy_metrics.json').write_text(json.dumps(row))
    print(c,round(row['fscore'],4),flush=True)

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in sys.argv[2:]:{'draw':draw,'score':score,'proxy':proxy}[sys.argv[1]](c)
