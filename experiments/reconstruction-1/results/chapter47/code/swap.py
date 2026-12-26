"""Auxiliary control only. Exchange views 2 and 4, holding elevation and the six-image set fixed."""
from mv41_base import *
import torch
from suite import load_pipe,seed_all
from score import score,build
CASES="H05 X082 X214 H19 N24 X080 X106 N18 H13".split()
def run():
    pipe=load_pipe(True)
    pipe.unet.conditioning_scale=.75
    for c in CASES:
        d=D/c
        if (d/'W.json').exists():continue
        f=read(d/'F.json')
        assert sha(d/'reference.png')==f['reference'] and sha(d/'raw.png')==f['depth']
        src=np.array(Image.open(d/'raw.png').convert('RGBA'))
        tiles=src.reshape(3,320,2,320,4).transpose(0,2,1,3,4).reshape(6,320,320,4)
        perm=[0,3,2,1,4,5]
        tiled=tiles[perm].reshape(3,2,320,320,4).transpose(0,2,1,3,4).reshape(960,640,4)
        dep=Image.fromarray(tiled)
        dep.save(d/'swap.png')
        seed_all(f['seed'])
        with torch.inference_mode():
            pic=pipe(Image.open(d/'reference.png'),depth_image=dep,num_inference_steps=36).images[0]
        pic.save(d/'W.png')
        dump(d/'W.json',dict(arm='W',reference=f['reference'],input=f['input'],rgb=sha(d/'W.png'),seed=f['seed'],steps=36,
             order=[k+1 for k in perm],depth=sha(d/'swap.png'),original=f['depth'],base=.75,device=torch.cuda.get_device_name()))
        print('swapped',c,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    if sys.argv[1]=='run':run()
    else:
        models=build()
        for c in CASES:score(D/c,'W',*models)
