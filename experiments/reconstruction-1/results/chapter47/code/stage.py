from mv41_base import *
from ch42_stage import stage
from ch42_shapes import make
from real37_geometry import model_tgs, predict, project, ft
import torch
from pipeline import cameras
assert "A6000" in torch.cuda.get_device_name()
net=model_tgs()
for c in sys.argv[1:]:
    d=D/c
    if (d/'prior.json').exists():continue
    if c[0]!='H':stage(c)
    if c[0] in 'HN':make(c)
    im=Image.open(d/'input.png').convert('RGBA')
    assert sha(d/'input.png')==read(d/'source.json')['input_sha']
    mask=ft(np.asarray(im.getchannel('A'),dtype='f')/255)
    p=predict(net,im)
    np.savez_compressed(d/'gs_raw.npz',**{k:x.detach().cpu().numpy() for k,x in zip(['xyz','rotation','scale','opacity'],p)})
    md=project(d,'raw',p,mask)
    dump(d/'prior.json',dict(**md,depth=sha(d/'raw.png'),g=sha(d/'gs_raw.npz'),weight=sha(d/'raw.npz')))
    print('DEPTH',c,flush=True)
