from mv41_base import *
from real37_geometry import model_tgs, predict, project, ft
import torch
assert 'A6000' in torch.cuda.get_device_name()
net=model_tgs()
for i in read(Path('pool.json')):
    d=D/i
    if (d/'depth.json').exists():
        assert read(d/'depth.json')['sha']==sha(d/'raw.png')
        continue
    im=Image.open(d/'input.png').convert('RGBA')
    assert sha(d/'input.png')==read(d/'source.json')['input_sha']
    mask=ft(np.asarray(im.getchannel('A'),dtype='f')/255)
    g=predict(net,im)
    np.savez_compressed(d/'gs_raw.npz',**{k:x.detach().cpu().numpy() for k,x in zip(['xyz','rotation','scale','opacity'],g)})
    project(d,'raw',g,mask)
    dump(d/'depth.json',dict(id=i,sha=sha(d/'raw.png'),archive=sha(d/'raw.npz'),input=sha(d/'input.png'),gs=sha(d/'gs_raw.npz'),device=torch.cuda.get_device_name()))
    print('TGS',i,flush=True)
