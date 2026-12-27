from mv41_base import *
from real37_geometry import project, ft
import torch
assert 'A6000' in torch.cuda.get_device_name()
for i in read(Path('pool.json')):
    d=D/i;old=D.parent.parent/'inspect55'/'data'/i
    gs=old/'gs_raw.npz'
    r=read(old/'render.json')
    assert sha(gs)==r['gs'] and sha(d/'input.png')==r['input']
    if (d/'depth.json').exists():
        assert read(d/'depth.json')['sha']==sha(d/'raw.png')
        continue
    with np.load(gs) as a:x=[ft(a[k]) for k in ['xyz','rotation','scale','opacity']]
    mask=ft(np.asarray(Image.open(d/'input.png').getchannel('A'),dtype='f')/255)
    project(d,'raw',x,mask)
    with np.load(d/'raw.npz') as z, np.load(old/'signals.npz') as a:
        assert np.array_equal(a['tgs']>0,z['depth']>0)
        diff=float(abs(a['tgs']-z['depth']).max());assert diff<1.e-5
    dump(d/'depth.json',dict(id=i,sha=sha(d/'raw.png'),archive=sha(d/'raw.npz'),input=r['input'],gs=r['gs'],max_delta=diff,device=torch.cuda.get_device_name()))
    print('rendered',i,flush=True)
