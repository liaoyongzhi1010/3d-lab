"""Project source depth once before any generated frame or held-out photo is scored."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
from choice_extend_hq import OLD, EXTRA, OUT, ROOT, cache, hq, np, Image, json
with patch.dict(sys.modules, {"width_source": SimpleNamespace(root=ROOT,out=EXTRA,f=None,idx=None)}):
    from hq25_post import center, pack, project

for row in json.loads((EXTRA / 'choices.json').read_text()):
    k=row['scene']
    p=OUT/k
    f=p/'geom'
    f.mkdir(exist_ok=True)
    z=np.load(OLD/'init'/k/'wide_depth.npy')
    z[:,28:-28]=np.load(cache(row)/'init/depth_layers.npy')[0]
    src=np.asarray(Image.open(OLD/'init'/k/'wide.png'),dtype='f')/255
    with np.load(p/'poses.npz') as c:
        _,seen,edge=project(src,z,c['center'][0],c['center'][24],c['T'][24])
    render=pack(center(p/'A/24.png'))
    if not (f/'gate.npz').exists():
        np.savez_compressed(f/'gate.npz',seen=seen,edge=edge)
        Image.fromarray(render).save(f/'render.png')
    for d in [f,p/'post']:
        if d==f or (d/'ready.json').exists():
            with np.load(d/'gate.npz') as m:
                assert np.array_equal(m['seen'],seen) and np.array_equal(m['edge'],edge)
            assert np.array_equal(render,np.asarray(Image.open(d/'render.png')))
    print(row['n'], 'new pixels', (~seen & ~edge)[5:315].sum())
