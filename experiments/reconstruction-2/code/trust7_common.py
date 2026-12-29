"""Same-camera endpoints only. No photographs of the targets in this module."""
import json,os,hashlib
from pathlib import Path
from hq25_render import rows,prev,root,base,digest,np,Image
dest=root/'results/trust7'
dest.mkdir(exist_ok=True)
def trials():
    for r in rows:
        k=r['scene'];d=base/k
        c=np.load(d/'poses.npz')
        v=json.loads((d/'video/complete.json').read_text())
        assert digest(d/'poses.npz')==v['pose'] and v['seed']==123
        assert np.allclose(c['T'][24],r['T']) and np.allclose(c['center'][24],r['K'])
        yield dict(tag='high',name='%03d'%r['n'],scene=k,idx=24,src=prev/k/'sweep/source.png',
                   A=d/'post/render.png',V=d/'post/raw.png',prev=d/'video/23.png',a_prev=d/'A/23.png',
                   angle=float(r['angle']),mask=d/'post/gate.npz',roi=[r['x'],r['y']])
    for i,(k,j) in enumerate([('67a69088a2695987',49),('9e2a8cc5f32dd46b',46),('29e0bfbad00f0d5e',99)]):
        b=root/'results/frontpoints-dev15-v1'/k
        v=root/'results/frontpoints-dev15-v1-frontpoints-v1'/k/'video'
        a=np.load(b/'poses.npz');c=np.load(v/'cameras.npz')
        assert j==a['trajectory'][-1] and not set(a['trajectory'])&set(a['holdout'])
        for code in ['K','T']:
            assert np.allclose(c[code],a[code][a['trajectory']])
        assert json.loads((v/'complete.json').read_text())['seed']==123
        p=int(a['trajectory'][-2])
        yield dict(tag='point',name='P'+str(i),scene=k,idx=j,src=b/'source.png',
             A=b/'A'/f'{j:02}.png',V=v/f'{j:02}.png',prev=v/f'{p:02}.png',a_prev=b/'A'/f'{p:02}.png',
             mask=root/'results/wide15-v1'/k/f'{j:02}.npz',roi=None,
             angle=float(np.degrees(np.arccos(np.clip((a['T'][j,:3,:3].trace()-1)*.5,-1,1)))))
def inputs(t):return {n:digest(t[n]) for n in ['src','A','V','prev','a_prev','mask']}
