"""Post hoc, only after all 26 predictions. Compare camera Z on the same GT-supported pixels."""
from common import *
from score import csvwrite
assert all((home/'data'/t['id']/'meta.json').is_file() for t in plan)
rows=[];totals=[]
for t in plan:
    i=t['id']; d=home/'data'/i
    gt=read(home.parent/'inspect69/conditions'/i/'meta.json')
    assert gt['input']==read(d/'meta.json')['input']
    f=Path('/home/3d-lab')/gt['gt_source']
    if not f.is_file():f=home.parent/'inspect57/gen'/i/'truth.npz'
    assert sha(f)==gt['gt']
    with np.load(f,allow_pickle=False) as p:
        if 'gt' in p.files:g=p['gt'];mask=g>0
        else:g=p['depth'];mask=p['mask'].astype(bool)
    assert g.shape==mask.shape==(6,320,320)
    ref=np.asarray(Image.open(home.parent/'inspect65/bases'/i/'gt-mask.png').convert('L'))
    assert np.array_equal(grid(mask)[...,0],ref>0)
    out={}
    for arm in ['F','C']:
        with np.load(d/(arm+'-rays.npz')) as npz:
            out[arm]=npz['depth'].astype('f')
            estimated=npz['alpha']>.5
            assert np.array_equal(estimated,cut(np.asarray(Image.open(d/(arm+'.png'))))[...,3]>0)
    keep=mask.copy()
    for arm in 'FC':keep &= cut(np.asarray(Image.open(d/(arm+'.png'))))[...,3]>0
    views=[]
    for j in range(6):
        q=keep[j];assert q.any()
        r=dict(id=i,label=t['label'],view=j+1,gt_pixels=int(mask[j].sum()),valid=int(q.sum()),coverage=float(q.sum()/mask[j].sum()))
        for a in 'FC':
            err=np.abs(g[j][q].astype('d')-out[a][j][q])
            r['z_mae_'+a]=float(err.mean())
            r['abs_rel_'+a]=float((err/g[j][q]).mean())
        r['delta']=r['z_mae_C']-r['z_mae_F']
        views.append(r)
    rows+=views
    totals.append(dict(id=i,label=t['label'],**{k:float(np.mean([r[k] for r in views])) for k in ['coverage','z_mae_F','z_mae_C','abs_rel_F','abs_rel_C','delta']}))
csvwrite(home/'depth-views.csv',rows);csvwrite(home/'depth-objects.csv',totals)
delta=np.array([t['delta'] for t in totals])
means={k:float(np.mean([r[k] for r in totals])) for k in list(totals[0])[2:]}
means.update(lo_hi=np.quantile(np.random.default_rng(6901).choice(delta,(10000,len(delta))).mean(1),[.025,.975]).tolist(),rgb_wins=int((delta<0).sum()))
write(home/'depth-summary.json',means)
print(means)
