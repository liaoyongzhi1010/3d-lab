"""Freeze an extra six-scene diagnostic cohort before novel RGBs are scored."""
import csv,os,sys,hashlib,json
from pathlib import Path
import numpy as np
R=Path(os.environ['R'])
d=R/'results/detail20'
out=R/'results/choice8/extra'
out.mkdir(parents=True,exist_ok=True)
# Ordered by type. Only source/Flash3D previews and coverage used for inspection.
cases=[
 (32,'铁艺旋梯','楼梯转角与细栏杆',18,181),
 (211,'近景木扶手','木扶手与深色竖杆',257,105),
 (225,'楼梯平台','白色栏杆与转角',53,171),
 (69,'白色岛台','台面边缘与高脚椅',244,176),
 (129,'开放式吧台','右侧橱柜与台面',311,82),
 (224,'客厅陈列柜','落地窗与右侧搁架',311,48),
]
def bucket(n):return ['new','shelves','books'][n//100]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    original=json.loads((d/'choices.json').read_text())
    rows=[]
    stats=[]
    for n,title,focus,x,y in cases:
        p=d/bucket(n)
        pool=json.loads((p/'eligible.json').read_text())
        r=next(v for v in pool if v['n']==n)
        k=r['scene']
        assert r['start']==0 and abs(r['angle']-20)<=.5
        assert not (d/k/'GT.png').exists()
        assert not list((R/'data/evaluation').glob('*/'+k))
        assert 0<=x<=312 and 5<=y<=191
        T=np.load(p/k/'init/poses.npz')
        assert np.allclose(T['T'][1],r['T']) and np.allclose(T['K'][1],r['K'])
        mask=np.load(d/k/'mask.npz')['unseen']
        for f in [d/k/'W.png',d/'init'/k/'wide.pt',d/'init'/k/'wide_depth.npy',p/k/'init'/'depth_layers.npy']:assert f.is_file()
        rows.append(dict(r,title=title,focus=focus,x=x,y=y,category=title))
        stats.append(dict(name='%03d'%n,scene=k,angle=r['angle'],title=title,focus=focus,x=x,y=y,width=200,height=124,
                  source_sha=sha(p/k/'source.png'),coarse_sha=sha(d/k/'W.png'),prior_mask_fraction=float(mask.mean())))
    import torch
    keys=set()
    for r in rows+original:
        e=next(x for x in torch.load(R/'data'/('test%d.torch'%r['shard']),weights_only=True,map_location='cpu') if x['key']==r['scene'])
        assert e['url'] not in keys
        keys.add(e['url'])
        assert int(e['timestamps'][r['target']])==r['timestamp']
        del e
    assert len(keys)==12
    fn=out/'choices.json'
    if not fn.exists():fn.open('x').write(json.dumps(rows,indent=2,ensure_ascii=False))
    assert json.loads(fn.read_text())==rows
    with (out/'selection.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]),lineterminator='\n');w.writeheader();w.writerows(stats)
    print('locked',sha(fn),sha(out/'selection.csv'),len(keys))
def prep():
    import trust7_preflight as mod
    mod.base=out/'hq25'
    q=out/'preflight'
    q.mkdir(exist_ok=True)
    rows=json.loads((out/'choices.json').read_text())
    recs=[mod.prepare(r,q) for r in rows]
    with (out/'calibration.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=recs[0].keys(),lineterminator='\n');w.writeheader();w.writerows(recs)
    print('ray max error',max(v['max_ray_abs_error'] for v in recs))
if __name__=='__main__':{'freeze':freeze,'prep':prep}[sys.argv[1]]()
