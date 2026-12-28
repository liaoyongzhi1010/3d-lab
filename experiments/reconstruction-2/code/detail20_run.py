"""Disjoint source selection, same cached video and full-scene 120-step equal baseline."""
import os,sys,json
from pathlib import Path
base=Path(os.environ['R'])/'results/detail20'
def rows():
    return json.loads((base/'choices.json').read_text())
def register():
    import numpy as np
    pool=json.loads((base/'new/eligible.json').read_text())
    if (base/'shelves/eligible.json').exists():pool+=json.loads((base/'shelves/eligible.json').read_text())
    chosen=[]
    for n in sys.argv[2:]:
        i,category,x,y=n.split(',')
        r=next(r for r in pool if r['n']==int(i))
        m=np.load(base/r['scene']/'mask.npz')['unseen']
        x,y=int(x),int(y)
        assert 0<=x<=352 and 0<=y<=200
        a=float(m[y:y+120,x:x+160].mean())
        print(i,category,m.mean(),a)
        assert not (base/r['scene']/'GT.png').exists()
        chosen.append(dict(r,category=category,x=x,y=y,area=float(m.mean()),box_unseen=a))
    assert len(set(q['scene'] for q in chosen))==len(chosen)
    (base/'choices.json').open('x').write(json.dumps(chosen,indent=2))
def paths(i,test):
    import numpy as np
    k=next(z['scene'] for z in rows() if z['n']==i)
    b=base/('shelves' if i>=100 else 'new')/k/'init'
    return k,b,None,np.load(b/'poses.npz'),[0],[]
def more():
    import detail20_cohort as c,detail20_more as m,key20_pool,detail20_new
    c.orig=base/'shelves'
    pool=json.loads((c.orig/'pool.json').read_text())
    extra=c.orig/'selected.json'
    if sys.argv[1]=='add':
        items=[dict(pool[int(i)],n=int(i)+100,frame=1) for i in sys.argv[2:]]
        extra.open('x').write(json.dumps(items,indent=2))
    c.opts=lambda:json.loads(extra.read_text())
    detail20_new.entries=m.entries
    if sys.argv[1]=='add':c.setup()
    else:c.init()
if __name__=='__main__':
    op=sys.argv[1]
    if op in ['add','init']:more()
    elif op=='freeze':register()
    elif op=='list':
        for r in rows():print(r['scene'])
    elif op=='video':
        from sweep_engine import generate
        k=sys.argv[2]
        assert k in [r['scene'] for r in rows()]
        generate(k,base/k/'sweep',list(range(25)))
    else:
        import key20_data as kd,key20_video as vid,key20_sweep as s
        kd.f.paths=paths
        s.base=vid.base=base
        s.out=kd.out=base/'init'
        vid.listrows=lambda _:rows()
        if op=='points':vid.condition(False)
        elif op=='fit':s.run(False,next(r for r in rows() if r['scene']==sys.argv[2]),['Uniform'])
        else:raise ValueError(op)
