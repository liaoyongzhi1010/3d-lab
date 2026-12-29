"""Offline development audit. No supervision files are created from reference targets."""
from trust7_freeze import *
import csv
from scipy.stats import spearmanr
from collections import defaultdict
cv.setNumThreads(2)
def readref(t):
    if t['tag']=='high':
        evidence=next(r for r in csv.DictReader((prev/'provenance.csv').open()) if r['scene']==t['scene'])
        path=prev/t['scene']/'GT.png'
        assert digest(path)==evidence['gt_sha']
    else:
        path=root/'data/evaluation/wide15-v1'/t['scene']/f"{t['idx']:02}.png"
    return rgb(path)
def contour(im):
    g=cv.cvtColor(np.rint(255*im).astype('uint8'),cv.COLOR_RGB2GRAY)
    e=cv.Canny(cv.GaussianBlur(g,(5,5),1),50,100,L2gradient=True)>0
    d=cv.distanceTransform((~e).astype('uint8'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    return e,d
def choose(q,mask,n):
    ids=np.flatnonzero(mask)
    # Ties resolved independently of reference, with a fixed seed.
    ids=np.random.default_rng(123).permutation(ids)
    pick=np.zeros(q.size,bool)
    if n:pick[ids[np.argpartition(-q.flat[ids],n-1)[:n]]]=True
    return pick.reshape(mask.shape)
def dump(name,data):
    with (dest/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
def summary(name,records,keys,fields):
    dump(name,records)
    result=[]
    g=defaultdict(list)
    for r in records:g[tuple(r[k] for k in keys)].append(r)
    for k,v in g.items():
        rec=dict(zip(keys,k),scenes=len(v))
        for m in fields:
            val=[r[m] for r in v if np.isfinite(r[m])]
            rec[m]=np.mean(val) if val else ''
        rec.update(positive=sum(r['gain']>0 for r in v),above_all=sum(r['lift']>0 for r in v))
        result.append(rec)
    dump(name+'_means',result)
def run():
    manifest=json.loads((dest/'frozen.json').read_text())
    assert manifest['code']==digest(Path(__file__).with_name('trust7_freeze.py'))
    pairs=list(zip(trials(),manifest['records']))
    assert len(pairs)==9
    for t,r in pairs:
        assert inputs(t)==r['inputs'] and r['name']==t['name']
        assert digest(dest/t['name']/'policy.npz')==r['policy']
    results=[];contours=[]
    for t,r in pairs:
        d=dest/t['name']
        with np.load(d/'policy.npz') as f:m=dict(f)
        a,v,g=rgb(t['A']),rgb(t['V']),readref(t)
        assert a.shape==v.shape==g.shape==(320,512,3)
        meta=dict(tag=t['tag'],scene=t['scene'],name=t['name'])
        ea=np.abs(a-g).mean(2)*255
        ev,dv=contour(v);eg,dg=contour(g);_,da=contour(a)
        for iz,zone in enumerate(['visible','edge','new']):
            mask=m['zones']==iz
            count=int(mask.sum())
            pools=[('all',100,mask),('original',-1,m['original']&mask)]
            for method in r['candidates']:
                for budget in [10,20,50]:
                    pools.append((method,budget,choose(m[method],mask,int(round(count*budget/100)))))
            for typ,u in [('raw',v),('color',m['adjusted'])]:
                err=np.abs(u-g).mean(2)*255
                small=ea-np.abs(.9*a+.1*u-g).mean(2)*255
                gain=ea-err
                win=(gain>1.e-4)
                random_gain=gain[mask].mean()
                for tag,pct,sel in pools:
                    n=int(sel.sum())
                    avg=lambda x:float(x[sel].mean()) if n else np.nan
                    results.append(dict(**meta,target=typ,zone=zone,rule=tag,budget=pct,pixels=count,
                       selected=n,coverage=n/count,flash=avg(ea),video=avg(err),win=avg(win),gain=avg(gain),
                       lift=avg(gain)-random_gain,step10=avg(small),step_lift=avg(small)-small[mask].mean()))
            fresh=ev&mask&(da>2)
            correct=dg<=2
            total=int(fresh.sum())
            by_edge=float(correct[fresh].mean()) if total else np.nan
            for tag in ['all']+r['candidates']:
                n=total if tag=='all' else round(total*.2)
                sel=fresh if tag=='all' else choose(m[tag],fresh,n)
                hit=int((correct&sel).sum())
                match=hit/n if n else np.nan
                contours.append(dict(**meta,zone=zone,rule=tag,pool=total,n=n,matched=hit,false=n-hit,precision=match,
                    gain=match-by_edge,lift=match-by_edge))
        print(r['name'],'done')
    summary('scores',results,['tag','target','zone','rule','budget'],
            ['coverage','flash','video','win','gain','lift','step10','step_lift'])
    summary('edges',contours,['tag','zone','rule'],['precision','lift'])
if __name__=='__main__':run()
