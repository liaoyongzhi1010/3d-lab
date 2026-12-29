"""Pair by (object,seed), then cluster-bootstrap the object mean difference."""
from assess83 import *
from collections import Counter
from statistics import mean
from functools import lru_cache
old=Path(os.environ.get('CH3_GEO',root.parent/'inspect80'))
rng=np.random.default_rng(8317)
PILOT=['H05-123','H05-42','H01-42','H19-42']
toys=dict(H05=2,H01=1,H14=2,H15=2,H19=5)
def rows(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rgb(p):
    z=np.asarray(Image.open(p).convert('RGB'));assert z.shape==(960,640,3)
    return z.reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
def delta(data,ref,arm,cols,scope):
    z=[(q,data[(k,ref)]) for (k,a),q in data.items() if a==arm and (k,ref) in data and
        (scope=='all' or (scope=='pilot' and k in PILOT) or scope==q['group'] or (scope=='toys' and q['id'] in toys) or
          (scope=='remaining' and k not in PILOT))]
    if not z:return []
    results=[]
    for c in cols:
        a=np.array([q[c]-p[c] for q,p in z]);obj=np.array([q['id'] for q,p in z]);per=np.array([a[obj==i].mean() for i in sorted(set(obj))])
        b=rng.choice(per,(20000,len(per)),replace=True).mean(1)
        l,h=np.quantile(b,[.025,.975])
        low=c in ('met3r','lpips')
        win=a*(-1 if low else 1)
        results.append(dict(scope=scope,reference=ref,arm=arm,metric=c,n=len(z),objects=len(per),base_mean=mean(p[c] for q,p in z),
            arm_mean=mean(q[c] for q,p in z),diff=a.mean(),lo=l,hi=h,improved=int((win>1.e-9).sum()),unchanged=int((abs(win)<=1.e-9).sum()),worse=int((win< -1.e-9).sum())))
    return results
def summarize(data,cols,prefix):
    table(prefix+'-pairs',list(data.values()))
    result=[]
    for ref,a in [('A','F'),('A','C'),('F','H'),('F','M'),('F','S'),('F','C'),('F','B'),('F','O')]:
        for scope in (('pilot',) if a in 'BO' else ('all','GSO','synthetic','toys','remaining','pilot')):
            result.extend(delta(data,ref,a,cols,scope))
    table(prefix+'-stats',result)
    for r in result:
        if r['scope']=='all' and r['metric'] in ('met3r','lpips','iou') and r['reference']+r['arm']!='AC':
            print(prefix,r['reference']+r['arm'],r['metric'],r['n'],*[round(r[x],7) for x in ('base_mean','arm_mean','diff','lo','hi')],r['improved'],r['unchanged'],r['worse'])
def audit():
    pairs={};surface={};maps={**read(root/'source83.json'),**read(root/'csource83.json')}
    names={r['key']:r for r in rows(old/'pairs.csv') if r['model']=='GeoLRM'}
    plan=read(base/'plan.json')
    for r in plan:
        i=r['id'];k=i+'-'+str(r['seed']);src=archive/r['F'][0]
        title=dict(key=k,id=i,label=names[k]['label'],group=names[k]['group'],seed=r['seed'])
        f=rgb(src);gt=archive/'inspect65/bases'/i/'GT.png'
        assert sha(src)==r['F'][1] and sha(archive/r['A'][0])==r['A'][1]
        for arm in 'AFHMSC'+('BO' if k in PILOT else '')+('ED' if k=='H05-123' else ''):
            tag=k+'-'+arm;to=maps.get(tag,tag);a=to.split('-')[-1]
            if a in 'AF':
                path=archive/r[a][0];score=path.with_name('score_'+a+'.json')
            else:path=root/'runs'/to/'rgb.png';score=root/'scored'/to/'metrics.json'
            if arm in 'HMSC':
                d=root/'runs'/tag;m=read(d/'meta.json')
                assert m['rgb']==sha(d/'rgb.png') and m['modified']==sha(d/'change.png')
                assert m['script']==sha(root/('veto83.py' if arm=='C' else 'surface83.py'))
                assert m['geometry']==sha(root/'geometry'/(i+'-40.npz')) and m['source_rgb']==r['F'][1]
                im=rgb(d/'rgb.png');sel=grid(d/'change.png')>0
                changed=np.any(f!=im,axis=-1)
                assert np.array_equal(im,rgb(path)) and not (changed&~sel).any() and m['pixels']==int(sel.sum())
                surface[k,arm]=dict(**title,arm=arm,tag=to,mask=int(sel.sum()),pixels=int(changed.sum()),views=int(changed.any((1,2)).sum()),
                    front_changed=int(changed[toys[i]-1].sum()) if i in toys else '',cpu_s=m['seconds'])
            if not score.exists():
                if '--partial' in sys.argv:continue
                raise FileNotFoundError(score)
            q=read(score);assert q['sha']==sha(path) and q['gt']==sha(gt) and len(q['views'])==6
            pairs[k,arm]=dict(**title,arm=arm,tag=to,source=q['sha'],**{c:float(q['avg'][c]) for c in ('met3r','lpips','iou','overlap')})
    table('edits',list(surface.values()))
    for a in 'HMSC':
        t=[q for (k,arm),q in surface.items() if arm==a]
        print(a,'modified',sum(q['pixels']>0 for q in t),'views',sum(q['views'] for q in t),'real cases',sum(q['pixels']>0 and q['group']=='GSO' for q in t),'front changes',sum(bool(q['front_changed']) for q in t))
    if '--partial' not in sys.argv:assert len(pairs)==78*6+10
    summarize(pairs,('met3r','lpips','iou','overlap'),'rgb')
    return pairs
@lru_cache(None)
def geodata(folder):
    r=read(folder/'record.json');s=read(folder/'scores.json')
    assert s['record']==sha(folder/'record.json') and len(s['views'])==6
    assert r['render']==[sha(folder/f'N{j}.png') for j in range(1,7)]
    if (folder/'audit83.json').exists():
        a=read(folder/'audit83.json');assert a['record']==s['record'] and a['scores']==sha(folder/'scores.json')
    return r,s
def downstream(pairs):
    g={};cols=('iou','lpips','psnr','union_psnr')
    for (k,a),q in pairs.items():
        if a not in 'AFSCBO':continue
        tag=q['tag'];d=old/'geo'/k if tag.endswith('-F') else root/'geo'/tag
        if not (d/'scores.json').exists() and '--partial' in sys.argv:continue
        r,s=geodata(d);fr,fs=geodata(old/'geo'/k)
        assert r['source']==q['source'] and s['gt']==fs['gt']==sha(base/'gt'/q['id']/'novel.png')
        assert all(r[v]==fr[v] for v in ('script','angles','adapter'))
        g[k,a]=dict(**{c:q[c] for c in ('key','id','seed','label','group','arm','tag','source')},ply=r['ply'],
                     **{c:mean(v[c] for v in s['views']) for c in cols})
    if '--partial' not in sys.argv:assert len(g)==78*4+8
    summarize(g,cols,'geo')
if __name__=='__main__':
    pairs=audit()
    if '--no-geo' not in sys.argv:downstream(pairs)
