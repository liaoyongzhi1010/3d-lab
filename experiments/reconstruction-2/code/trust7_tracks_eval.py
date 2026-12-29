"""Score a precomputed new-edge pool in the final six synthetic views of eight scenes."""
from trust7_tracks import *
from trust7_score import dump, defaultdict
def evaluate(tag='tracks'):
    logs=json.loads((dest/(tag+'.json')).read_text())
    assert len(logs)==(6 if tag=='high' else 48)
    def file(r):return dest/'tracks'/r['k']/(('%02d.npz' if tag=='tracks' else '%02d.extra.npz')%r['idx'])
    assert all(not r['pool'] or r['sha']==digest(file(r)) for r in logs)
    rows=[]
    for r in logs:
        if not r['pool']:continue
        j,k=r['idx'],r['k']
        ref=rgb(prev/k/'GT.png' if tag=='high' else root/'data/evaluation'/r['set']/k/f'{j:02}.png')
        with np.load(file(r)) as f:h=dict(f)
        x,y=h['x'],h['y']
        eg,grad=edges(ref)
        hit=distance(eg)[y,x]<=2
        # A match needs both location and a gradient of consistent direction and polarity.
        directed=np.zeros_like(hit)
        for dx in range(-2,3):
            for dy in range(-2,3):
                if dx*dx+dy*dy>4:continue
                u,w=(x+dx).clip(0,511),(y+dy).clip(0,319)
                directed|=eg[w,u]&((grad[w,u]*h['direction']).sum(-1)>=np.cos(np.pi/6))
        assert not (directed&~hit).any()
        bins=np.minimum(9,((rankdata(h['strength'])-1)*10/len(x)).astype(int))
        avg_by_bin=(np.bincount(bins,weights=directed,minlength=10)/np.maximum(1,np.bincount(bins,minlength=10)))
        for method in ['all']+r['keys']:
            for budget in ([100] if method=='all' else [10,20,50]):
                n=max(1,round(budget*.01*len(x)))
                ii=np.random.default_rng(123).permutation(len(x))
                ix=ii if method=='all' else ii[np.argsort(-h[method][ii],kind='stable')[:n]]
                matched=avg_by_bin[bins[ix]].mean()
                rows.append(dict(set=r['set'],scene=k,frame=j,rule=method,budget=budget,
                         pool=len(x),n=n,hit=int(hit[ix].sum()),signed=int(directed[ix].sum()),
                         precision=hit[ix].mean(),strict=directed[ix].mean(),delta=directed[ix].mean()-directed.mean(),
                         balanced=matched,over_balanced=directed[ix].mean()-matched))
    dump(tag+'_views',rows)
    metrics=['precision','strict','delta','balanced','over_balanced']
    for keys,outfile in [(['set','scene','rule','budget'],tag+'_scenes'),(['rule','budget'],tag+'_means')]:
        groups=defaultdict(list)
        for row in rows:groups[tuple(row[key] for key in keys)].append(row)
        values=[]
        for group,part in groups.items():
            result=dict(zip(keys,group),units=len(part))
            result.update({t:float(np.mean([r[t] for r in part])) for t in metrics})
            result.update(wins=sum(r['delta']>1e-8 for r in part),balanced_wins=sum(r['over_balanced']>1e-8 for r in part))
            values.append(result)
        rows=values
        dump(outfile,rows)
from scipy.stats import rankdata
if __name__=='__main__':
    for tag in ['tracks','extra','high']:evaluate(tag)
