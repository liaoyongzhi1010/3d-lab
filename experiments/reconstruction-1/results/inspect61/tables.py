"""Recompute paired summaries from the run records. Needs only Python's standard library."""
import csv,hashlib,json,random,sys,math
from pathlib import Path
from statistics import mean
from collections import Counter
root=Path(__file__).resolve().parent
tab=root/'tables'
def get(f):return json.loads(Path(f).read_text())
def rows(f):
    with open(f) as h:return list(csv.DictReader(h))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def put(f,x):
    if not x:return
    with (tab/f).open('w') as h:
        w=csv.DictWriter(h,list(x[0]),lineterminator='\n');w.writeheader();w.writerows(x)
def wanted():
    for f in ('plan.json','more.json'):
        for batch,B in get(root/f).items():
            for group in B:
                for i in group['ids']:
                    for seed in group['seeds']:yield batch,i,seed
def readtrials(strict=True):
    paths=list(wanted())
    assert len(paths)==42 and len(set((i,s) for b,i,s in paths))==42
    details=[];pairs=[];hashes=[]
    for batch,i,n in paths:
        b=root/'data'/i;d=root/'runs'/f'{i}-{n}';t=root/'truth'/i/'GT.png'
        if not (d/'score_J.json').exists() and not strict:continue
        src=get(b/'source.json')
        typ=src['collection']
        assert sha(b/'input.png')==src['input_sha'] and sha(b/'reference.png')==src['reference_sha']
        assert sha(b/'raw.npz')==get(b/'depth.json')['archive']
        assert sha(b/'raw.png')==get(b/'depth.json')['sha']
        assert t.exists()==(typ!='YCB')
        p=dict(collection=typ,id=i,seed=n)
        sig=dict(p,input=sha(b/'input.png'),reference=sha(b/'reference.png'),depth=sha(b/'raw.png'),GT=sha(t) if t.exists() else '')
        for k in 'AFJK':
            meta=get(d/(k+'.json'));sc=get(d/('score_'+k+'.json'))
            assert meta['rgb']==sha(d/(k+'.png'))==sc['rgb']
            sig[k]=meta['rgb']
            assert meta['seed']==sc['seed']==n and meta['steps']==36 and k==meta['arm']==sc['arm']
            assert meta['reference']==sig['reference'] and (sc['gt'] or '')==sig['GT']
            if k!='A':assert meta['depth']==sig['depth']
            if k in 'JK':
                tag='J-' if k=='J' else ''
                gate=get(d/(tag+'mask.json'))
                assert gate['seed']==n and gate['A']==sig['A']
                assert gate['strength']==sha(d/(tag+'strength.npy'))
                if meta.get('strength'):assert meta['strength']==gate['strength']
                if meta.get('trace'):assert meta['trace']==[13]*36
                else:assert i in ('X082','N24') and n in (123,2026) and meta['strength']==gate['strength']
                p['trace_'+k]=int(bool(meta.get('trace')))
                p['gap_'+k]=sum(gate['gaps'])
                if k=='J':p['reused_J']=int(meta.get('reuse')=='K')
            assert len(sc['views'])==6 and sc['avg']['overlap']>0
            for key in ['met3r','lpips','overlap','err1']:
                v=sc['avg'][key]
                if v is None:assert key=='lpips' and typ=='YCB'
                else:assert math.isfinite(v) and abs(v-mean(x[key] for x in sc['views']))<1.e-6
                p[key+'_'+k]=v
            for z in sc['views']:details.append(dict(collection=typ,id=i,seed=n,arm=k,**z))
        assert p['gap_K']<=p['gap_J']
        if p['reused_J']:
            assert sig['K']==sig['J'] and sha(d/'J-strength.npy')==sha(d/'strength.npy')
        p['same_KF']=int(sig['F']==sig['K'])
        p['same_KJ']=int(sig['J']==sig['K'])
        pairs.append(p);hashes.append(sig)
    return details,pairs,hashes
def ci(vals):
    r=random.Random(6101)
    z=sorted(sum(r.choices(vals,k=len(vals)))/len(vals) for _ in range(10000))
    return z[249],z[9749]
def outcome(diff):
    return 'win' if diff< -1.e-7 else 'loss' if diff>1.e-7 else 'tie'
def aggregate(name,items,arms,metrics):
    ids=sorted(set(x['id'] for x in items))
    scores=[];comparison=[];objects=[]
    if not ids:return scores,comparison,objects
    for i in ids:
        block=[z for z in items if z['id']==i]
        row=dict(group=name,id=i,n=len(block))
        for k in metrics:
            for a in arms:
                key=k+'_'+a
                val=[x[key] for x in block if x[key] is not None]
                row[key]=mean(val) if val else None
        row['stable_KF']=int(all(x['met3r_K']<x['met3r_F']-1e-7 and (x['lpips_K'] is None or x['lpips_K']<x['lpips_F']-1e-7) for x in block))
        row['met_wins']=sum(x['met3r_K']<x['met3r_F']-1e-7 for x in block)
        objects.append(row)
    for k in metrics:
        used=[x for x in objects if x[k+'_A'] is not None]
        sub=[x for x in items if x[k+'_A'] is not None]
        if not sub:continue
        for a in arms:
            scores.append(dict(group=name,objects=len(used),pairs=len(sub),metric=k,arm=a,value=mean(x[k+'_'+a] for x in used)))
        if k not in ('met3r','lpips'):continue
        for a,b in [('K','F'),('K','A'),('K','J'),('J','F'),('F','A')]:
            if b not in arms or a not in arms:continue
            def diff(x):return x[k+'_'+a]-x[k+'_'+b]
            array=[diff(x) for x in used];lo,hi=ci(array)
            freq=Counter(outcome(diff(x)) for x in sub)
            comparison.append(dict(group=name,objects=len(used),pairs=len(sub),metric=k,method=a,baseline=b,delta=mean(array),low=lo,high=hi,wins=freq['win'],ties=freq['tie'],losses=freq['loss'],every=sum(all(outcome(diff(x))=='win' for x in sub if x['id']==r['id']) for r in used)))
    return scores,comparison,objects
def main(strict=True):
    prior=rows(tab/'development42.csv')
    assert len(prior)==len({x['id'] for x in prior})==42
    for r in prior:
        for key in r:
            if '_' in key:r[key]=float(r[key])
    v,p,h=readtrials(strict)
    put('pairs.csv',p);put('views.csv',v);put('hashes.csv',h)
    scores,comp,_=aggregate('development42',prior,'AFK',['met3r','lpips','iou'])
    objects=[]
    for group in ['YCB','GSO','real','synthetic','newscans']:
        z=[r for r in p if (r['collection']==group or (group=='real' and r['collection']!='synthetic') or (group=='newscans' and r['id'] in ['X112','X215','X124','X230']))]
        summ,cmp,obj=aggregate(group,z,'AFJK',['met3r','lpips','overlap','err1'])
        scores.extend(summ);comp.extend(cmp)
        if group in ('YCB','GSO','synthetic'):objects.extend(obj)
    put('summary.csv',scores);put('paired.csv',comp);put('objects.csv',objects)
    for r in comp:
        if r['method']=='K' and r['baseline']=='F':print(r['group'],r['metric'],round(r['delta'],6),r['wins'],r['ties'],r['losses'])
    print(len(p),'complete trials')
if __name__=='__main__':main('--partial' not in sys.argv)
