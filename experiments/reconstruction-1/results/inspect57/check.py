"""Offline verification. Optional argument is the raw subfolder of chapter47."""
from pathlib import Path
from statistics import mean
import csv,hashlib,json,sys,random
def read(f):return json.loads(Path(f).read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def rows(f):return list(csv.DictReader(open(f,encoding='utf-8-sig')))
def dump(f,q):
    with open(f,'w') as fp:
        w=csv.DictWriter(fp,fieldnames=q[0],lineterminator='\n')
        w.writeheader()
        w.writerows(q)
sets={g:read(g+'.json') for g in ['dev','test']}
meta=read('generation/samples.json')
sets['generation']=(meta['dev']+' '+meta['scans']+' '+meta['synth']).split()
m={}
for g,ids in sets.items():
    for i in ids:
        d=Path('gen' if g=='generation' else 'data')/i
        r=read(d/'record.json')
        assert r['group']==g and i==r['id'] and r['device']=='NVIDIA RTX A6000'
        assert r['code']==sha('reliability.py') and r['depth_diff']==0
        if g=='generation':assert r['confidence_diff']==0
        if '--arrays' in sys.argv and g!='generation':assert sha(d/'confidence.npz')==r['result']
        m[g,i]=r['input']
    assert len(set(m[g,i] for i in ids))==len(ids)
print('Distinct images',len(set(m.values())), 'matches',[(i,j) for (g,i),a in m.items() for (h,j),b in m.items() if g=='generation' and g!=h and a==b])
raw=next((Path(a) for a in sys.argv[1:] if not a.startswith('--')),None)
hashes=rows('generation/hashes.csv')
assert len(hashes)==169
for r in hashes:
    i=r['id'];k=r['arm']
    if r['group']!='repeat':assert m['generation',i]==r['input']
    if not raw:continue
    d=raw/i
    for key,f in dict(input='input',reference='reference',gt='GT',out=k,depth='swap' if k=='W' else 'raw').items():
        if r[key]:assert sha(d/(f+'.png'))==r[key],(i,k,key)
    if k!='GT':
        config=read(d/(k+'.json'))
        assert config['seed']==int(r['seed']) and config['steps']==36
print('Generation hashes checked' if raw else 'Raw files not supplied',len(hashes))
G={(r['id'],r['arm']):r for r in rows('generation/cases.csv')}
assert len(G)==169
L=rows('generation/views.csv')
assert len(L)==169*6
for (i,k),r in G.items():
    for field in ['met3r','lpips','iou']:
        v=[float(t[field]) for t in L if t['id']==i and t['arm']==k]
        assert len(v)==6 and abs(mean(v)-float(r[field]))<1.e-6,(i,k,field)
def boot(z):
    rng=random.Random(5701);n=len(z)
    s=sorted(sum(rng.choices(z,k=n))/n for _ in range(10000))
    return [mean(z),s[249],s[9749],sum(x>0 for x in z)]
out=[]
for k in 'AFTP':
    q=[G[i,k] for i in sets['generation']]
    out.append(dict(arm=k,n=len(q),**{key:mean(float(r[key]) for r in q) for key in ['met3r','lpips','iou','overlap','err1']}))
print('26 means',[(r['arm'],*(round(r[key],5) for key in ['met3r','lpips','iou'])) for r in out])
dump('generation/overall.csv',out)
pairs=[]
for a,b in ['AF','FT','FP','TP']:
    for key in ['met3r','lpips','iou']:
        z=[float(G[i,b][key])-float(G[i,a][key]) for i in sets['generation']]
        avg,lo,hi,_=boot(z)
        n=sum((x>0 if key=='iou' else x<0) for x in z)
        pairs.append(dict(before=a,after=b,metric=key,delta=avg,lo=lo,hi=hi,wins=n))
dump('generation/overall_pairs.csv',pairs)
res=[]
for gr,ids in sets.items():
    v=rows(gr+'_views.csv')
    if Path('rank_'+gr+'_views.csv').exists():v+=rows('rank_'+gr+'_views.csv')
    keys=sorted(set(r['method'] for r in v))
    s=rows('summary.csv')
    if 'rank' in keys:s+=rows('rank_summary.csv')
    for k in keys:
        rr=[r for r in v if r['method']==k]
        assert len(rr)==len(ids)*6
        case=[r for r in s if r['group']==gr and r['method']==k][0]
        for field in ['auc','auc_surface','auc_mask','good1','good5','valid','gain','coverage']:
            vals=[mean(float(o[field]) for o in rr if o['id']==i and o[field]) for i in ids]
            assert abs(mean(vals)-float(case[field]))<1.e-7
            if field in ['auc','gain','auc_surface']:
                avg,lo,hi,_=boot(vals)
                res.append(dict(group=gr,method=k,metric=field,avg=avg,lo=lo,hi=hi))
dump('intervals.csv',res)
print('All group means match the per-view data.')
