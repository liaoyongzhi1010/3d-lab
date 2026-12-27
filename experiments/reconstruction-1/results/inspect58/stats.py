"""Check labels and hashes. Recompute paired deltas at object level. No training."""
import json,hashlib,random,csv,sys
from pathlib import Path
from statistics import mean,median
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def dump(f,q):
    with open(f+'.csv','w') as w:
        out=csv.DictWriter(w,fieldnames=list(q[0]),lineterminator='\n');out.writeheader();out.writerows(q)
def check(view,r):
    assert len(view)==6
    for k in cols:assert abs(mean(float(x[k]) for x in view)-float(r[k]))<1e-6
def interval(z):
    rng=random.Random(5801)
    q=sorted(sum(rng.choices(z,k=len(z)))/len(z) for _ in range(10000))
    return q[249],q[9749]
sam=read('samples.json')
groups={k:sam[k].split() for k in ['dev','scans','synth']}
groups['extra']=groups['scans']+groups['synth']
ids=groups['all']=groups['dev']+groups['extra']
assert len(ids)==26 and len(set(ids))==26
cols=['met3r','lpips','iou','overlap','err1']
meta=['id','group','object','seed','arm']
base=[r for r in rows('reference/cases.csv')+rows('reference/D_cases.csv') if r['id'] in ids and r['arm'] in ['A','F','D']]
vref=[r for r in rows('reference/views.csv')+rows('reference/D_views.csv') if r['id'] in ids and r['arm'] in ['A','F','D']]
h={(r['id'],r['arm']):r for r in rows('reference/hashes.csv')}
assert len(base)==78 and len(vref)==468
G={(r['id'],r['arm']):r for r in base}
for (i,a),r in G.items():check([v for v in vref if v['id']==i and v['arm']==a],r)
assert read('data/X082/fixed.json')['rgb']==h['X082','F']['out']
strength={r['id']:r for r in rows('old_strength.csv')}
checks=[]
arms='AFDE'
trials=[('E','data','scores','gate.py','infer.py')]
if '--k' in sys.argv:
    trials.append(('K','confirm','scoreK','support.py','infer_k.py'))
    arms+='K'
for group,directory,metrics,impl,infer in trials:
    for i in ids:
        d=Path(directory)/i; f=h[i,'F'];q=read(d/'prep.json');r=read(d/(group+'.json'))
        u=read(Path(metrics)/i/('score_'+group+'.json'))
        assert r['id']==u['id']==i and r['arm']==u['arm']==group and r['trace']==[13]*36
        assert r['prep']==sha(d/'prep.json') and q['code']==sha(Path(impl)) and r['code']==sha(Path(infer))
        assert r['device']=='NVIDIA RTX A6000'
        assert r['seed']==q['seed']==int(f['seed'])==u['seed']
        assert r['input']==f['input'] and r['reference']==f['reference'] and f['depth']==q['raw']==r['depth']
        assert q['A']==h[i,'A']['out'] and u['gt']==f['gt'] and u['sha']==r['rgb']
        if '--png' in sys.argv:assert sha(d/(group+'.png'))==u['sha']
        assert r['diff']==(u['sha']!=f['out'])
        info={x:G[i,'F'][x] for x in meta}
        info['arm']=group
        check(u['views'],u['avg'])
        G[i,group]={**info,**u['avg']}
        vref.extend([{**info,**v} for v in u['views']])
        checks.append(dict(arm=group,id=i,changed=int(r['diff']),gap_px=sum(q['gaps']),cells=sum(q['affected']),seconds=r['seconds'],old_mad=float(strength[i]['pool_mad']),E_affected_ratio=float(strength[i]['offnew'])))
dump('gate_stats',checks)
dump('cases',[{k:G[i,a][k] for k in meta+cols} for i in ids for a in arms])
dump('views',[{k:v[k] for k in meta+['v']+cols} for v in vref])
val=lambda i,a,k:float(G[i,a][k])
def wins(i,a,b,k):return int((val(i,b,k)-val(i,a,k))*(1 if k=='iou' else -1)>1.e-7)
out=[]
for i in ids:
    r={k:G[i,'F'][k] for k in meta[:-1]}
    for k in cols[:3]:
        for a in arms:r[k+'_'+a]=val(i,a,k)
        r[k+'_EF']=val(i,'E',k)-val(i,'F',k)
    for a in 'AFD':r['both_vs_'+a]=min(wins(i,a,'E',k) for k in cols[:2])
    r['dual']=min(r['both_vs_A'],r['both_vs_F'])
    if 'K' in arms:
        for k in cols[:3]:r[k+'_KF']=val(i,'K',k)-val(i,'F',k)
        for a in 'AFD':r['K_both_vs_'+a]=min(wins(i,a,'K',k) for k in cols[:2])
        r['K_dual']=min(r['K_both_vs_A'],r['K_both_vs_F'])
    out.append(r)
dump('delta',out)
summary=[];pairs=[]
for g,which in groups.items():
    for a in arms:
        summary.append(dict(group=g,n=len(which),arm=a,**{k:mean(val(i,a,k) for i in which) for k in cols}))
    for a,b in ['AF','FE','AE','DE']+(['FK','AK','DK','EK'] if 'K' in arms else []):
        p=dict(group=g,n=len(which),before=a,after=b,both=sum(all(wins(i,a,b,k) for k in cols[:2]) for i in which))
        for k in cols[:3]:
            z=[val(i,b,k)-val(i,a,k) for i in which];lo,hi=interval(z)
            p.update({k+'_'+key:u for key,u in [('delta',mean(z)),('median',median(z)),('lo',lo),('hi',hi),('win',sum(wins(i,a,b,k) for i in which)),('tie',sum(abs(t)<=1.e-7 for t in z))]})
        pairs.append(p)
dump('summary',summary);dump('paired',pairs)
print('Matched cases',len(out),len(vref),'views','changed',sum(r['changed'] for r in checks))
print('Both vs A & F',[r['id'] for r in out if r['dual']])
if '--repeat-k' in sys.argv:assert '--extra' in sys.argv and '--k' in sys.argv
if '--extra' in sys.argv:
    dups=[];shots=[]
    for i in ['X082','N10','N24']:
        for n in [42,123,2026]:
            d=Path('extra')/(i+'-'+str(n))
            for a in (('AFEJ' if n==42 else 'AFE')+('K' if '--repeat-k' in sys.argv else '')):
                d=Path('repeatK' if a=='K' else 'extra')/(i+'-'+str(n))
                if a=='K':
                    m=read(d/'mask.json')
                    assert m['seed']==n
                    if n==42:assert m['strength']==read('confirm/'+i+'/prep.json')['strength'] and m['A']==h[i,'A']['out']
                    else:assert m['strength']==read(d/'K.json')['strength'] and m['A']==read('extra/'+i+'-'+str(n)+'/A.json')['rgb']
                if n==42 and a!='J':v=G[i,a]
                else:
                    r=read(d/('score_'+a+'.json'));q=read(d/(a+'.json'))
                    assert r['sha']==q['rgb'] and q['seed']==r['seed']==n
                    assert q['reference']==h[i,'F']['reference'] and r['gt']==h[i,'F']['gt']
                    if a!='A':assert q['depth']==h[i,'F']['depth']
                    if '--png' in sys.argv:assert r['sha']==sha(d/(a+'.png'))
                    check(r['views'],r['avg']);v=r['avg']
                    shots.extend([dict(id=i,seed=n,arm=a,**t) for t in r['views']])
                dups.append(dict(id=i,seed=n,arm=a,**{k:v[k] for k in cols}))
    dump('repeats',dups);dump('extra_views',shots)
    print('Additional scored sets',len(shots)//6)
    if '--repeat-k' in sys.argv:
        q={(r['id'],r['seed'],r['arm']):r for r in dups}
        counts=[]
        for i in ['X082','N10','N24']:
            per=[]
            for n in [42,123,2026]:
                per.append([int(float(q[i,n,'K'][k])<float(q[i,n,'F'][k])-1e-7) for k in cols[:2]])
            counts.append(dict(id=i,seeds=len(per),met3r=sum(w[0] for w in per),lpips=sum(w[1] for w in per),both=sum(min(w) for w in per)))
        dump('repeat_wins',counts)
