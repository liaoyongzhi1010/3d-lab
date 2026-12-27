"""Reconcile the new R run with the original reference, depth, image IDs and seeds."""
import csv,json,random,statistics,hashlib,sys
from pathlib import Path
def read(f):return json.loads(Path(f).read_text())
def rows(f):return list(csv.DictReader(open(f,encoding='utf-8-sig')))
def dump(f,q):
    with open('generation/'+f+'.csv','w') as fp:
        w=csv.DictWriter(fp,fieldnames=q[0],lineterminator='\n')
        w.writeheader()
        w.writerows(q)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
G={(r['id'],r['arm']):r for r in rows('generation/cases.csv') if r['group']!='repeat'}
base={r['id']:r for r in rows('generation/hashes.csv') if r['arm']=='P' and r['group']!='repeat'}
assert len(base)==26
assert read('rankgen/H05/F.json')['rgb']==next(r['out'] for r in rows('generation/hashes.csv') if r['arm']=='F' and r['id']=='H05')
cases=[];views=[]
for i,r in base.items():
    d=Path('rankgen')/i
    meta=read(d/'R.json');v=read(d/'score_R.json')
    assert meta['rgb']==v['sha'] and v['gt']==r['gt'] and meta['id']==v['id']==i
    assert all(meta[k]==r[k] for k in ['reference','depth','input'])
    assert meta['seed']==int(r['seed'])==v['seed'] and meta['trace']==[13]*36 and meta['arm']==v['arm']=='R'
    if '--png' in sys.argv:assert sha(d/'R.png')==meta['rgb']
    info={k:r[k] for k in ['id','group','object','seed']}
    assert len(v['views'])==6
    for value in ('met3r','lpips','iou','err1','overlap'):
        assert abs(statistics.mean(o[value] for o in v['views'])-v['avg'][value])<1.e-6
    cases.append(dict(**info,arm='R',**v['avg']))
    views.extend(dict(**info,arm='R',**u) for u in v['views'])
    G[i,'R']=cases[-1]
dump('R_cases',cases);dump('R_views',views)
direct=Path('rankgen/H05/score_D.json').exists()
arms='AFTPR'
toward=['AF','FT','FP','FR','TR','PR','AR']
if direct:
    arms+='D'
    toward.extend(['AD','FD','RD'])
    cases=[];views=[]
    for i,r in base.items():
        d=Path('rankgen')/i
        meta=read(d/'D.json');v=read(d/'score_D.json')
        assert meta['rgb']==v['sha'] and v['gt']==r['gt'] and meta['id']==v['id']==i
        assert all(meta[k]==r[k] for k in ['reference','depth','input'])
        assert meta['seed']==int(r['seed'])==v['seed'] and meta['trace']==[13]*36 and meta['arm']==v['arm']=='D'
        assert abs(meta['bounds'][1]-.75)<1.e-6 and meta['script']==sha('direct.py')
        if '--png' in sys.argv:assert sha(d/'D.png')==meta['rgb']
        info={k:r[k] for k in ['id','group','object','seed']}
        assert len(v['views'])==6
        for value in ('met3r','lpips','iou','err1','overlap'):
            assert abs(statistics.mean(o[value] for o in v['views'])-v['avg'][value])<1.e-6
        cases.append(dict(**info,arm='D',**v['avg']))
        views.extend(dict(**info,arm='D',**u) for u in v['views'])
        G[i,'D']=cases[-1]
    dump('D_cases',cases);dump('D_views',views)
stats=[];pairs=[]
for key in ['all','dev','extra','scans','synth']:
    ids=[i for i,r in base.items() if key=='all' or key==r['group'] or (key=='extra' and r['group']!='dev')]
    n=len(ids)
    def val(i,k,t):return float(G[i,k][t])
    for k in arms:
        stats.append(dict(group=key,arm=k,n=n,**{t:statistics.mean(val(i,k,t) for i in ids) for t in ['met3r','lpips','iou','err1','overlap']}))
    for a,b in toward:
        r=dict(group=key,before=a,after=b,n=n,both=sum(all(val(i,b,t)<val(i,a,t) for t in ['met3r','lpips']) for i in ids))
        for t in ['met3r','lpips','iou']:
            z=[val(i,b,t)-val(i,a,t) for i in ids]
            rng=random.Random(5701)
            q=sorted(sum(rng.choices(z,k=n))/n for _ in range(10000))
            for u,w in [('diff',statistics.mean(z)),('lo',q[249]),('hi',q[9749]),('wins',sum(x>0 if t=='iou' else x<0 for x in z))]:r[t+'_'+u]=w
        pairs.append(r)
        if key=='all' and b=='R':print(a,b,r['both'],*[round(r[t],6) for t in ('met3r_diff','lpips_diff','iou_diff','met3r_wins','lpips_wins','iou_wins')])
dump('complete',stats);dump('comparisons',pairs)

old={r['id']:float(r['auc']) for r in rows('generation_cases.csv') if r['method']=='confidence'}
new={r['id']:float(r['auc']) for r in rows('rank_generation_cases.csv')}
transfer=[]
for i in base:
    transfer.append(dict(id=i,auc_C=old[i],auc_R=new[i],delta_auc=new[i]-old[i],
        delta_met3r=val(i,'R','met3r')-val(i,'P','met3r'),delta_lpips=val(i,'R','lpips')-val(i,'P','lpips'),
        delta_iou=val(i,'R','iou')-val(i,'P','iou')))
dump('transfer',transfer)
selected=[r for r in transfer if r['delta_auc']>0]
print('Ranking gain, of these MEt3R improves:',len(selected),sum(r['delta_met3r']<0 for r in selected))

dual=[]
for k in arms[2:]:
    for i in base:
        q=dict(id=i,group=base[i]['group'],object=base[i]['object'],arm=k)
        for t in ['met3r','lpips','iou']:
            for arm in 'AF'+k:q[('method' if arm==k else arm)+'_'+t]=val(i,arm,t)
            q['beat_'+t]=int(all((val(i,k,t)>val(i,x,t) if t=='iou' else val(i,k,t)<val(i,x,t)) for x in 'AF'))
        q['both']=q['beat_met3r']*q['beat_lpips']
        dual.append(q)
    print(k,'beat both baselines',sum(r['arm']==k and r['both'] for r in dual),[r['id'] for r in dual if r['arm']==k and r['both']])
dump('dual',dual)

if direct:
    omit=[]
    for i in base:
        row=dict(omit=i)
        for field in ['met3r','lpips','iou']:
            z=[val(j,'D',field)-val(j,'F',field) for j in base if j!=i]
            row[field]=statistics.mean(z)
        omit.append(row)
    dump('leave_one_out',omit)
