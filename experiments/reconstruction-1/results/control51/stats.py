"""Disagreement-only versus fixed, previous joint, and optional matched mean control."""
import csv,hashlib,json,statistics as st,random,sys
from pathlib import Path
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(f,rows):
    with open(f,'w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
old=Path(sys.argv[1]) if len(sys.argv)>1 else (Path('../chapter47') if Path('../chapter47').exists() else Path('../07-第三章实验总览与补充验证'))
prev=Path(sys.argv[2]) if len(sys.argv)>2 else (Path('../control50') if Path('../control50').exists() else Path('../10-ControlNet分歧引导-26例对比'))
s=read(Path('samples.json'))
groups={'dev':s['dev'].split(),'extra':(s['scans']+' '+s['synth']).split(),'conflict':s['conflict'].split()}
ids=groups['dev']+groups['extra']
assert len(set(ids))==len(ids)==26
groups['all']=ids
has_u=all((Path('raw')/i/'score_U.json').exists() for i in ids)
arms='AFLD'+('U' if has_u else '')
data={};cases=[];views=[];summary=[];pairs=[];diff=[];leave=[]
metrics=['met3r','lpips','overlap','iou','err1']
for i in ids:
    d=Path('raw')/i;src=old/'raw'/i
    ref=read(src/'source.json')
    f=read(src/'F.json')
    assert sha(src/'raw.png')==f['depth'] and sha(src/'input.png')==f['input']
    assert f['reference']==sha(src/'reference.png')==ref['reference_sha']
    if i=='X082':
        assert sha(d/'Z.png')==sha(src/'F.png')==read(d/'Z.json')['rgb']
    for k in arms:
        loc=src if k in 'AF' else prev/'raw'/i if k=='L' else d
        meta=read(loc/(k+'.json')); q=read(loc/('score_'+k+'.json'))
        assert q['id']==i and q['sha']==meta['rgb']==sha(loc/(k+'.png')) and q['gt']==sha(src/'GT.png')
        assert meta['seed']==q['seed']==ref['seed'] and meta['reference']==f['reference'] and meta['steps']==36
        assert len(q['views'])==6 and q['arm']==meta['arm']==k
        if k in 'DU':
            assert meta['maps']==read(d/'D.json')['maps']
            if (d/'maps.npz').exists():assert sha(d/'maps.npz')==meta['maps']
            assert meta['depth']==f['depth'] and meta['input']==f['input'] and meta['weights']==f['weights']
            assert meta['code']==sha(Path('generate.py')) and meta['probes']==[5,11,17,23] and meta['base']==.75
        for m in metrics:assert abs(st.mean(v[m] for v in q['views'])-q['avg'][m])<1e-6
        common=dict(group='dev' if i in groups['dev'] else 'extra',id=i,seed=q['seed'],arm=k)
        data[i,k]=q['avg']
        cases.append(dict(**common,**q['avg']))
        views.extend(dict(**common,**v) for v in q['views'])
    new=read(d/'D.json')
    v=dict(id=i,name=s['names'][i],group=common['group'],seed=f['seed'],D_sec=new['seconds'])
    if has_u:
        u=read(d/'U.json')
        v['max_mean_error']=max(abs(x-y) for a,b in zip(new['means'],u['means']) for x,y in zip(a,b))
        assert v['max_mean_error']<1e-6
    for b in arms.replace('D',''):
        for k in metrics[:2]:v[k+'_D_minus_'+b]=data[i,'D'][k]-data[i,b][k]
    v['better_F_both']=int(all(data[i,'D'][m]<data[i,'F'][m] for m in metrics[:2]))
    v['better_A_F_both']=int(all(data[i,'D'][m]<data[i,b][m] for b in 'AF' for m in metrics[:2]))
    diff.append(v)
for g,ii in groups.items():
    for a in arms:
        summary.append(dict(group=g,n=len(ii),arm=a,**{m:st.mean(data[i,a][m] for i in ii) for m in metrics}))
    for a,b in [('A','F'),('A','D'),('F','L'),('F','D'),('L','D')]+([('F','U'),('U','D')] if has_u else []):
        v=dict(group=g,n=len(ii),base=a,new=b,both=sum(all(data[i,b][m]<data[i,a][m] for m in metrics[:2]) for i in ii))
        for m in metrics[:2]:
            x=[data[i,b][m]-data[i,a][m] for i in ii]
            rng=random.Random(5001)
            boot=sorted(sum(rng.choices(x,k=len(ii)))/len(ii) for _ in range(10000))
            v[m+'_mean']=st.mean(x);v[m+'_lo']=boot[249];v[m+'_hi']=boot[9749]
            v[m+'_wins']=sum(t<0 for t in x);v[m+'_ties']=x.count(0.)
        pairs.append(v)
for i in ids:
    leave.append(dict(omitted=i,**{m:st.mean(data[j,'D'][m]-data[j,'F'][m] for j in ids if j!=i) for m in metrics[:2]}))
for n,rows in [('scores',cases),('views',views),('summary',summary),('paired',pairs),('delta',diff),('leave_one_out',leave)]:
    write(n+'.csv',rows)
assert len(cases)==26*len(arms) and len(views)==156*len(arms)
for r in summary:print(r['group'],r['arm'],*[round(r[k],6) for k in metrics[:3]])
for p in pairs:
    if p['new']=='D' and (p['base']=='F' or p['group']=='all'):print(p)
print('vs both',[r['id'] for r in diff if r['better_A_F_both']])
for k in ['D_sec']:print(k,st.mean(x[k] for x in diff),max(x[k] for x in diff))
for k in metrics[:2]:print(k,'LOO',min(x[k] for x in leave),max(x[k] for x in leave))
