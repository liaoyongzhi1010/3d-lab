"""Offline descriptive paired analysis. Cases are the units, never individual views."""
from pathlib import Path
import csv,hashlib,json,sys,statistics as st,random,collections,itertools
root,out=map(Path,sys.argv[1:3])
def read(p):return list(csv.DictReader(p.open()))
def save(p,rows):
    with (out/p).open('w') as fp:
        w=csv.DictWriter(fp,list(rows[0]),lineterminator='\n');w.writeheader()
        for r in rows:w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in r.items()})
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def get(f):return json.loads(f.read_text())
def mean(x):return st.mean(list(x))
def bounds(a):
    rng=random.Random(4016)
    vv=sorted(sum(rng.choices(a,k=len(a)))/len(a) for i in range(5000))
    return vv[124],vv[4874]
objs=['W'+str(i) for i in range(112,124)]
focus=['W116','W118']
arms='ABCDGE'
primary=[(c,42) for c in objs]
repeat=[(c,s) for c in focus for s in [42,123,2026]]
extra=[(c,s) for c,s in repeat if s!=42]
paired=primary+extra
cohorts={'primary':primary,'pegs':primary[:4],'backs':primary[4:8],'ladders':primary[8:],
         'repeat':repeat,'W116':repeat[:3],'W118':repeat[3:],'all_conditions':paired}
metrics=['conflict','both','miss','unsupported','unsupported3','iou','fg_ssim','fg_psnr','novel_iou','angle_error','gap_error']
data={};controls=[];provenance=[];vp=[];npanel=[];seen=set()
for c in objs:
    d=root/c
    fit=get(d/'fit.json')
    assert fit['input']==sha(d/'input.png') and fit['depth']==sha(d/'cal.png')
    for fp in sorted(d.glob('*-scores.json')):
        x=get(fp);v=x['summary'];k=v['key'];id=(c,k)
        assert id not in seen and v['obj']==c
        seen.add(id);m=get(d/(k+'.json'));rec=get(d/(k+'-border-field.json'))
        assert v['source']==sha(d/(k+'.png'))==m['rgb']==rec['source']
        assert rec['render']==sha(d/(k+'-border-field.png'))
        assert (d/(k+'-border-alpha.png')).exists() and len(x['views'])==6 and len(x['heldout'])==9
        assert abs(v['conflict']+v['both']+v['miss']-1)<1e-6
        vp.extend(x['views']);npanel.extend(x['heldout'])
        if k[0] in arms and k[1:].isdigit():
            a,s=k[0],int(k[1:])
            assert m['seed']==s and m['steps']==36 and m['reference']==sha(d/'reference.png')
            assert m['input']==sha(d/'input.png')
            if a!='A':assert m['depth']==sha(d/('raw.png' if a in 'BG' else 'cal.png'))
            if a in 'GE':
                assert m['links']==get(d/'links.json')['links'] and m['test']['peer_signal']>0
                assert [t['index'] for t in m['trace'] if t.get('modified',0)]==list(range(3,28))
            if a=='E':assert m['control']==get(d/('D'+str(s)+'.json'))['trace']
            data[c,s,a]=v
            provenance.append(dict(obj=c,seed=s,arm=a,input=m['input'],reference=m['reference'],depth=m.get('depth',''),
                      links=m.get('links',''),rgb=m['rgb'],field=rec['render'],alpha=sha(d/(k+'-border-alpha.png')),
                      steps=m['steps'],changes=25 if a in 'GE' else 0))
        else:
            views=m['missing_views']
            controls.append(dict(obj=c,arm=k,missing=len(views),views=''.join(map(str,views)),**{t:v[t] for t in
                ['openings','truth','exact_views','gap_error','novel_iou','unsupported','angle_error','source']}))
assert len(data)==96 and len(controls)==66 and len(seen)==162
assert set(data)=={(c,s,a) for c,s in paired for a in arms}
for c in focus:
    assert {x['views'] for x in controls if x['obj']==c and x['missing']==3}=={''.join(x) for x in itertools.combinations('123456',3)}
for name,rows in [('views',vp),('novel',npanel)]:
    assert len(read(root/(name+'.csv')))==len(rows)
    save(name+'.csv',rows)
save('controls.csv',controls);save('provenance.csv',provenance)
save('scores.csv',[dict(seed=s,arm=a,**data[c,s,a]) for c,s in paired for a in arms])
save('geometry.csv',read(root/'geometry.csv'))
summary=[];results=[];change=[]
for g,pairs in cohorts.items():
    for a in arms:
        rows=[data[c,s,a] for c,s in pairs]
        summary.append(dict(group=g,arm=a,n=len(rows),**{t:mean(x[t] for x in rows) for t in metrics},
            exact=sum(x['exact_views']==3 for x in rows),view_hits=sum(x['exact_views'] for x in rows)))
    for a,b in [('A','B'),('A','C'),('A','D'),('A','G'),('A','E'),('B','C'),('C','D'),('B','G'),('D','E'),('B','E')]:
        diffs=[]
        for c,s in pairs:
            q,r=data[c,s,a],data[c,s,b]
            z=dict(obj=c,seed=s,base=a,arm=b,**{m:r[m]-q[m] for m in metrics},
               corrected=int(q['exact_views']<3 and r['exact_views']==3),lost=int(q['exact_views']==3 and r['exact_views']<3))
            diffs.append(z)
            if g=='all_conditions':change.append(z)
        more={}
        for k in ['conflict','unsupported','novel_iou','fg_ssim','gap_error']:
            vec=[x[k] for x in diffs];sign=-1 if k in ['conflict','unsupported','gap_error'] else 1
            more[k+'_delta']=mean(vec);more[k+'_wins']=sum(v*sign>0 for v in vec)
            low,high=bounds(vec) if g=='primary' else ('','')
            more[k+'_low']=low;more[k+'_high']=high
        results.append(dict(group=g,base=a,arm=b,n=len(pairs),**more,
            joint=sum(v['conflict']<0 and v['fg_ssim']>=0 and v['novel_iou']>0 for v in diffs),
            direct_joint=sum(v['unsupported']<0 and v['fg_ssim']>=0 and v['novel_iou']>0 for v in diffs),
            corrected=sum(v['corrected'] for v in diffs),lost=sum(v['lost'] for v in diffs)))
save('summary.csv',summary);save('paired.csv',results);save('changes.csv',change)
nsel={(v['obj'],v['key'],v['view'],v['threshold']):v for v in npanel}
sensitivity=[]
for c,s in repeat:
    for a in arms:
        for t in [.35,.5,.65]:
            for area in [40,90,180]:
                vv=[nsel[c,a+str(s),v,t] for v in (1,2,3)]
                sensitivity.append(dict(obj=c,seed=s,arm=a,threshold=t,area=area,
                     gaps='/'.join(str(x['n'+str(area)]) for x in vv),
                     same=sum(x['n'+str(area)]==x['target'+str(area)] for x in vv)))
save('sensitivity.csv',sensitivity)
for row in summary:
    if row['group'] in ['primary','repeat']:print(row['group'],row['arm'],*[round(row[k],4) for k in ['conflict','unsupported','fg_ssim','novel_iou','gap_error','exact']])
