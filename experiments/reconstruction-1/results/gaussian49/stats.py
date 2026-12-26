"""Validate paired pictures and report per-object means, before any filtering."""
import sys,os,csv,json,math,random,statistics as st,hashlib
from pathlib import Path

old=Path(sys.argv[1]) if len(sys.argv)>1 and not sys.argv[1].startswith("--") else (Path('../chapter47') if Path('../chapter47').exists() else Path('../07-第三章实验总览与补充验证'))
os.chdir(Path(__file__).resolve().parent)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(n,rows):
    with open(n,'w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
s=read(old/'samples.json')
groups={'dev':s['dev'].split(),'extra':(s['scans']+' '+s['synth']).split(),'conflict':s['conflict'].split()}
metrics=['met3r','lpips','iou','overlap','err1']
data={};cases=[];summary=[];paired=[]
groups['all']=groups['dev']+groups['extra']
pilot=['N10','X082','N18','H05']
groups['pilot']=pilot
geo={(r['id'],r['arm']):r for r in csv.DictReader(open('outputs/geometry.csv'))}
geom=[];views=[];summary_g=[]
arms='AFO' if '--first' in sys.argv else 'AFOR'
for i in groups['dev']+groups['extra']:
    d=Path('outputs')/i;r=old/'raw'/i
    a=read(r/'source.json')
    for key in arms+('GU' if i in pilot and '--pilot' in sys.argv else ''):
        root=r if key in 'AF' else d
        q=read(root/('score_'+key+'.json'))
        rec=read(root/(key+'.json'))
        assert q['sha']==rec['rgb']==sha(root/(key+'.png')) and q['gt']==sha(r/'GT.png')
        assert q['seed']==a['seed']==rec['seed'] and len(q['views'])==6 and rec['reference']==sha(r/'reference.png')
        for k in metrics:assert abs(st.mean(v[k] for v in q['views'])-q['avg'][k])<1.e-6
        assert rec['steps']==36 and read(r/'F.json')['input']==sha(r/'input.png')
        if key in 'GU':
            rc=read(d/'risk.json')
            assert rec['risk']==rc['risk'] and rec['depth']==sha(r/'raw.png')
            if (d/'risk.npz').exists():assert rc['risk']==sha(d/'risk.npz')
        if key in 'OR':
            md=read(d/(key+'_d.json'))
            assert rec['depth']==sha(d/(key+'_d.png'))==md['sha'] and rec['base']==.75
            assert md['orig']==sha(r/'raw.png') and md['input']==sha(r/'input.png')
            if Path('fields').exists():
                assert md['field']==sha(Path('fields')/(i+'.npz'))
                assert md['patch']==sha(d/(key+'_opacity.npz'))
            assert md['source_after']>=md['source_before']-(.001 if key=='O' else 0)-1.e-6
        if key in 'FOR':
            md=read(d/(('O' if key=='F' else key)+'_d.json'))
            geom.append(dict(**geo[i,key],conflict=md['before' if key=='F' else 'after'],source=md['source_before' if key=='F' else 'source_after'],
                lost=0 if key=='F' else md['lost'],gained=0 if key=='F' else md['gained'],affected=0 if key=='F' else md['affected']))
        views.extend(dict(id=i,arm=key,seed=a['seed'],**v) for v in q['views'])
        data[i,key]=q['avg']
        cases.append(dict(group='dev' if i in groups['dev'] else 'extra',id=i,seed=a['seed'],arm=key,**q['avg']))
for g,ids in groups.items():
    keys=arms+('GU' if g=='pilot' and '--pilot' in sys.argv else '')
    for key in keys:
        if key in 'FOR':
            v=[x for x in geom if x['id'] in ids and x['arm']==key]
            summary_g.append(dict(group=g,n=len(ids),arm=key,**{k:st.mean(float(x[k]) for x in v) for k in ['conflict','source','iou','mae','rmse','common_coverage']}))
        summary.append(dict(group=g,n=len(ids),arm=key,**{k:st.mean(data[i,key][k] for i in ids) for k in metrics}))
    for a,b in [(a,b) for b in keys[1:] for a in ('A','F') if a!=b]+([('U','G')] if 'G' in keys else []):
        out=dict(group=g,n=len(ids),base=a,new=b,joint=sum(all(data[i,b][k]<data[i,a][k] for k in metrics[:2]) for i in ids))
        for k in metrics:
            v=[data[i,b][k]-data[i,a][k] for i in ids]
            out[k+'_mean']=st.mean(v)
            out[k+'_wins']=sum((t>0 if k in ('iou','overlap') else t<0) for t in v)
            out[k+"_ties"]=v.count(0.)
            if k in metrics[:2]:
                rng=random.Random(481)
                boot=sorted(sum(rng.choices(v,k=len(ids)))/len(ids) for _ in range(10000))
                out[k+'_lo']=boot[249];out[k+'_hi']=boot[9749]
        paired.append(out)
assert len(cases)==26*len(arms)+(8 if '--pilot' in sys.argv else 0)
assert len(views)==len(cases)*6
for name,rows in [('views.csv',views),('geometry.csv',geom),('geometry_means.csv',summary_g)]:write(name,rows)
for n,v in [('generated.csv',cases),('summary.csv',summary),('paired.csv',paired)]:
    if v:write(n,v)
for r in summary:print(r['group'],r['arm'],*[round(r[k],5) for k in metrics])
for r in paired:
    if r['group'] in ['dev','extra','all','pilot']:print(r['group'],r['base'],r['new'],*[r[k] for k in ['joint','met3r_wins','lpips_wins']],*[round(r[k],6) for k in ['met3r_mean','met3r_lo','met3r_hi','lpips_mean','lpips_lo','lpips_hi']])

wins=[]
for i in groups['all']:
    for k in 'OR':
        if (i,k) not in data:continue
        d=dict(id=i,arm=k)
        for b in 'AF':
            for m in metrics[:2]:d[m+'_minus_'+b]=data[i,k][m]-data[i,b][m]
        d['wins_all_four']=int(all(v<0 for v in list(d.values())[2:]))
        wins.append(d)
write('both_baselines.csv',wins)
