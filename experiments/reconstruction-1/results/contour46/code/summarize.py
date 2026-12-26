"""Run in the release folder, Python 3.9+. Each case contributes one observation."""
from pathlib import Path
import hashlib,csv,json,random,statistics as st,math,sys
root=Path(__file__).resolve().parents[1]
def peer(repo,local):
    name=root.parent/repo
    return (name if name.exists() else root.parent/local)/'raw'
old=peer('final42','02-共享三维引导-六视图对照')
archive=peer('paired43','03-固定深度与去噪交换')
raw=root/'raw'
tables=root/'tables'
tables.mkdir(exist_ok=True)
ids='H05 T10 X214 H14 X082 H19 X080 N18 X106 N24 X212 X206 H01 H13 H15 H05s123 H14s123 T10s2718 H05s2026 H14s2026'.split()
primary='H05 X214 H14 X082 H19 X080 N18 X106 N24 X212 X206 H01 H13 H15'.split()
conflict='H05 X214 X082 H19 X080 N18 X106 N24 H13'.split()
sweep='H05 X214 X082 H14'.split()
subset={'primary':primary,'conflict':conflict,'repeat':[c for c in ids if c.startswith(('H05s','H14s'))],'stool':['T10','T10s2718'],'sweep':sweep}
checks=('--partial' not in sys.argv)
rd=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,items):
    if not items:return
    with (tables/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(items[0]),lineterminator='\n')
        w.writeheader();w.writerows(items)
hashes=[];cases=[];views=[];controls=[];data={};summary=[];paired=[];delta=[]
labels={'A':'Zero123++','B':'Fixed .50','C':'Confidence .50','D':'Contour .50','F':'Fixed .75','Q':'Contour .75','M':'Matched .50','L':'Fixed .25','U':'Fixed 1.00'}
for i in ids:
    src=(archive if i.startswith('T10') else old)/i
    info=rd(src/'source.json'); seed=info['seed'];gt=sha(src/'GT.png');inp=sha(src/'input.png')
    assert inp==info['input_sha'] and sha(src/'reference.png')==info['reference_sha']
    dep=sha(src/'raw.png');geom=rd(archive/i/'meta43.json')['raw_sha']
    for arm in 'ABCDFQ'+('M' if i in primary else '')+('LU' if i in sweep else ''):
        k='R' if arm=='C' else arm
        loc=src if arm in 'AB' else archive/i if arm=='C' else raw/i
        quality=(archive if arm in 'ABC' else raw)/i/('quality_'+k+'.json')
        if not checks and not quality.exists():continue
        r=rd(loc/(k+'.json')); m=rd(loc/('measure_'+k+'.json')); q=rd(quality)
        rgb=sha(loc/(k+'.png'))
        assert r['seed']==seed and r['reference']==info['reference_sha'] and r['steps']==36
        assert r['rgb']==rgb==m['sha']==q['rgb'] and m['gt']==gt==q['gt']
        if arm!='A':assert r['depth']==dep
        if arm=='B':assert r['scale']==.5
        if arm=='C':assert r['scale']==.5 and len(r['schedule'])==36 and 'exchange' not in r
        if arm in 'CDFQMLU':assert geom==r['weights']
        if arm in 'DFQMLU':
            assert r['base']==dict(D=.5,F=.75,Q=.75,M=.5,L=.25,U=1.)[arm]
            assert r['delta']==(.1 if arm in 'DQM' else 0.)
            assert r['forward_hooks']==(36 if arm in 'DQM' else 0)
            if arm in 'DQM':
                a=r['map']
                assert a['inside_mean']<r['base']<a['edge_mean'] and r['residuals']==[13]
                controls.append(dict(id=i,seed=seed,arm=arm,base=r['base'],delta=r['delta'],seconds=r['seconds'],**{p:a[p] for p in ('edge_cells','inside_cells','edge_mean','inside_mean','minimum','maximum','mean')}))
        prefix=dict(group='primary' if i in primary else 'stool' if i.startswith('T10') else 'repeat',id=i,seed=seed,arm=arm)
        hashes.append(dict(**prefix,source=loc.parent.parent.name,file=k+'.png',rgb=rgb,ref=r['reference'],input=inp,depth=dep if arm!='A' else '',gt=gt,geometry=geom if arm!='A' else ''))
        assert len(m['views'])==len(q['crop'])==6
        for j,t in enumerate(m['views']):
            assert t['v']==j+1 and t['next']==((j+1)%6)+1
            assert abs(t['lpips']-q['full'][j])<1e-4
            views.append(dict(**prefix,view=j+1,next_view=t['next'],met3r=t['met3r'],lpips=t['lpips'],overlap=t['overlap'],union=q['union'][j],crop=q['crop'][j]))
        row={p:st.mean(x[p] for x in views[-6:]) for p in ['met3r','lpips','overlap','union','crop']}
        for p in ('met3r','lpips','overlap'):assert abs(row[p]-m['means'][p])<1e-6
        assert all(math.isfinite(t) for t in row.values())
        cases.append(dict(**prefix,**row));data[i,arm]=row
if checks:
    assert len(primary)==14 and len(cases)==142 and len(views)==852
    assert sha(raw/'H05'/'V.png')==sha(old/'H05'/'B.png')
    for c in primary:
        assert abs(rd(raw/c/'D.json')['map']['mean']-rd(raw/c/'M.json')['map']['mean'])<1e-6
def quantile(d):
    rng=random.Random(461)
    z=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(10000))
    return z[249],z[9749]
for group,sel in subset.items():
    for arm in labels:
        if not all((c,arm) in data for c in sel):continue
        vals={k:st.mean(data[c,arm][k] for c in sel) for k in ('met3r','lpips','overlap','union','crop')}
        summary.append(dict(group=group,arm=arm,label=labels[arm],n=len(sel),**vals))
    for fr,to in ('AB','AD','AF','AQ','BC','BD','CD','BF','FD','FQ','DQ','BM','MD','BU','BL','FU'):
        if not all((c,t) in data for c in sel for t in (fr,to)):continue
        ds=[{p:data[c,to][p]-data[c,fr][p] for p in data[c,fr]} for c in sel]
        both=[d['met3r']<0 and d['lpips']<0 for d in ds]
        row=dict(group=group,change=fr+'->'+to,n=len(ds),joint=sum(both))
        for p in ds[0]:
            x=[d[p] for d in ds]
            row[p+'_delta']=st.mean(x)
            if p=='overlap':continue
            row[p+'_wins']=sum(t<0 for t in x)
            if p in ('met3r','lpips'):
                row[p+'_median']=st.median(x)
                row[p+'_q025'],row[p+'_q975']=quantile(x) if group in ('primary','conflict') else ('','')
        paired.append(row)
        if group in ('primary','repeat','stool'):
            for i,d,w in zip(sel,ds,both):delta.append(dict(group=group,id=i,change=row['change'],**d,both=int(w)))
for k,items in [('hashes',hashes),('controls',controls),('views',views),('cases',cases),('summary',summary),('paired',paired),('delta',delta)]:write(k,items)
print('Verified',len(cases),'grids,',len(views),'views,',len(controls),'weight records')
for r in summary:
    if r['group']=='primary':print(r['arm'],*(round(r[k],5) for k in ('met3r','lpips','overlap','crop')))
for r in paired:
    if r['change'] in ('B->D','F->Q','F->D','M->D'):
        print(r['group'],r['change'],r['met3r_wins'],r['lpips_wins'],r['joint'],round(r['met3r_delta'],5),round(r['lpips_delta'],5))
