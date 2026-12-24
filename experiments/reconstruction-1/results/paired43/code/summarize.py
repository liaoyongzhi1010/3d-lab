"""Validate paired generations, reproduce the tables without GPU dependencies."""
import sys,json,csv,hashlib,statistics as st,random,os
from pathlib import Path
here=Path(__file__).resolve().parents[1]
prev=Path(os.environ.get("PREV_LOCAL",here.parent/"final42"))
if not prev.exists():prev=here.parent/"02-共享三维引导-六视图对照"
primary="X080 X082 X106 N18 N24 X214 H05 X212 H01 X206 H14 H19 H13 H15".split()
extra="H05s123 H14s123 H05s2026 H14s2026".split()
seats="T10 T10s2718".split()
base=primary+extra
modes="ABNCDRG"
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_text())
def save(label,rows):
    with (here/'tables'/(label+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def avg(a,k):return st.mean(r[k] for r in a)
def corr(a,b):
    u=[x-st.mean(a) for x in a];v=[x-st.mean(b) for x in b]
    return sum(x*y for x,y in zip(u,v))/(sum(x*x for x in u)*sum(y*y for y in v))**.5
partial="--partial" in sys.argv
sc={};byview=[];proof=[];traces=[];regions=[];checks=[]
for i in base+seats:
    new=here/'raw'/i
    old=new if i in seats else prev/'raw'/i
    src=rd(old/'source.json')
    group='T10' if i in seats else 'main' if i in primary else 'repeat'
    gt=digest(old/'GT.png')
    assert digest(old/'input.png')==src['input_sha'] and digest(old/'reference.png')==src['reference_sha']
    assert digest(old/'raw.png')==rd(new/'links.json')['depth']
    assert rd(new/'meta43.json')['source']==src['input_sha']
    if (here/'geometry').is_dir():
        assert digest(here/'geometry'/i/'links.npz')==rd(new/'links.json')['links']
        geo=here/'geometry'/'T10' if i in seats else prev/'geometry'/i.split('s')[0]
        assert digest(geo/'raw.npz')==rd(new/'meta43.json')['raw_sha']
    for m in ('ABCRG' if i in seats else modes):
        p=old if m in 'ABNC' else new
        if not (p/('measure_'+m+'.json')).exists() and partial:continue
        metric=rd(p/('measure_'+m+'.json'));meta=rd(p/(m+'.json'))
        assert metric['gt']==gt and metric['case']==i and metric['key']==m
        assert metric['sha']==meta['rgb']==digest(p/(m+'.png'))
        assert meta['seed']==src['seed'] and meta['steps']==36 and meta['reference']==src['reference_sha']
        if m!='A':
            assert meta['input']==src['input_sha'] and 'A6000' in meta['device']
            assert meta['depth']==digest(old/('opt.png' if m in 'NC' else 'raw.png'))
            if m in 'BDRG':assert meta['scale']==.50
        if m in 'DG':
            assert meta['links']==rd(new/'links.json')['links']
            assert meta['test']['constant_max']<1.e-4 and meta['test']['peer_signal']>1.e-6
            assert len(meta['exchange'])==36
            assert [r['index'] for r in meta['exchange'] if r.get('modified',0)>0]==list(range(3,28))
        if m in 'GR':
            assert meta['weights']==rd(new/'meta43.json')['raw_sha']
            assert len(meta['schedule'])==36 and max(meta['schedule'])==.18
            if (new/'R.json').exists() and (new/'G.json').exists():
                assert rd(new/'R.json')['schedule']==rd(new/'G.json')['schedule']
        key=dict(group=group,id=i,seed=meta['seed'],method=m)
        proof.append(dict(**key,steps=36,ref=src['reference_sha'],depth=meta.get('depth',''),sha=meta['rgb'],gt=gt))
        if m in 'DRG':
            for j in range(36):
                step=meta.get('exchange',[{}]*36)[j]
                traces.append(dict(**key,j=j,extra_scale=meta.get('schedule',[0]*36)[j],exchange=step.get('gain',0),rms=step.get('rms',0),modified=step.get('modified',0)))
        rows=metric['views']
        assert len(rows)==6
        masks=rows if i in seats or m in 'DRG' else rd(old/'audit.json')['by_arm'][m]
        for j,(v,h) in enumerate(zip(rows,masks)):
            assert v['v']==h['v']==j+1 and v['next']==1+(j+1)%6 and 0<v['overlap']<=1
            byview.append(dict(**key,v=v['v'],next=v['next'],met3r=v['met3r'],lpips=v['lpips'],overlap=v['overlap'],visible=h.get('visible',''),attached=h.get('attached',''),pieces=h['pieces']))
        score={k:avg(rows,k) for k in ['met3r','lpips','overlap']}
        assert all(abs(x-metric['means'][k])<1e-7 for k,x in score.items())
        visible=sum(h.get('visible',0) for h in masks)
        coverage=100*sum(h['attached'] for h in masks)/visible if visible else ''
        sc[i,m]=dict(**key,**score,arm_coverage_pct=coverage)
        q=new/('quality_'+m+'.json')
        if q.exists():
            l=rd(q)
            assert l['rgb']==metric['sha'] and l['gt']==gt and abs(st.mean(l['full'])-score['lpips'])<1e-5
            regions.append(dict(**key,**{x:st.mean(l[x]) for x in ['full','union','crop']}))
summary=[];comparison=[];diagnostics=[]
for group,ids in [('main',primary),('repeat',extra),('H05',['H05','H05s123','H05s2026']),('H14',['H14','H14s123','H14s2026']),('T10',seats),('GSO',['X206','X212','X214']),('synthetic',[i for i in primary if i not in ['X206','X212','X214']])]:
    for m in modes:
        if any((i,m) not in sc for i in ids):continue
        a=[sc[i,m] for i in ids];b=[s for s in regions if s['method']==m and s['id'] in ids]
        summary.append(dict(group=group,method=m,n=len(ids),**{k:avg(a,k) for k in ('met3r','lpips','overlap')},
            union_lpips=avg(b,'union') if len(b)==len(ids) else '',crop_lpips=avg(b,'crop') if len(b)==len(ids) else ''))
    for old,new in ('AB','BN','NC','BC','BD','BR','RG','BG','CG','AG'):
        if any((i,new) not in sc or (i,old) not in sc for i in ids):continue
        ds=[[sc[i,new][k]-sc[i,old][k] for i in ids] for k in ['met3r','lpips','overlap']]
        row=dict(group=group,change=old+'->'+new,n=len(ids))
        for k,d in zip(['met3r','lpips','overlap'],ds):
            row[k+'_delta']=st.mean(d);row[k+'_median']=st.median(d)
            row[k+'_down']=sum(v<0 for v in d)
            if group=='main' and k!='overlap':
                r=random.Random(43)
                a=sorted(st.mean(r.choices(d,k=len(d))) for _ in range(5000))
                row[k+'_resample_lo']=a[124];row[k+'_resample_hi']=a[4874]
            else:row[k+'_resample_lo']=row[k+'_resample_hi']=''
        row['both_down']=sum(x<0 and y<0 for x,y in zip(*ds[:2]))
        row['corr_dmet_doverlap']=corr(ds[0],ds[2]) if len(ids)>2 else ''
        comparison.append(row)
        if group=='main':
            for i,dm,dl,do in zip(ids,*ds):diagnostics.append(dict(id=i,change=old+'->'+new,met3r_delta=dm,lpips_delta=dl,overlap_delta=do,both_down=(dm<0 and dl<0)))
if not partial:
    assert len(proof)==136 and len(byview)==816 and len(traces)==58*36
    assert len(regions)==len(sc)
for file,arr in [('cases',list(sc.values())),('summary',summary),('paired',comparison),('effect',diagnostics),('quality',regions),('views',byview),('hashes',proof),('denoising',traces)]:
    save(file,arr)
print(len(sc),'conditions;',len(byview),'directed view pairs,',len(regions),'second quality checks')
for r in comparison:
    if r['group']=='main':print(r['change'],*(round(r[k],6) for k in ['met3r_delta','lpips_delta','met3r_down','lpips_down','both_down','corr_dmet_doverlap']))
