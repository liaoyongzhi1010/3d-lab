"""Paired evaluation of fixed GS. Run only after all cameras and renders are final."""
import csv,json,os,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from rig82 import align
ROOT=Path(__file__).resolve().parent
BASE=Path(os.getenv("CH3_BASELINE",ROOT.parent/"inspect77"))
GEO=Path(os.getenv("CH3_GEO",ROOT.parent/"inspect80"))
metrics="iou lpips psnr union_psnr miss extra iou_64 iou_191".split()
methods=['FS-old','FS-center','FS-full','GeoLRM','SplatAnything']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,rows):
    with (ROOT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        a=csv.DictWriter(f,fieldnames=list(rows[0]));a.writeheader();a.writerows(rows)
def stat(x):return dict(zip(metrics,map(float,x)))
def join(x):return (x[...,0]>0)&(x[...,1]<0)
def vector(v):return np.array([float(v[k]) for k in metrics])
def run():
    rows=read(BASE/'plan.json');assert len(rows)==78
    ref=defaultdict(list)
    for x in csv.DictReader((GEO/'views.csv').open(encoding='utf-8-sig')):
        ref[x['key'],x['model']].append(x)
    pairs=[];vlist=[];objects=[];audit=[];summary=[];tests=[];results={};ids=[];names={};groups={}
    for r in rows:
        obj=r['id'];seed=r['seed'];tag=obj+'-'+str(seed)
        base=BASE/'fields'/tag;old=read(base/'F-field.json')
        views=ref[tag,'FreeSplatter-O'];label=views[0]['label'];group=views[0]['group']
        if obj not in ids:ids.append(obj)
        names[obj]=label;groups[obj]=group
        gt=read(BASE/'gt'/obj/'meta.json')
        regs,res=align(np.load(base/'F-poses.npz')['camera'])
        lines=[views]
        for t,p in [('center',ROOT/'center'),('full',ROOT)]:
            d=p/'fields'/tag; m=read(d/'F-field.json');s=read(p/'novel'/tag/'metrics.json')
            assert old['ply']==m['ply']==s['F']['ply'] and m['source']==old['source']==r['F'][1]
            assert s['gt']==gt['rgb'] and s['gtmask']==gt['mask'] and s['angles']==m['angles']==old['angles']==gt['angles']
            assert m['input_poses']==sha(base/'F-poses.npz') and m['variant']==t
            assert m['script']==sha(ROOT/'render82.py') and m['alignment']==sha(ROOT/'rig82.py') and s['script']==sha(ROOT/'score82.py')
            for name,key in [('field','render'),('alpha','alpha')]:
                assert m[key]==s['F'][key]==sha(d/('F-'+name+'.png'))
            assert s['F']['poses']==sha(d/'F-poses.npz')
            assert np.allclose(regs[t]['render'],np.load(d/'F-poses.npz')['render'],atol=1e-5)
            lines.append(s['F']['views'])
        lines.extend([ref[tag,'GeoLRM'],ref[tag,'SplatAnything']])
        assert all([int(x['view']) for x in data]==list(range(1,7)) for data in lines)
        a=np.array([[vector(v) for v in data] for data in lines]);assert np.isfinite(a).all()
        results[tag]=a.mean(1)
        rec=dict(key=tag,object=obj,label=label,group=group,seed=seed)
        audit.append(dict(**rec,ply=m['ply'],source=m['source'],old_mean_deg=old['poses_mean_error_deg'],full_mean_deg=m['poses_mean_error_deg'],old_scale=old['scale'],new_scale=m['scale'],support=m['support'],fallback=int(m['fallback']),rgb_rmse=m['replay']['field']['rmse'],alpha_rmse=m['replay']['alpha']['rmse'],rgb_peak=m['replay']['field']['peak'],alpha_peak=m['replay']['alpha']['peak']))
        for method,x in zip(methods,a):
            pairs.append(dict(**rec,method=method,**stat(x.mean(0))))
            vlist.extend(dict(**rec,method=method,view=v+1,**stat(t)) for v,t in enumerate(x))
    assert len(results)==78 and len(ids)==26
    tags=list(results)
    obs=np.stack([np.stack([results[k] for k in tags if k.split('-')[0]==o]) for o in ids])
    assert obs.shape==(26,3,5,8)
    for o,x in zip(ids,obs):
        for method,y in zip(methods,x.mean(0)):
            objects.append(dict(object=o,label=names[o],group=groups[o],method=method,**stat(y)))
    for group in ['all','GSO','synthetic']:
        a=obs[[i for i,o in enumerate(ids) if group=='all' or groups[o]==group]]
        n=len(a)
        for method,t in zip(methods,a.mean((0,1))):summary.append(dict(group=group,pairs=3*n,method=method,**stat(t)))
        picks=np.random.default_rng(314159).integers(n,size=(20000,n))
        for j,k in [(1,0),(2,0),(2,1),(3,2),(4,2)]:
            d=a[:,:,j]-a[:,:,k];av=d.mean(1)
            ci=np.quantile(av[picks,:4].mean(1),[.025,.975],axis=0)
            line=dict(group=group,test=methods[j],base=methods[k],pairs=3*n,both_win=int(join(d).sum()),both_loss=int(join(-d).sum()),iou_win=int((d[...,0]>0).sum()),lpips_win=int((d[...,1]<0).sum()),obj_win=int(join(av).sum()),obj_loss=int(join(-av).sum()),all_seeds_win=int(join(d).all(1).sum()),all_seeds_loss=int(join(-d).all(1).sum()))
            for metric,delta,lo,hi,med in zip(metrics,av.mean(0),*ci,np.median(d,axis=(0,1))):
                for suffix,z in zip(['delta','lo','hi','median_pair'],[delta,lo,hi,med]):line[metric+'_'+suffix]=float(z)
            tests.append(line)
    ordered=sorted(audit,key=lambda t:t['old_mean_deg'])
    for nm,subset in [('lower_half',ordered[:39]),('upper_half',ordered[39:]),('over_10deg',[s for s in ordered if s['old_mean_deg']>10]),('at_most_10deg',[s for s in ordered if s['old_mean_deg']<=10])]:
        a=np.stack([results[x['key']] for x in subset])
        for method,t in zip(methods,a.mean(0)):summary.append(dict(group=nm,pairs=len(a),method=method,**stat(t)))
    for name,table in [('pairs',pairs),('views',vlist),('objects',objects),('audit',audit),('summary',summary),('paired',tests)]:dump(name,table)
    for s in summary:
        if s['group'] in ['all','over_10deg','at_most_10deg']:print(s['group'],s['method'],s['pairs'],np.round(vector(s)[:4],5))
    for s in tests[:5]:print(*list(s.values())[:12],np.round(list(s.values())[12:20],5))
    print('max replay errors',[(k,max(x[k] for x in audit)) for k in ('rgb_rmse','alpha_rmse','rgb_peak','alpha_peak')])
    names=sorted(tags,key=lambda k:results[k][2,0]-results[k][0,0])
    for k in names[:5]+names[-10:]:print(k,np.round((results[k][2]-results[k][0])[:2],4))
if __name__=='__main__':run()
