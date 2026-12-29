"""Verify exported A/F fields and summarise strict paired results by object.
python novel77.py [--strict] [--transfer | --side] (no GPU needed).
"""
import hashlib,json,csv,sys,os
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
side='--side' in sys.argv
ext=side or '--transfer' in sys.argv
strict='--strict' in sys.argv
os.chdir(ROOT/('side' if side else 'transfer') if ext else ROOT)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,items):
    with open('novel-'+name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n')
        w.writeheader();w.writerows(items)
def tiles(p):
    return np.stack(np.split(np.asarray(Image.open(p)),6,axis=1))
def mean(group,key):return float(np.mean([x[key] for x in group]))
def aggregate(group,keys):return {key:mean(group,key) for key in keys}
def diffs(d,metrics):
    for m in metrics:d['delta_'+m]=d['F_'+m]-d['A_'+m]
def status(d):
    return dict(front_both=int(d['delta_gen_lpips']<0 and d['delta_met3r']<0),
                final_both=int(d['delta_iou']>0 and d['delta_lpips']<0),
                all_four=int(d['delta_iou']>0 and d['delta_lpips']<0 and d['delta_gen_lpips']<0 and d['delta_met3r']<0))
metrics=['iou','lpips','psnr','union_psnr','miss','extra','iou_64','iou_191']
front=['met3r','gen_lpips','gen_iou','pose_deg']
plan=read('plan.json')
assert len(plan)==(6 if ext else 78)
source={(r['id'],int(r['seed'])):r for r in rows('front/pairs.csv' if ext else 'stage-pairs.csv')}
pairs=[];views=[]
for r in plan:
    i=r['id'];seed=r['seed'];tag=f'{i}-{seed}'
    d=Path('fields')/tag;g=Path('gt')/i;n=Path('novel')/tag/'metrics.json'
    if not n.exists() or not all((d/(a+'-field.json')).exists() for a in 'AF'):
        assert not strict,tag
        continue
    x=read(n);m=read(g/'meta.json');f=source[(i,seed)]
    assert x['script']==sha(ROOT/'score77.py')
    assert x['id']==i and x['seed']==seed and x['angles']==m['angles']
    assert x['gt']==m['rgb']==sha(g/'novel.png') and x['gtmask']==m['mask']==sha(g/'mask.png')
    group=('new_GSO90' if side else 'new_GSO') if ext else ('GSO' if m['asset']['source']=='GSO' else 'synthetic')
    base=dict(id=i,seed=seed,group=group,label=f.get('label',i))
    row=dict(base)
    v6=[dict(base,view=j+1,az=az,el=el) for j,(az,el) in enumerate(x['angles'])]
    b=tiles(g/'mask.png')>127;y=tiles(g/'novel.png')
    for a in 'AF':
        k=a+'_';t=read(d/(a+'-field.json'));t0=read(d/(a+'-input.json'))
        assert r[a][1]==t['source']==t0['source'] and t0['mask']==sha(d/(a+'-masks.png'))
        assert t['arm']==a and t['angles']==m['angles'] and t['ply']==x[a]['ply']
        for v,s in [('poses','-poses.npz'),('render','-field.png'),('alpha','-alpha.png')]:
            assert sha(d/(a+s))==x[a][v]
        assert x[a]['render']==t['render']
        alpha=tiles(d/(a+'-alpha.png'));img=tiles(d/(a+'-field.png'))
        for j,v in enumerate(x[a]['views']):
            assert j+1==v['view']
            for level,mkey in [(127,'iou'),(64,'iou_64'),(191,'iou_191')]:
                z=alpha[j]>level
                assert abs(v[mkey]-(z&b[j]).sum()/(z|b[j]).sum())<1.e-8
            assert abs(v['psnr']+10*np.log10(max(1e-12,np.square((img[j].astype(float)-y[j])/255).mean())))<1.e-7
            v6[j].update({k+l:v[l] for l in metrics})
        assert len(x[a]['views'])==6
        row.update(aggregate(v6,[k+l for l in metrics]))
        row[k+'pose_deg']=t['poses_mean_error_deg']
        for key in front[:-1]:row[k+key]=float(f[k+key.replace('gen_','')])
    for v in v6:diffs(v,metrics)
    views.extend(v6);diffs(row,metrics+front);row.update(status(row));pairs.append(row)
assert pairs and len(pairs)==len({(p['id'],p['seed']) for p in pairs})
objects=[]
for i in sorted({r['id'] for r in pairs}):
    z=[p for p in pairs if p['id']==i];t=z[0]
    o=dict(id=i,group=t['group'],label=t['label'],seeds=len(z))
    o.update(aggregate(z,[a+'_'+m for a in 'AF' for m in metrics+front]))
    diffs(o,metrics+front);o.update(status(o))
    for key in ['front_both','final_both','all_four']:o['n_'+key]=sum(r[key] for r in z)
    objects.append(o)
def summary():
    result=[]
    for group in (['new_GSO90' if side else 'new_GSO'] if ext else ['all','synthetic','GSO']):
        u=[o for o in objects if group=='all' or o['group']==group]
        z=[r for r in pairs if group=='all' or r['group']==group]
        if not u:continue
        n=len(u)
        if not ext:
            order={v['id']:j for j,v in enumerate(rows('stage-objects.csv'))}
            u.sort(key=lambda obj:order[obj['id']])
        boot=np.random.default_rng(7401).integers(0,n,size=(10000,n))
        for k in front+metrics:
            a=mean(u,'A_'+k);f=mean(u,'F_'+k)
            gain=1 if k in ['iou','iou_64','iou_191','gen_iou','psnr','union_psnr'] else -1
            delta=np.array([p['delta_'+k] for p in u])
            l,h=np.quantile(delta[boot].mean(axis=1),[.025,.975])
            result.append(dict(group=group,metric=k,higher=int(gain>0),objects=n,pairs=len(z),A=a,F=f,delta=f-a,lo=l,hi=h,
              wins=sum(p['delta_'+k]*gain>0 for p in z),wins_obj=int((delta*gain>0).sum()),
              win_each_seed=sum(all(p['delta_'+k]*gain>0 for p in z if p['id']==o['id']) for o in u)))
        print(group,len(z),'front+final',Counter((p['front_both'],p['final_both']) for p in z),'obj all seeds front/final/all',
              [sum(o['n_'+k]==o['seeds'] for o in u) for k in ['front_both','final_both','all_four']])
    return result
for nm,arr in [('views',views),('pairs',pairs),('objects',objects),('summary',summary())]:write(nm,arr)
print('Verified',len(pairs),'pairs,',len(views),'paired novel views')
