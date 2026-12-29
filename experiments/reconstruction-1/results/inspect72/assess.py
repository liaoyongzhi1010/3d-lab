"""Evaluation only. All variants are frozen before any GT is read."""
from prepare import here,project,read,sha,np,root,render_arrays,allE,allK,Image,encode,PILOT
import csv,os
def save(name,rows):
    with (here/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def target(i):
    folder=project/'inspect69/conditions'/i
    m=read(folder/'meta.json')
    assert sha(folder/'O.png')==m['O']
    img=np.asarray(Image.open(folder/'O.png').convert('RGBA')).reshape(3,320,2,320,4).transpose(0,2,1,3,4).reshape(6,320,320,4)
    lo,hi=np.array([v['O_range'] for v in m['views']]).T
    return np.where(img[...,3],lo[:,None,None]+(hi-lo)[:,None,None]*img[...,0]/255.,0)
def gt_metrics(item):
    i=item['id'];d=here/'conditions'/i
    m=read(d/'meta.json')
    assert sha(here/'prepare.py')==m['code']
    origin=next(root.glob(f'07-*/raw/{i}/gs_raw.npz'),None) or next(root.glob(f'02-*/geometry/{i}/gs_raw.npz'))
    assert sha(origin)==m['gs']
    with np.load(origin) as gs:x,q,s,o=[gs[k] for k in ('xyz','rotation','scale','opacity')]
    z,a=render_arrays(x,q,s,o,allE,allK)
    src=np.load(d/'src.npz')
    assert np.array_equal(src['source'],z[0])
    sources=dict(F=z[0],G=src['plain'],B=src['fixed_step'],U=src['unscreened'],P=src['corrected'],M=src['mono'])
    depths=dict(F=z[1:])
    row=dict(id=i,label=item['label'],B_moved=m['B_stats']['count'],P_moved=m['P_stats']['count'],U_moved=m['U_stats']['count'])
    row['G_moved']=m['G_stats']['count']
    for arm in 'GBUP':
        assert sha(d/(arm+'.png'))==m[arm]
        edit=np.load(d/(arm+'-edit.npz'))
        xx=x.copy();ss=s.copy();idx=edit['index'];xx[idx]=edit['xyz'];ss[idx]=edit['scale']
        z1,a1=render_arrays(xx,q,ss,o,allE,allK)
        assert np.array_equal(z1[0],sources[arm]) and np.array_equal(z1[1:],np.load(d/(arm+'-rays.npz'))['depth'])
        if len(idx):assert np.array_equal(np.asarray(Image.open(d/(arm+'.png'))),encode(z1[1:],a1[1:],.5))
        depths[arm]=z1[1:]
    true_s=np.load(here/'source_truth'/(i+'.npz'))['depth']
    true_t=target(i)
    common_s=(true_s>0)&np.logical_and.reduce([v>0 for v in sources.values()])
    common_t=(true_t>0)&np.logical_and.reduce([v>0 for v in depths.values()])
    row['source_coverage']=float(common_s.sum()/(true_s>0).sum())
    row['target_coverage']=float((common_t.sum((1,2))/(true_t>0).sum((1,2))).mean())
    for tag,arr in sources.items():row[tag+'_source_mae']=float(np.abs(arr-true_s)[common_s].mean())
    for tag,arr in depths.items():
        row[tag+'_target_mae']=float(np.mean([np.abs(g-d)[m].mean() for d,g,m in zip(arr,true_t,common_t)]))
        row[tag+'_iou']=float(np.mean([((g>0)&(d>0)).sum()/((g>0)|(d>0)).sum() for d,g in zip(arr,true_t)]))
    pr=src['proposal']
    # Use signed raw geometric correction request, independent of GT. No score if no votes.
    use=(np.abs(pr)>0)&common_s
    row['proposal_pixels']=int(use.sum())
    row['direction_precision']=float(((true_s-src['source'])*pr>0)[use].mean()) if use.any() else ''
    row['correction_improves']=float((np.abs(true_s-src['source']-pr)<np.abs(true_s-src['source']))[use].mean()) if use.any() else ''
    return row
def compare(rows,tag,fields):
    res=[]
    for name,pairs in fields:
        for a,b in pairs:
            x,y=np.array([[r[arm+'_'+name] for r in rows] for arm in [a,b]])
            delta=y-x
            lo,hi=np.quantile(np.random.default_rng(7201).choice(delta,(10000,len(rows))).mean(1),[.025,.975])
            signed=delta if name!='iou' else -delta
            res.append(dict(field=name,ref=a,variant=b,n=len(delta),base=x.mean(),changed=y.mean(),delta=delta.mean(),lo=lo,hi=hi,better=int((signed<0).sum()),equal=int((signed==0).sum()),worse=int((signed>0).sum())))
    save(tag+'-summary.csv',res)
    for r in res:print(r['field'],r['ref'],r['variant'],r['n'],*[round(r[k],7) for k in ('base','changed','delta','lo','hi')],*[r[k] for k in ('better','equal','worse')])
def main():
    plan=read(here/'plan.json')
    rows=[gt_metrics(t) for t in plan if (here/'conditions'/t['id']/'meta.json').exists()]
    save('geometry.csv',rows)
    tests=['FG','FB','FU','FP','GB','GU','BP','UP']
    compare(rows,'geometry',[('source_mae',['FM']+tests),('target_mae',tests),('iou',tests)])
    for f in ['source_coverage','target_coverage','direction_precision','correction_improves']:
        v=[r[f] for r in rows if r[f]!='']
        print(f,len(v),np.mean(v))
    print('P moved',sum(r['P_moved']>0 for r in rows))
if __name__=='__main__':main()
