"""Compare F backends on complete six-view renders. Bootstrap whole objects, keeping the seeds paired."""
import csv,sys,os
from run80 import *
from gallery80 import subjects
methods=['fs','geo','splat']
names={'fs':'FreeSplatter-O','geo':'GeoLRM','splat':'SplatAnything'}
metrics=['iou','lpips','psnr','union_psnr','miss','extra','iou_64','iou_191']
def write(name,rows):
    with (ROOT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stat(v):
    return dict(zip(metrics,v))
def load(method,r):
    tag=key(r)
    gt=BASE/'gt'/r['id']; d=BASE/'fields'/tag
    ref=read(BASE/'novel'/tag/'metrics.json')
    assert sha(gt/'novel.png')==ref['gt'] and sha(gt/'mask.png')==ref['gtmask']
    if method=='fs':
        t=read(d/'F-field.json')
        assert t['source']==r['F'][1] and t['render']==ref['F']['render']==sha(d/'F-field.png')
        assert sha(d/'F-alpha.png')==ref['F']['alpha'] and t['ply']==ref['F']['ply']
        q=ref['F'];count=t['splats']
    else:
        v=ROOT/method/tag
        t=read(v/'record.json');q=read(v/'scores.json')
        assert r['F'][1]==t['source'] and t['mask']==sha(d/'F-masks.png')
        assert q['gt']==ref['gt'] and q['gtmask']==ref['gtmask'] and t['angles']==ref['angles']
        assert sha(v/'alpha.png')==t['alpha'] and q['record']==sha(v/'record.json')
        assert [sha(v/f'N{i}.png') for i in range(1,7)]==t['render']
        assert t['adapter']==sha(ROOT/(method+'80.py')) and t['script']==sha(ROOT/'run80.py')
        assert q['script']==sha(ROOT/'score80.py')
        count=t['diagnostics']['count']
    assert list(range(1,7))==[x['view'] for x in q['views']]
    nums=np.array([[x[k] for k in metrics] for x in q['views']])
    assert np.isfinite(nums).all() and len(nums)==6
    return nums,dict(gaussians=count,ply_sha256=t['ply'],image_sha256=t['source'])
def both(diff):return (diff[...,0]>0)&(diff[...,1]<0)
def main():
    objs=subjects()
    partial='--partial' in sys.argv
    if partial and not any((ROOT/'splat').glob('*/scores.json')):methods.pop()
    rows=[];pairs=[];group={};items={}
    for tag,(r,label) in objs.items():
        if partial and not all((ROOT/m/tag/'scores.json').exists() for m in methods[1:]):continue
        i=r['id'];group[i]='GSO' if read(BASE/'gt'/i/'meta.json')['asset']['source']=='GSO' else 'synthetic'
        sample=[]
        for m in methods:
            x,meta=load(m,r)
            info=dict(key=tag,object=i,label=label,group=group[i],seed=r['seed'],model=names[m])
            for j,values in enumerate(x):rows.append(dict(**info,view=j+1,**stat(values)))
            pairs.append(dict(**info,**stat(x.mean(0)),**meta))
            sample.append(x.mean(0))
        items.setdefault(i,[]).append(np.array(sample))
    print(len(items),'objects',len(pairs)//len(methods),'matched sets')
    if partial:
        for m,v in zip(methods,np.mean(sum(items.values(),[]),axis=0)): print(m,v[:4])
        return
    assert len(items)==26 and all(len(z)==3 for z in items.values()) and list(group.values()).count('GSO')==9
    write('views',rows);write('pairs',pairs)
    object_rows=[];summary=[];comparisons=[]
    for i,arr in items.items():
        for m,v in zip(methods,np.mean(arr,0)):
            object_rows.append(dict(object=i,group=group[i],model=names[m],**stat(v)))
    write('objects',object_rows)
    for g in ['all','synthetic','GSO']:
        a=np.stack([items[i] for i in items if g=='all' or group[i]==g])
        n=len(a); picks=np.random.default_rng(314159).integers(n,size=(20000,n))
        for m,v in zip(methods,a.mean((0,1))):
            line=dict(group=g,model=names[m],objects=n,pairs=n*3,**stat(v))
            summary.append(line); print(g,names[m],np.round(v[:4],5))
        for j,k in [(1,0),(2,0),(1,2)]:
            d=a[:,:,j]-a[:,:,k];avg=d.mean(1)
            ci=np.quantile(avg[picks,:4].mean(1),[.025,.975],axis=0)
            stats=dict(group=g,test=names[methods[j]],base=names[methods[k]],pairs=3*n,
                iou_win=int((d[:,:,0]>0).sum()),lpips_win=int((d[:,:,1]<0).sum()),
                both_win=int(both(d).sum()),both_loss=int(both(-d).sum()),objects=n,
                object_both_win=int(both(avg).sum()),object_both_loss=int(both(-avg).sum()),
                all_seeds_win=int(both(d).all(1).sum()),all_seeds_loss=int(both(-d).all(1).sum()))
            if g=='all': print(stats)
            for col,delta in enumerate(avg.mean(0)[:4]):
                for s,v in zip(('diff','lo','hi'),(delta,*ci[:,col])):stats[metrics[col]+'_'+s]=v
            comparisons.append(stats)
    write('summary',summary);write('paired',comparisons)
if __name__=='__main__':main()
