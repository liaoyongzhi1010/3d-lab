"""Offline paired analysis of same masks, with spatial blocks and frame IDs retained."""
from detail20_run import rows,base,paths
from detail20_ref import methods,digest,aux
from detail20_score import evaluate,sheet
from region500_metrics import dump,cuts,load,read
import numpy as np,json,cv2,sys
from pathlib import Path
from PIL import Image
def pair(t,main):
    data=load(base/(t+'_scenes.csv'))
    paired=[];wins=[]
    for key,rs in cuts(data,['view','region']):
        ids=sorted(set(q['scene'] for q in rs))
        v={(a['scene'],a['group']):a for a in rs}
        assert len(rs)==len(ids)*len(methods())
        for i in ids:assert len({v[i,g]['pixels'] for g in methods()})==1
        index=np.random.default_rng(123).integers(len(ids),size=(10000,len(ids)))
        win=np.zeros((len(ids),3),dtype=int)
        for g in ['W','Uniform','Equal144']:
            for j,m in enumerate(['psnr','ssim','lpips','f1']):
                d=np.array([float(v[i,main][m])-float(v[i,g][m]) for i in ids])
                a,b=np.quantile(d[index].mean(1),[.025,.975])
                good=d*(-1 if m=='lpips' else 1)>0
                if j<3 and g!='Equal144':win[:,j]+=good
                paired.append(dict(**key,method=main,baseline=g,metric=m,n=len(ids),delta=d.mean(),lo=a,hi=b,wins=int(good.sum())))
        for i,k in enumerate(ids):
            wins.append(dict(**key,scene=k,n=v[k,main]['n'],method=main,psnr=win[i,0],ssim=win[i,1],lpips=win[i,2],all_three=int((win[i]==2).all())))
    dump(base/(t+'_paired.csv'),paired)
    dump(base/(t+'_wins.csv'),wins)
def power(im):
    im=im.astype('f')/255
    return np.abs(im-cv2.GaussianBlur(im,(0,0),2)).mean(2)
def energy():
    rowsA=[];cost=[];cov=[];continuity=[]
    for r in rows():
        k=r['scene'];d=base/k
        mask=np.load(d/'sweep/24.npz')['unseen']
        h=np.load(d/'mask.npz')['unseen']
        a=np.load(d/'sweep/poses.npz')
        reg=np.zeros_like(h)
        reg[r['y']:r['y']+120,r['x']:r['x']+160]=True
        for g in ['GT']+methods():
            im=read(d/(g+'.png'))
            P=power(im)
            for name,m in [('box',reg),('unseen',h)]:
                rowsA.append(dict(n=r['n'],scene=k,group=g,region=name,energy=P[m].mean()))
        for filename in ['first','anchor']:
            rec=json.loads((d/(filename+'.json')).read_text())
            for name,v in rec['counts'].items():cov.append(dict(n=r['n'],scene=k,group=name,added=v['added'],coverage=v['coverage'],contribution=v.get('mean',v.get('mean_contribution')),visible=v.get('visible',v.get('visible_change'))))
        _,b,_,_,_,_=paths(r['n'],False)
        for name,fn in [('center',b/'A.json'),('wide',base/'init'/k/'ready.json'),('points',d/'sweep/A.json'),('video',d/'sweep/video/complete.json'),('equal120',d/'Uniform.json'),('lift_variants',d/'first.json'),('anchor_variants',d/'anchor.json'),('auxiliary',d/'second/verify.json')]:
            rec=json.loads(fn.read_text())
            cost.append(dict(n=r['n'],scene=k,group=name,seconds=rec['seconds'],peak_MiB=rec['peak_alloc_MiB']))
        for g in methods():
            im=read(d/(g+'.png'))
            for stage,folder in [('20',d),('18',d/'second')]:
                s=json.loads((d/'second/verify.json').read_text())
                assert s['hashes'][g][int(stage=='18')]==digest(folder/(g+'.png'))
        print('checked',r['n'])
    dump(base/'energy.csv',rowsA)
    dump(base/'coverage.csv',cov)
    dump(base/'cost.csv',cost)
    dump(base/'cost_macro.csv',[dict(**key,n=len(arr),median_seconds=np.median([x['seconds'] for x in arr]),peak_MiB=max(x['peak_MiB'] for x in arr)) for key,arr in cuts(cost,['group'])])
    dump(base/'coverage_macro.csv',[dict(**key,n=len(arr),**{m:np.mean([z[m] for z in arr]) for m in ['coverage','contribution','visible']}) for key,arr in cuts(cov,['group'])])
    dump(base/'energy_macro.csv',[dict(**key,energy=np.mean([z['energy'] for z in arr])) for key,arr in cuts(rowsA,['region','group'])])
if __name__=='__main__':
    cfg=json.loads((base/'lock.json').read_text())
    main=cfg['main']
    examples=['Uniform',main,'Clean']
    if sys.argv[1]=='run':
        for title,extra in [('main',False),('secondary',True)]:
            evaluate(title,False,methods(),examples,extra)
            pair(title,main)
    energy()

