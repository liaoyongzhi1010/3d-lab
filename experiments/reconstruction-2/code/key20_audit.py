"""Exploratory estimates only. No GT used in fitting. Run after verify, post, visual, ray."""
from pathlib import Path
import csv, numpy as np
from PIL import Image
from hashlib import sha256
base=Path('results/key20')
def read(fn):
    with open(base/(fn+'.csv')) as f:return list(csv.DictReader(f))
def select(title,group):
    return {(r['scene'],r['frame']):r for r in read(title+'_views') if r['group']==group and r['region']=='unseen' and r['view']=='outer'}
def output(name,rs):
    with (base/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rs[0].keys())
        w.writeheader()
        w.writerows(rs)
summary=[]
wins=[]
for key,title,part,n in [('structure','structure','fresh',6),('extra','check18','extra',6),('review','review','test',9),('dev','training','dev',4)]:
    groups={'post_':['EqualLocal','EqualPlus','EqualBase','PlainPlus'],'ray_':['RayLocal','RaySharp','RayFull'],'vision_':['Direction','Shape','Rail']}
    main={g:select(title,g) for g in ['W','Uniform']}
    for pre,gs in groups.items():
        for g in gs:
            rows=select(pre+key,g)
            assert len(rows)==n
            index=sorted(rows)
            idx=np.random.default_rng(123).integers(n,size=(10000,n))
            vals=np.array([[float(rows[s][m]) for m in ['psnr','ssim','lpips']] for s in index])
            joint=np.ones_like(vals,dtype=bool)
            for b,ref in main.items():
                assert set(rows)==set(ref) and all(rows[s]['pixels']==ref[s]['pixels'] for s in index)
                delta=vals-np.array([[float(ref[s][m]) for m in ['psnr','ssim','lpips']] for s in index])
                good=delta*np.array([1,1,-1])>0
                joint &= good
                for i,m in enumerate(['psnr','ssim','lpips']):
                    low,high=np.quantile(delta[:,i][idx].mean(1),[.025,.975])
                    summary.append(dict(split=key,group=g,baseline=b,metric=m,n=n,delta=delta[:,i].mean(),low=low,high=high,wins=sum(good[:,i])))
            for (s,frame),j in zip(index,joint):
                wins.append(dict(split=key,group=g,scene=s,frame=frame,psnr=int(j[0]),ssim=int(j[1]),lpips=int(j[2]),all_three=int(j.all())))
    for g in ['Ours','Key','Rail','EqualLocal','RayFull','RaySharp']:
        album=read('album_'+part+'_'+g)
        assert len(album)==n
        for row in album:
            folder=base/row['scene']
            if part=='extra':folder=folder/'second'
            assert sha256((folder/(g+'.png')).read_bytes()).hexdigest()==row['render_sha']
            for suf in ['','_strip','_sm','_strip_sm']:Image.open(base/'plates'/(row['name']+suf+'.jpg')).verify()
output('supplement_paired',summary)
output('supplement_wins',wins)
print('Checked paired results and all 150 comparison plates.')

