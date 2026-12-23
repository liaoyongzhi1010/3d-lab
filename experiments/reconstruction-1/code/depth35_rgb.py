"""Paired RGB evaluation after the ControlNet run. Use the same foreground test as depth34."""
from depth34_eval import gt,ssim,iou,regions,covisible
from depth34_prepare import CASES,F as X,sha
from PIL import Image
import json,csv,sys,shutil
import numpy as np
F=X.parent/'depth35'
def score(c):
    ref,m,_=gt(c)
    src,dst=covisible(X/c/'truth.npz')
    d=F/c
    for name in ['A42','GT','input']:
        shutil.copyfile(X/c/(name+'.png'),d/(name+'.png'))
    values=[]
    for name in ['A42','si','tgs','tre']:
        path=d/(name+'.png' if name=='A42' else name+'-rgb.png')
        run={'calls':0,'tensor':[]}
        if name!='A42':
            run=json.loads(path.with_suffix('.json').read_text())
            assert run['calls']==36 and run['tensor']==[3,960,640]
            assert run['condition']==sha(d/(name+'.png')) and run['ref']==sha(X/c/'reference.png') and run['rgb']==sha(path)
        x=np.asarray(Image.open(path).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3).astype('f')
        bg=np.median(np.concatenate([x[:,0],x[:,-1],x[:,:,0],x[:,:,-1]],1),axis=1)
        fg=(np.ptp(x,axis=-1)>40)|(np.abs(x-bg[:,None,None,:]).max(-1)>28)
        f=fg.ravel()
        psnr=[-10*np.log10((((im[b]-r[b])/255.)**2).mean()) for im,r,b in zip(x,ref,m)]
        v=dict(case=c,method=name,conflict=(f[src]^f[dst]).mean(),both=(f[src]&f[dst]).mean(),
               iou=iou(fg,m).mean(),part_iou=iou(regions(x,c),regions(ref,c)).mean(),
               fg_psnr=np.mean(psnr),fg_ssim=np.mean([ssim(*a) for a in zip(x,ref,m)]),
               calls=run['calls'],shape='x'.join(map(str,run['tensor'])),sha256=sha(path))
        if name=='A42':
            old=json.loads((X/c/'scores.json').read_text())['views']['A42']
            assert old['sha256']==sha(path)
            for k in ['conflict','both','iou','part_iou','fg_psnr','fg_ssim']:assert np.isclose(np.mean(old[k]),v[k])
        values.append(v)
    print(c,' '.join('%s %.3f %.3f %.2f'%(r['method'],r['conflict'],r['iou'],r['fg_psnr']) for r in values),flush=True)
    return values
def save(name,rows):
    with (F/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for r in rows:w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
if __name__=='__main__':
    rows=[score(c) for c in (sys.argv[1:] or CASES)]
    if len(sys.argv)>1:sys.exit(0)
    save('rgb.csv',[r for obj in rows for r in obj])
    summary=[]
    for group in zip(*rows):
        out=dict(method=group[0]['method'])
        for k in ['conflict','both','iou','part_iou','fg_psnr','fg_ssim']:out[k]=np.mean([r[k] for r in group])
        out['lower_conflict']=sum(int(r['conflict']<obj[0]['conflict']) for r,obj in zip(group,rows))
        out['joint_wins']=sum(int(r['conflict']<obj[0]['conflict'] and all(r[k]>obj[0][k] for k in ['iou','fg_psnr','fg_ssim'])) for r,obj in zip(group,rows))
        summary.append(out)
    save('rgb_summary.csv',summary)
