"""Post-generation paired evaluation. Only this script has access to target cameras' GT."""
from depth34_eval import gt,ssim,iou,regions,covisible
from depth34_prepare import CASES,F as X,sha
from PIL import Image
import json,csv,sys,shutil
import numpy as np
D=X.parent/'tgs36'
focus=['T10','W101']
def save(name,rows):
    with (D/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for r in rows:w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
def score(c,arms,seeds,data,views,quality):
    ref,m,z=gt(c);d=D/c
    src,dst=covisible(X/c/'truth.npz')
    target=regions(ref,c)
    specific=target.ravel()[src]&target.ravel()[dst]
    u,v=src[specific],dst[specific]
    assert len(u)>0
    for tag in ['raw','fit','seat']:
        if not (d/(tag+'.npz')).exists():continue
        with np.load(d/(tag+'.npz')) as f:
            pred,mask,cf=[f[k] for k in ['depth','mask','confidence']]
        overlap=mask&m
        aligned=overlap&(abs(pred-z)<.05)
        low,high=np.quantile(cf[mask],[.25,.75])
        quality.append(dict(case=c,depth=tag,iou=iou(mask,m).mean(),z_mae=np.mean([e[k].mean() for e,k in zip(abs(pred-z),overlap)]),
                    recall=overlap.sum()/m.sum(),hit=aligned.sum()/(mask|m).sum(),confidence=cf[mask].mean(),
                    low_precision=aligned[mask&(cf<=low)].mean(),high_precision=aligned[mask&(cf>=high)].mean(),count=int(mask.sum())))
    for seed in seeds:
        for arm in arms:
            p=d/(arm+str(seed)+'.png')
            rec=json.loads(p.with_suffix('.json').read_text())
            assert rec['seed']==seed and rec['steps']==36 and rec['arm']==arm and rec['rgb']==sha(p)
            assert rec['source']==sha(X/c/'input.png') and rec['reference']==sha(X/c/'reference.png')
            if arm!='A':
                tag='raw' if arm in 'BC' else ('seat' if arm in 'HI' else 'fit')
                assert rec['condition']==sha(d/(tag+'.png'))
                if arm in 'FI':assert rec['protected']==sha(d/(tag+'-protect.png'))
                if arm in 'CEFGI':
                    assert len(rec['gain'])==36 and rec['weight']==sha(d/(tag+'-weight.png'))
            x=np.asarray(Image.open(p).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3).astype('f')
            bg=np.median(np.concatenate([x[:,0],x[:,-1],x[:,:,0],x[:,:,-1]],1),axis=1)
            fg=(np.ptp(x,axis=-1)>40)|(np.abs(x-bg[:,None,None,:]).max(-1)>28)
            part=regions(x,c);f=fg.ravel();b=part.ravel()
            stats=dict(iou=iou(fg,m),part_iou=iou(part,target),
                psnr=np.array([-10*np.log10((((im[k]-r[k])/255.)**2).mean()) for im,r,k in zip(x,ref,m)]),
                ssim=np.array([ssim(*a) for a in zip(x,ref,m)]))
            for j in range(6):
                views.append(dict(case=c,seed=seed,arm=arm,view=j+1,**{k:a[j] for k,a in stats.items()}))
            a=dict(case=c,seed=seed,arm=arm,conflict=(f[src]^f[dst]).mean(),both=(f[src]&f[dst]).mean(),
                part_conflict=(b[u]^b[v]).mean(),part_both=(b[u]&b[v]).mean(),
                **{k:a.mean() for k,a in stats.items()},sha256=sha(p))
            data.append(a)
            print(c,seed,arm,*[round(float(a[k]),4) for k in ['conflict','both','part_conflict','part_both','iou','part_iou','psnr','ssim']],flush=True)
def main():
    data=[];views=[];depth=[]
    extra=sys.argv[1] if len(sys.argv)>1 else ''
    early=extra=='early'
    for c in focus if early else focus+[c for c in CASES if c not in focus]:
        arms='ABC' if c=='W98' else 'ABCDE'
        if not early and c!='W98':arms+=extra if c in focus else extra.replace('G','')
        if not early and c.startswith('T') and 'seat' in sys.argv[2:]:arms+='HI'
        score(c,arms,[42,123,2026] if c in focus and not early else [42],data,views,depth)
    if early:return
    save('paired',data);save('views',views);save('depth',depth)
    summary=[]
    for group,cases,seeds in [('T10',['T10'],3),('W101',['W101'],3),('paired',focus,3),('all8',CASES,1),('regular7',[c for c in CASES if c!='W98'],1)]:
        for a in ('ABC' if group=='all8' else 'ABCDE'+(extra if seeds==3 else extra.replace('G',''))):
            subset=[r for r in data if r['case'] in cases and r['arm']==a and (seeds==3 or r['seed']==42)]
            assert len(subset)==len(cases)*seeds
            row=dict(group=group,arm=a,n=len(subset))
            for k in ['conflict','both','part_conflict','part_both','iou','part_iou','psnr','ssim']:
                row[k]=np.mean([r[k] for r in subset])
            for base in ['A','B']:
                matches=[next(s for s in data if s['case']==r['case'] and s['seed']==r['seed'] and s['arm']==base) for r in subset]
                row['less_'+base]=sum(int(r['conflict']<s['conflict']) for r,s in zip(subset,matches))
                row['wins_'+base]=sum(int(r['conflict']<s['conflict'] and all(r[k]>s[k] for k in ['iou','psnr','ssim'])) for r,s in zip(subset,matches))
            summary.append(row)
    if 'seat' in sys.argv[2:]:
        for group in ['T10','stools3']:
            for a in 'ABCDEFHI':
                if group=='T10' and a not in 'HI':continue
                subset=[r for r in data if r['arm']==a and (r['case']=='T10' if group=='T10' else r['case'].startswith('T') and r['seed']==42)]
                assert len(subset)==3
                row=dict(group=group,arm=a,n=len(subset))
                for k in ['conflict','both','part_conflict','part_both','iou','part_iou','psnr','ssim']:
                    row[k]=np.mean([r[k] for r in subset])
                for base in ['A','B']:
                    matches=[next(s for s in data if s['case']==r['case'] and s['seed']==r['seed'] and s['arm']==base) for r in subset]
                    row['less_'+base]=sum(int(r['conflict']<s['conflict']) for r,s in zip(subset,matches))
                    row['wins_'+base]=sum(int(r['conflict']<s['conflict'] and all(r[k]>s[k] for k in ['iou','psnr','ssim'])) for r,s in zip(subset,matches))
                summary.append(row)
    save('summary',summary)
if __name__=='__main__':main()
