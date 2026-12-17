from suite import *
base=LAB/'results/calibration/radius'
totals={}
for r in (2.,1.8,2.2):
    totals[r]=[]
    for a in list(jobs('validation',['A']))[:6]:
        tmp=base/str(r)/a.image.parent.name
        tmp.mkdir(exist_ok=True,parents=True)
        if r==2.:
            tmp=a.out
        elif not (tmp/'geometry.npz').exists():
            seed_all(42)
            predict(SimpleNamespace(image=a.image,out=tmp,radius=r,alpha=0.5,foreground=0.65))
        d=np.load(tmp/'geometry.npz')['mask']
        t=np.load(a.gt)['mask']
        iou=np.mean((d&t).sum((1,2))/(d|t).sum((1,2)))
        totals[r].append(float(iou))
    print(r,totals[r],float(np.mean(totals[r])),flush=True)
(base/'scores.json').write_text(json.dumps(totals,indent=2))
