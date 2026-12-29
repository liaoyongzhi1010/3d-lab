"""Held-out reference views enter only here. Reuse LPIPS 0.1 AlexNet and inspect77 metrics."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
from run80 import ROOT,BASE,read,sha,plan,atomic,key,ANGLES,inputs
from PIL import Image
import torch,lpips,numpy as np
def read6(p):
    return np.stack(np.split(np.array(Image.open(p)),6,axis=1))
@torch.inference_mode()
def evaluate(model,method,row):
    d=ROOT/method/key(row)
    mark=d/'record.json';out=d/'scores.json'
    if not mark.exists():return 0
    t=read(mark)
    if out.exists():
        s=read(out)
        assert s['record']==sha(mark) and s['script']==sha(__file__)
        return 1
    gt=BASE/'gt'/row['id'];m=read(gt/'meta.json')
    assert m['source_verified'] and m['verified_standard_views']==6 and m['angles']==t['angles']==[list(a) for a in ANGLES]
    assert m['rgb']==sha(gt/'novel.png') and m['mask']==sha(gt/'mask.png')
    assert row['F'][1]==t['source'] and sha(inputs(row)[1])==t['mask']
    files=[d/f'N{i}.png' for i in range(1,7)]
    assert [sha(f) for f in files]==t['render'] and sha(d/'alpha.png')==t['alpha']
    y=read6(gt/'novel.png')
    b=read6(gt/'mask.png')>127
    x=np.stack([np.array(Image.open(f)) for f in files]);alpha=read6(d/'alpha.png')
    assert x.shape==y.shape==(6,320,320,3) and alpha.shape==b.shape==(6,320,320)
    def tensor(z):return torch.from_numpy(z).permute(0,3,1,2).float()/127.5-1
    percept=model(tensor(x),tensor(y)).flatten().numpy()
    err=np.square((x.astype(float)-y.astype(float))/255).mean(axis=-1)
    views=[]
    for k in range(6):
        g=b[k];f=alpha[k]>127
        j=dict(view=k+1,lpips=float(percept[k]),psnr=float(-10*np.log10(max(err[k].mean(),1e-12))),
            iou=float((f&g).sum()/(f|g).sum()),miss=float((~f&g).sum()/g.sum()),extra=float((f&~g).sum()/g.sum()),
            union_psnr=float(-10*np.log10(max(err[k][g|f].mean(),1e-12))))
        for threshold in (64,191):
            p=alpha[k]>threshold
            j['iou_'+str(threshold)]=float((p&g).sum()/(p|g).sum())
        views.append(j)
    atomic(out,dict(id=row['id'],seed=row['seed'],gt=m['rgb'],gtmask=m['mask'],record=sha(mark),script=sha(__file__),views=views))
    return 1
if __name__=='__main__':
    torch.set_num_threads(1)
    model=lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
    for method in ('geo','splat'):
        print('SCORED',method,sum(evaluate(model,method,r) for r in plan()),flush=True)
