from common import *
import numpy as np
import cv2,torch
from mv41_base import grid
from eval46 import build,resize,tensor
from real37_eval import mask,agreement
cv2.setNumThreads(1)
@torch.inference_mode()
def score(i,n,arm,metric,lpips):
    b=base(i);d=folder(i,n);p=d/(arm+'.png');meta=read(p.with_suffix('.json'));gt=b/'GT.png'
    out=d/('score_'+arm+'.json')
    assert sha(p)==meta['rgb'] and meta['seed']==n and meta['steps']==36
    assert meta['reference']==sha(b/'reference.png') and meta['depth']==sha(Path('conditions',i,arm+'.png'))
    if out.exists():
        q=read(out);assert q['sha']==sha(p) and q['gt']==sha(gt)
        return
    x=tensor(p);z=resize(x)
    lp=lpips(x,tensor(gt)).flatten().tolist()
    ms=[];overlap=[]
    for pair in torch.stack((z,torch.roll(z,-1,0)),1).split(2):
        a,h=metric(images=pair,return_overlap_mask=True)
        ms.extend(a.flatten().tolist());overlap.extend(h.float().flatten(1).mean(1).tolist())
    assert len(ms)==len(lp)==len(overlap)==6
    ma=np.stack([mask(f) for f in grid(p)]);truth=grid(b/'gt-mask.png')[...,0]>0
    diag,_=agreement(ma)
    rows=[dict(v=k+1,met3r=ms[k],lpips=lp[k],overlap=overlap[k],iou=float((a&t).sum()/(a|t).sum()),**diag[k]) for k,(a,t) in enumerate(zip(ma,truth))]
    avg={key:float(np.mean([r[key] for r in rows])) for key in ('met3r','iou','lpips','overlap','err1','err3')}
    dump(out,dict(id=i,seed=n,arm=arm,sha=sha(p),gt=sha(gt),views=rows,avg=avg))
    print('SCORED',d.name,arm,round(avg['met3r'],5),round(avg['lpips'],5),flush=True)
if __name__=='__main__':
    work=[(i,n,a) for i,n in list(tasks())[int(sys.argv[1]):int(sys.argv[2])] for a in sys.argv[3] if not (folder(i,n)/('score_'+a+'.json')).exists()]
    if work:
        assert 'A6000' in torch.cuda.get_device_name()
        torch.cuda.set_per_process_memory_fraction(.255)
        models=build()
        for i,n,a in work:score(i,n,a,*models)
