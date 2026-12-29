from pathlib import Path
import json,hashlib
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def dump(p,x):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(x,indent=1,allow_nan=False));t.replace(p)
import numpy as np
import cv2,torch
from mv41_base import grid
from eval46 import build,resize,tensor
from real37_eval import mask,agreement
cv2.setNumThreads(1)
@torch.inference_mode()
def score(i,n,arm,metric,lpips):
    b=Path('../inspect65/bases')/i;d=Path('runs')/f'{i}-{n}-{arm}';p=d/'rgb.png';gt=b/'GT.png'
    out=Path('scored')/d.name/'metrics.json';out.parent.mkdir(exist_ok=True,parents=True)
    if arm=='F':
        p=Path('records')/f'{i}-{n}'/'replay.png'
        meta=read(p.with_name('result.json'))
        assert meta['rgb']==sha(Path('../inspect65/runs')/f'{i}-{n}'/'F.png') and meta['maximum']>0
        meta=dict(meta,arm='F',rgb=sha(p))
    else:meta=read(d/'meta.json')
    assert sha(p)==meta['rgb'] and meta['seed']==n and meta['steps']==36
    assert meta['reference']==sha(b/'reference.png') and meta['depth']==sha(b/'raw.png') and meta['strength']==.75 and meta['arm']==arm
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
    work=[]
    for f in Path('records').glob('*/replay.png'):
        if (Path('runs')/(f.parent.name+'-O')).exists() and not (Path('scored')/(f.parent.name+'-F')/'metrics.json').exists():
            q=read(f.with_name('result.json'));work.append((q['id'],q['seed'],'F'))
    for mark in sorted(Path('runs').glob('*/meta.json')):
        if not (Path('scored')/mark.parent.name/'metrics.json').exists():
            q=read(mark);work.append((q['id'],q['seed'],q['arm']))
    assert len(list(Path('runs').glob('*/meta.json')))==36
    if work:
        assert 'A6000' in torch.cuda.get_device_name()
        torch.cuda.set_per_process_memory_fraction(.255)
        models=build()
        for i,n,a in work:score(i,n,a,*models)
