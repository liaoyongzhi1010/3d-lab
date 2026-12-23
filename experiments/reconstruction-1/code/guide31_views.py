"""Measure foreground unsupported by the other five views before any mask correction."""
from pathlib import Path
import numpy as np
from PIL import Image
import json,sys,torch
from conflicts import project,audit
from guide31 import paths

def count(masks):
    import cv2
    out=[]
    for m in masks:
        n,_,s,_=cv2.connectedComponentsWithStats((~m).astype('uint8'),connectivity=8)
        out.append(sum(1 for x,y,w,h,area in s[1:] if x>0 and y>0 and x+w<320 and y+h<320 and area>=40))
    return np.array(out)

def heldout(masks,pixels):
    device=pixels.device
    m=torch.as_tensor(masks,device=device)
    hit=torch.stack([torch.cat((a.ravel(),a.new_zeros(1)))[p] for a,p in zip(m,pixels)])
    n=hit.sum(0,dtype=torch.int8)
    vals=[]
    for p,h,z in zip(pixels,hit,m):
        ids=p[n-h.to(n.dtype)==5].long()
        s=torch.zeros((320*320+1,),device=device,dtype=torch.bool)
        s[ids]=True
        r=s[:-1].reshape(320,320)
        vals.append(float((r&z).sum()/(r|z).sum()))
    return np.array(vals)

def measure(file,fg,pixels):
    rgb=np.asarray(Image.open(file).convert('RGB'))
    tile=rgb.reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
    m=np.ptp(tile,axis=-1)>40
    # Dark, nearly achromatic rails also belong to the object. Estimate gray per view.
    bg=np.median(np.concatenate([tile[:,0],tile[:,-1],tile[:,:,0],tile[:,:,-1]],axis=1),axis=1)
    chroma=heldout(m,pixels)
    m |= np.abs(tile-bg[:,None,None,:]).max(-1)>28
    err=audit(m,pixels,pad=3)
    rate=err.sum((1,2))/m.sum((1,2))
    iou=(fg&m).sum((1,2))/(fg|m).sum((1,2))
    loo=heldout(m,pixels)
    holes=count(m)
    gt=count(fg)
    return dict(chroma_loo=float(chroma.mean()),loo=loo.tolist(),mean_loo=float(loo.mean()),holes=holes.tolist(),gt_holes=gt.tolist(),hole_mae=float(np.abs(holes-gt).mean()),
                unsupported=rate.tolist(),mean_unsupported=float(rate.mean()),iou=iou.tolist(),mean_iou=float(iou.mean()))

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    pixels=project(192)
    for c in sys.argv[1:]:
        assert c.startswith('W')
        _,_,d=paths(c)
        code=c[1:]
        fg=np.load(d/'eval.npz')['mask'] if (d/'eval.npz').exists() else None
        if fg is None:
            from guide31 import DATA
            ref=np.load(DATA/'visible31'/code/'eval_rgb.npy')
            fg=np.ptp(ref,axis=-1)>40
        scores={}
        for suffix in ['', '123','2026']:
            for group in ['A','B','fit','GTdepth','GT']:
                fn=d/(group+suffix+'.png')
                if fn.exists():scores[group+suffix]=measure(fn,fg,pixels)
        (d/'views_metrics.json').write_text(json.dumps(scores,indent=2))
        print(c,' '.join('%s %.3f/%.3f/%.2f'%(k,v['mean_loo'],v['mean_iou'],v['hole_mae']) for k,v in scores.items() if k in ('A','B','fit','GT')),flush=True)
