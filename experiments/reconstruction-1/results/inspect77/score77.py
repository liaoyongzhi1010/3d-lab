"""Score the 3DGS outputs, never used to form the input or fit poses."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch,lpips

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def tiles(p):
    t=np.asarray(Image.open(p))
    assert t.shape[:2]==(320,1920)
    return np.stack(np.split(t,6,axis=1))
def tensor(z):return torch.from_numpy(z).permute(0,3,1,2).float()/127.5-1

@torch.inference_mode()
def score(row,model,out):
    tag=out.parent.name
    d=Path('fields')/tag
    gt=Path('gt')/row['id']
    m=read(gt/'meta.json')
    assert m['source_verified'] and m['verified_standard_views']==6
    assert m['rgb']==sha(gt/'novel.png') and m['mask']==sha(gt/'mask.png')
    y=tiles(gt/'novel.png')
    b=tiles(gt/'mask.png')>127
    result=dict(id=row['id'],seed=row['seed'],gt=m['rgb'],gtmask=m['mask'],script=sha(__file__),angles=m['angles'])
    for a in 'AF':
        t=read(d/(a+'-field.json'))
        rgb=d/(a+'-field.png')
        al=d/(a+'-alpha.png')
        assert t['render']==sha(rgb) and t['angles']==m['angles'] and row[a][1]==t['source']
        x=tiles(rgb)
        alpha=tiles(al)
        assert x.shape==y.shape==(6,320,320,3) and alpha.shape==b.shape==(6,320,320)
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
        result[a]=dict(render=t['render'],alpha=sha(al),ply=t['ply'],poses=sha(d/(a+'-poses.npz')),views=views)
    out.parent.mkdir(exist_ok=True,parents=True)
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=1,allow_nan=False))
    tmp.replace(out)
    print('EVAL',tag,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    model=lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
    cases=read(Path("plan.json"))
    stop=time.monotonic()+7200
    while True:
        for r in cases:
            tag=f"{r['id']}-{r['seed']}"
            out=Path('novel')/tag/'metrics.json'
            if out.exists() or not all((Path('fields')/tag/(a+'-field.json')).exists() for a in 'AF'):continue
            score(r,model,out)
        if len(list(Path('novel').glob('*/metrics.json')))==len(cases):break
        if '--once' in sys.argv:break
        assert time.monotonic()<stop, 'Time limit'
        time.sleep(4)
    print('SCORED',len(list(Path('novel').glob('*/metrics.json'))))
