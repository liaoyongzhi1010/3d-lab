"""Evaluate generated views only. No image or shape from GT goes into conditioning."""
from common import *
import torch
from eval46 import build,resize,tensor
from real37_eval import mask,agreement
from pipeline import cameras
import cv2
cv2.setNumThreads(1)
assert 'A6000' in torch.cuda.get_device_name()
torch.cuda.set_per_process_memory_fraction(.255)
@torch.inference_mode()
def process(i,n,m,l):
    b=base(i);d=trial(i,n)
    target=None
    if i in ('X112','X215','X124','X230','N24','X082','X106'):
        t=root/'truth'/i
        target=tensor(t/'GT.png')
    elif read(b/'source.json')['collection']=='GSO':
        name=read(b/'source.json')['object']
        q=Path(os.environ['LAB'])/'datasets/pilot-v1/evaluation'/name/'gt.npz'
        with np.load(q) as g:
            E,K=cameras()
            assert np.allclose(g['view'],E) and np.allclose(g['K'],K)
        t=root/'truth'/i;t.mkdir(exist_ok=True,parents=True)
        copy(root.parent/'real38'/i/'GT.png',t/'GT.png')
        target=tensor(t/'GT.png')
    for k in 'AFKJ':
        out=d/('score_'+k+'.json')
        f=d/(k+'.png');meta=read(d/(k+'.json'))
        assert meta['rgb']==sha(f) and meta['seed']==n and meta['steps']==36
        assert meta['reference']==sha(d/'reference.png')
        if k!='A':assert meta['depth']==sha(d/'raw.png')
        if out.exists():
            assert read(out)['rgb']==meta['rgb']
            continue
        if meta.get('reuse')=='K':
            r=read(d/'score_K.json')
            assert r['rgb']==meta['rgb']
            dump(out,dict(r,arm=k,reuse='K'))
            continue
        x=tensor(f)
        lp=l(x,target).flatten().tolist() if target is not None else [None]*6
        z=resize(x);ms=[];ov=[]
        for batch in torch.stack((z,torch.roll(z,-1,0)),1).split(2):
            s,o=m(images=batch,return_overlap_mask=True)
            ms.extend(s.flatten().tolist());ov.extend(o.float().flatten(1).mean(1).tolist())
        assert len(ms)==len(ov)==len(lp)==6 and np.isfinite(ms).all()
        ma=np.stack([mask(a) for a in grid(np.array(Image.open(f).convert('RGB')))])
        diag,_=agreement(ma)
        rows=[dict(v=j+1,met3r=ms[j],lpips=lp[j],overlap=ov[j],err1=diag[j]['err1']) for j in range(6)]
        avg={q:float(np.mean([r[q] for r in rows])) if rows[0][q] is not None else None for q in ['met3r','lpips','overlap','err1']}
        dump(out,dict(id=i,seed=n,arm=k,device=torch.cuda.get_device_name(),rgb=meta['rgb'],gt=sha(t/'GT.png') if target is not None else None,views=rows,avg=avg))
        print(i,n,k,'%.5f'%avg['met3r'],avg['lpips'],flush=True)
if __name__=='__main__':
    models=build()
    for batch in sys.argv[1:]:
        for i,n in items(batch):process(i,n,*models)
    print('SCORED61',flush=True)
