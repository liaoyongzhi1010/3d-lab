"""One common evaluator. GT and foreground tests never reach run.py."""
from mv41_base import *
from eval46 import build,tensor,resize,torch
from real37_eval import mask,agreement
from pipeline import cameras
import cv2
def copy_old(c):
    d=D/c
    d.mkdir(exist_ok=True)
    if c not in os.environ['ADD47'].split():
        src=Path(os.environ['PREV'])/c if not c.startswith('T10') else Path(os.environ['OLD'])/'seat'/c
        raw=Path(os.environ['OLD'])/c
        for a,files in [(src,'input.png reference.png GT.png GT.json A.png A.json source.json gt-mask.png'),(raw,'raw.png'),(Path(os.environ['HIST'])/c,'F.png F.json')]:
            for f in files.split():
                if not (d/f).exists():shutil.copyfile(a/f,d/f)
                assert sha(a/f)==sha(d/f)
    return d

def gt_mask(d):
    if (d/'gt-mask.png').exists():return grid(d/'gt-mask.png')[...,0]>0
    info=read(d/'source.json')
    path=d/'truth.npz' if (d/'truth.npz').is_file() else LAB/'datasets/pilot-v1'/info['split']/info['object']/'gt.npz'
    with np.load(path) as z:
        if 'view' in z:assert np.allclose(z['view'],cameras()[0]) and np.allclose(z['K'],cameras()[1])
        t=z['mask'].astype(bool)
    pack(np.repeat(t[...,None]*np.uint8(255),3,axis=-1).astype('uint8')).save(d/'gt-mask.png')
    return t
@torch.inference_mode()
def score(d,key,m,l):
    p=d/(key+'.png')
    src=read(d/'source.json')
    md=read(p.with_suffix('.json'))
    assert md['rgb']==sha(p) and sha(d/'input.png')==src['input_sha'] and sha(d/'reference.png')==src['reference_sha']
    if key!='GT':
        assert md['seed']==src['seed'] and md['steps']==36 and md['reference']==src['reference_sha']
    if key in ('T','P','F'):
        assert md['depth']==sha(d/'raw.png')
    if key=='P':
        for f in ['F','T']:
            assert md['weights']==read(d/(f+'.json'))['weights']
    truth=gt_mask(d)
    im=grid(p)
    ma=truth if key=='GT' else np.stack([mask(x) for x in im])
    diag,panel=agreement(ma)
    Image.fromarray(panel).save(d/(key+'-support.png'))
    x=tensor(p)
    ps=l(x,tensor(d/'GT.png')).flatten()
    z=resize(x)
    scores=[];overlap=[]
    for b in torch.stack((z,torch.roll(z,-1,0)),1).split(2):
        s,h=m(images=b,return_overlap_mask=True)
        scores.extend(s.flatten().tolist());overlap.extend(h.float().flatten(1).mean(1).tolist())
    assert len(scores)==len(ps)==len(overlap)==6 and min(overlap)>0
    rows=[]
    for j,(a,t) in enumerate(zip(ma,truth)):
        assert a.sum() and t.sum()
        rows.append(dict(v=j+1,met3r=scores[j],overlap=overlap[j],lpips=float(ps[j]),iou=float((a&t).sum()/(a|t).sum()),
                         area=float(a.sum()/t.sum()),**diag[j]))
    agg={k:float(np.mean([u[k] for u in rows])) for k in ['met3r','overlap','lpips','iou','err0','err1','err3','err1_relaxed','area']}
    assert np.isfinite(list(agg.values())).all()
    dump(d/('score_'+key+'.json'),dict(id=d.name,seed=src['seed'],arm=key,sha=sha(p),gt=sha(d/'GT.png'),views=rows,avg=agg))
    print('score',d.name,key,round(agg['met3r'],4),round(agg['err1'],4),flush=True)

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    todo=[]
    for c in sys.argv[1:]:
        d=copy_old(c)
        for k in ['GT','A','F','T','P']:
            if not (d/('score_'+k+'.json')).exists():todo.append((d,k))
    models=build()
    end=time.monotonic()+1800
    while todo:
        for d,k in todo[:]:
            if (d/(k+'.json')).is_file():
                score(d,k,*models)
                todo.remove((d,k))
        if time.monotonic()>end:raise RuntimeError(todo)
        if todo:time.sleep(3)
