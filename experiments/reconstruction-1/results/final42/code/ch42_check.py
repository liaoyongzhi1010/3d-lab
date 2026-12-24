"""Evaluation only. Use silhouettes from exact GT geometry. Measure the part of the arm outside the rest of the body."""
from mv41_base import *
from real37_eval import mask,cv2,parts,agreement
from pipeline import cameras
def get_truth(d):
    r=read(d/'source.json')
    if (d/'gt-mask.png').exists():return grid(d/'gt-mask.png')[...,0]>0
    if (d/'truth.npz').exists():return np.load(d/'truth.npz')['mask'].astype(bool)
    if r['split']=='visible31':
        # RGB is rendered against exact neutral 127, all three materials are non-neutral.
        return (grid(d/'GT.png')!=127).any(-1)
    with np.load(LAB/'datasets/pilot-v1'/r['split']/r['object']/'gt.npz') as z:
        assert all(np.allclose(z[n],q) for n,q in zip(('view','K'),cameras()))
        return z['mask'].astype(bool)
def exposed(d,truth):
    from ch42_shapes import scene_of,cast
    spec=read(d/'source.json')['shape']
    sc,col=scene_of(spec,without_arm=True)
    rest=np.stack([cast(sc,col,v,k,320)[1]>0 for v,k in zip(*cameras())])
    assert not np.any(rest&~truth)
    return np.stack([a & ~cv2.dilate(b.astype('uint8'),np.ones((9,9),'uint8')).astype(bool) for a,b in zip(truth,rest)])
def score(d):
    r=read(d/'source.json');truth=get_truth(d)
    assert sha(d/'GT.png')==read(d/'GT.json')['rgb'] and truth.shape==(6,320,320)
    exposed_arm=exposed(d,truth) if r.get('object') in ('wave','reach','salute') else None
    stats={}
    for m in ('GT','raw','opt','A','B','N','C'):
        if m=='GT':fg=truth
        elif m in ('raw','opt'):
            with np.load(d/(m+'.npz')) as z:fg=z['mask'].astype(bool)
        else:
            assert sha(d/(m+'.png'))==read(d/(m+'.json'))['rgb']
            fg=np.stack([mask(x) for x in grid(d/(m+'.png'))])
        row=[]
        for i,(a,b) in enumerate(zip(fg,truth)):
            n,l,st,_=cv2.connectedComponentsWithStats(a.astype('uint8'),connectivity=8)
            main=l==(st[1:,4].argmax()+1)
            item=dict(v=i+1,iou=float((a&b).sum()/(a|b).sum()),pieces=int((st[1:,4]>=48).sum()),outside=int((a&~main).sum()))
            if exposed_arm is not None:
                ex=exposed_arm[i];size=int(ex.sum())
                item.update(visible=size,attached=int((main&ex).sum()),covered=int((a&ex).sum()))
            row.append(item)
        stats[m]=row
    diag,_=agreement(truth)
    dump(d/'audit.json',dict(id=d.name,seed=r['seed'],gt=sha(d/'GT.png'),source=r['input_sha'],by_arm=stats,gt_unsupported=float(np.mean([x['err1'] for x in diag]))))
    print(d.name,' '.join(f'{m}={np.mean([x["iou"] for x in v]):.3f}' for m,v in stats.items()),flush=True)
if __name__=='__main__':
    ids=sys.argv[1:]; end=time.time()+900
    while ids:
        for c in ids[:]:
            d=D/c
            if not all((d/(a+'.json')).exists() for a in ('A','B','N','C')):continue
            score(d);ids.remove(c)
        if time.time()>end:raise RuntimeError(ids)
        if ids:time.sleep(8)
