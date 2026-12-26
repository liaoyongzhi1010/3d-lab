"""No target views for the YCB photographs. Report only MEt3R and overlap there."""
from score import *
assert 'A6000' in torch.cuda.get_device_name()
m,l=build()
with torch.inference_mode():
    for i,(_,seed,*_) in read(Path('selected.json')).items():
        d=Path('real')/i
        for k in 'AFD':
            dest=d/('score_'+k+'.json')
            if dest.exists():continue
            if i.startswith('g'):
                score(d,k,m,l)
                continue
            p=d/(k+'.png')
            meta=read(p.with_suffix('.json'))
            assert sha(p)==meta['rgb'] and sha(d/'input.png')==meta['reference'] and meta['seed']==seed
            z=resize(tensor(p));scores=[];overlap=[]
            for b in torch.stack((z,torch.roll(z,-1,0)),1).split(2):
                s,h=m(images=b,return_overlap_mask=True)
                scores.extend(s.flatten().tolist());overlap.extend(h.float().flatten(1).mean(1).tolist())
            assert len(scores)==len(overlap)==6 and min(overlap)>0 and np.isfinite(scores).all()
            rows=[dict(v=j+1,met3r=a,overlap=b) for j,(a,b) in enumerate(zip(scores,overlap))]
            dump(dest,dict(id=i,seed=seed,arm=k,sha=sha(p),gt=None,views=rows,
                avg=dict(met3r=float(np.mean(scores)),overlap=float(np.mean(overlap)))))
            print(i,k,round(float(np.mean(scores)),4),flush=True)
