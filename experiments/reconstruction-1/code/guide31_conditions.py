"""Compare per-view normalized depth conditions on foreground intersections, with IoU separately."""
import json,sys
import numpy as np
from pathlib import Path

def read(p):
    with np.load(p) as raw:
        z=raw['depth']
        m=raw['mask']
    a=np.zeros_like(z,dtype=float)
    for t in range(len(z)):
        v=z[t,m[t]]
        a[t,m[t]]=np.rint(255*((v-v.min())/(v.max()-v.min())))/255
    return a,m

def evaluate(p):
    ref,fg=read(p/'eval.npz')
    scores={}
    mapper={'SI':'r18','fit':'fit_input/r18','no_si':'no_si/fit_input/r18'}
    masks={}
    for name,path in mapper.items():
        src=p/path/'geometry.npz'
        if not src.exists():continue
        pr,m=read(src)
        masks[name]=m
        both=m&fg
        iou=both.sum((1,2))/(m|fg).sum((1,2))
        mae=np.array([np.abs(u[t]-v[t]).mean() for u,v,t in zip(pr,ref,both)])
        scores[name]=dict(iou=iou.tolist(),mae=mae.tolist(),mean_iou=float(iou.mean()),mean_mae=float(mae.mean()))
    (p/'condition_metrics.json').write_text(json.dumps(scores,indent=2))
    if 'no_si' in scores:
        a,b=masks['fit'],masks['no_si']
        r=dict(fit=scores['fit']['mean_iou'],no_si=scores['no_si']['mean_iou'],between=float(((a&b).sum((1,2))/(a|b).sum((1,2))).mean()))
        (p/'ablation.json').write_text(json.dumps(r))
    print(p.name,[(k,round(v['mean_iou'],4),round(v['mean_mae'],4)) for k,v in scores.items()])

if __name__=='__main__':
    for name in sys.argv[1:]:evaluate(Path(name))
