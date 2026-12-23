"""Post-hoc measures, including retained foreground on input-visible scan points."""
import csv
import json
import numpy as np
import time
import sys
from PIL import Image
from four_eval import covisible
from four_way import verify
from parts_cases import tasks,OUT
from conflicts import project,audit,read_masks,from_rgb
from inspect_conflicts import load_mesh,render,LAB

ARMS=['A','repairG','keepRays']


def seen(a):
    # Source-view Z used ONLY for scoring. Each reference target pixel is
    # checked against the observed input view for visibility.
    scene=load_mesh(LAB/'datasets/gso'/a.out.name/'model.obj')
    with np.load(a.gt) as z:
        E,K=z['source'],z['source_K']
        dep,valid,*_=render(scene,E,K,640)
        result=[]
        for v,k,mask,d in zip(z['view'],z['K'],z['mask'],z['depth']):
            y,x=np.where(mask)
            rays=np.stack([x+.5,y+.5,np.ones_like(x)],axis=1)@np.linalg.inv(k).T
            xyz=(rays*d[y,x,None]-v[:3,3])@v[:3,:3]
            cam=xyz@E[:3,:3].T+E[:3,3]
            uvz=cam@K.T
            u,w=np.floor(uvz[:,:2]/uvz[:,2:]).astype(int).T
            ok=(u>=0)&(w>=0)&(u<640)&(w<640)&(cam[:,2]>0)
            u,w=u.clip(0,639),w.clip(0,639)
            ok &= valid[w,u]&(np.abs(dep[w,u]-cam[:,2])<.01)
            keep=np.zeros_like(mask,dtype=bool)
            keep[y[ok],x[ok]]=True
            result.append(keep)
    return np.stack(result)


def measure(i,a,pix,prior):
    verify(a)
    base=a.dest/'fusion48'
    shape=json.loads((base/'scores.json').read_text())
    assert (shape['object'],shape['seed'],shape['arm'])==(a.out.name,a.seed,a.arm)
    name=a.out.name
    if name not in prior:
        prior[name]=(seen(a),covisible(a.gt))
    visible,(src,dst)=prior[name]
    alpha=read_masks(base)
    rgb=from_rgb(base,15)
    er=audit(rgb,pix,3)
    alt=audit(alpha,pix,3)
    flat=alpha.ravel()
    with np.load(a.out/'keepRays'/str(a.seed)/'rays.npz') as z:
        added=z['addition']
    with np.load(a.gt) as z:
        gt=z['mask'].astype(bool)
    assert visible.any()
    overlap=(alpha & gt).sum()
    vals=[(alpha&visible).sum()/visible.sum(),overlap/alpha.sum(),overlap/gt.sum(),
          np.mean(flat[src]^flat[dst]),np.mean(flat[src]&flat[dst]),shape['consistency'],
          shape['iou'],shape['cd'],shape['fscore'],er.sum()/rgb.sum(),alt.sum()/alpha.sum()]
    counts=[er.sum(),alt.sum(),added.sum(),(added & gt).sum(),(added&alpha & gt).sum(),(added&alpha&~gt).sum()]
    assert np.isfinite(vals).all()
    return [i,a.seed,a.arm]+[f'{v:.8f}' for v in vals]+counts


def run():
    plan=list(tasks(ARMS))
    cache={}
    pix=project(256)
    cols='case seed arm visible_recall precision recall co_diff covered loo iou cd fscore rgb_rate mask_rate rgb_err mask_err added added_gt added_tp added_fp'
    start=time.monotonic()
    while plan:
        for i,a in plan[:]:
            if (a.dest/'fusion48/scores.json').exists():
                row=measure(i,a,pix,cache)
                path=OUT/f'stat-{i}-{a.seed}-{a.arm}.txt'
                path.write_text(','.join(map(str,row)))
                plan.remove((i,a))
        rows=[]
        for i,a in tasks(ARMS):
            path=OUT/f'stat-{i}-{a.seed}-{a.arm}.txt'
            if path.exists():
                rows.append(path.read_text())
        tmp=OUT/'progress.tmp'
        tmp.write_text(','.join(cols.split())+'\n'+'\n'.join(rows)+'\n')
        tmp.replace(OUT/'progress.csv')
        print(len(rows),'rows',flush=True)
        if not plan or '--once' in sys.argv:
            break
        if time.monotonic()-start>1500:
            raise RuntimeError('waiting for scores')
        time.sleep(10)
    if not plan:
        assert len(rows)==66
        (OUT/'scores.csv').write_bytes((OUT/'progress.csv').read_bytes())


if __name__=='__main__':
    run()
