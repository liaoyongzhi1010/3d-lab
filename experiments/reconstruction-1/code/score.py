"""Evaluate shape after a camera-based rotation and fixed robust size normalization."""
import os
import json
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

LAB=Path(os.environ['LAB'])
ROOT=LAB/'results/pilot-v1'
DATA=LAB/'datasets/pilot-v1'


def rotation(cameras,gt):
    # OpenCV c2w at the canonical TSDF fusion camera, centered at (0,-2,0).
    first=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
    target=gt['view'][:,:3,:3].transpose(0,2,1)
    pred=first@cameras['c2w'][:,:3,:3]
    u,_,vt=np.linalg.svd((target@pred.transpose(0,2,1)).sum(0))
    return u@np.diag([1,1,np.linalg.det(u@vt)])@vt


def normalized(x):
    lo,hi=np.quantile(x,[0.01,0.99],axis=0)
    diameter=(hi-lo).max()
    if not np.isfinite(diameter) or diameter<=0:
        raise ValueError('Invalid extent')
    return (x-(lo+hi)/2)/diameter


def distances(a,b,tau=0.02):
    ab=cKDTree(b).query(a)[0]
    ba=cKDTree(a).query(b)[0]
    precision=float((ab<tau).mean())
    recall=float((ba<tau).mean())
    return dict(cd=float((ab.mean()+ba.mean())/2),precision=precision,recall=recall,
                fscore=2*precision*recall/max(precision+recall,1e-12))


def sample(file):
    m=trimesh.load(file,force='mesh',process=False,skip_materials=True)
    if not len(m.faces) or not np.isfinite(m.vertices).all():
        raise ValueError(file)
    return trimesh.sample.sample_surface(m,50000,seed=1712)[0]


def score(folder):
    split,name,arm,seed,_=folder.relative_to(ROOT).parts
    shape=sample(folder/'mesh.obj')
    reference=sample(LAB/'datasets/gso'/name/'model.obj')
    with np.load(folder/'cameras.npz') as c,np.load(DATA/split/name/'gt.npz') as gt:
        r=rotation(c,gt)
    result=distances(normalized(shape@r.T),normalized(reference))
    mask=json.loads((folder/'silhouettes.json').read_text())
    result.update(split=split,object=name,arm=arm,seed=int(seed),rotation=r.tolist(),
                  consistency=mask['mean_consistency'],iou=mask['mean_true_iou'])
    for stage,src in [('generate',folder.parent),('mesh',folder)]:
        meta=json.loads((src/(stage+'.json')).read_text())
        result[stage+'_seconds']=meta['seconds']
        result[stage+'_peak_MiB']=meta['peak_MiB']
        if meta['input_sha256'] != json.loads((folder.parents[2]/'predict.json').read_text())['input_sha256']:
            raise ValueError('Unpaired input')
    temp=folder/'scores.partial'
    temp.write_text(json.dumps(result,indent=2))
    temp.replace(folder/'scores.json')
    print(split,name[:14],arm,seed,*(f'{result[k]:.4f}' for k in ('consistency','iou','cd','fscore')),flush=True)


if __name__=='__main__':
    import sys
    import traceback
    watch='--watch' in sys.argv
    idle=0
    while True:
        new=0
        for marker in ROOT.glob('*/*/*/*/fusion48/silhouettes.json'):
            folder=marker.parent
            if (folder/'scores.json').exists(): continue
            try:
                score(folder)
                new+=1
            except Exception:
                traceback.print_exc()
                if not watch: raise
        idle=0 if new else idle+1
        if not watch or idle>120 or (ROOT/'report/evaluation-summary.csv').exists(): break
        time.sleep(15)
