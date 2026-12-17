"""Six-view silhouette metrics. Consume images only in the fixed target camera convention."""
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image


def iou(a, b):
    if not a.any() and not b.any():
        raise ValueError("Both silhouettes are empty")
    return float(np.count_nonzero(a & b) / np.count_nonzero(a | b))


def leave_one_out(masks, view, intr, resolution=192, extent=0.9):
    """Rasterize the intersection of five silhouettes by sampling a fixed voxel grid."""
    n,h,w = masks.shape
    assert n == 6 and view.shape == (6,4,4) and intr.shape == (6,3,3)
    if not masks.any(axis=(1,2)).all():
        raise ValueError("Empty segmentation")
    projections = intr @ view[:,:3]
    shell = np.zeros_like(masks,dtype=bool)
    grid = ((np.arange(resolution,dtype='f')+0.5)/resolution*2-1)*extent
    for slab in range(0,len(grid),6):
        xyz=np.stack(np.meshgrid(grid,grid,grid[slab:slab+6],indexing='ij'),-1).reshape(-1,3)
        hit, pixels = [], []
        for p,mask in zip(projections,masks):
            uvz=xyz@p[:,:3].T+p[:,3]
            depth=uvz[:,2]
            x,y=np.floor(uvz[:,:2]/np.maximum(1e-6,depth[:,None])).astype(int).T
            ok=(depth>0)&(x>=0)&(x<w)&(y>=0)&(y<h)
            idx=np.clip(y*w+x,0,h*w-1)
            hit.append(ok&mask.ravel()[idx])
            pixels.append((idx,ok))
        count=np.sum(hit,axis=0)
        for j,(idx,ok) in enumerate(pixels):
            keep=ok & (count-hit[j]==5)
            shell[j].ravel()[idx[keep]]=True
    return [iou(m,s) for m,s in zip(masks,shell)]


def evaluate(folder, gt, resolution):
    mask=np.stack([np.asarray(Image.open(folder/f'view-{i}.png').getchannel('A'))>127 for i in range(6)])
    data=np.load(gt)
    consistency=leave_one_out(mask,data['view'],data['K'],resolution)
    truth=[iou(a,b) for a,b in zip(mask,data['mask'])]
    return dict(resolution=resolution,extent=0.9,consistency=consistency,
                mean_consistency=float(np.mean(consistency)),true_iou=truth,mean_true_iou=float(np.mean(truth)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('gt',type=Path)
    p.add_argument('--resolution',type=int,default=192)
    args=p.parse_args()
    print(json.dumps(evaluate(args.folder,args.gt,args.resolution),indent=2))
