"""Read-only paired evaluation. All reference depths are accessed here after inference."""
import csv
import json
import sys
import numpy as np
from PIL import Image
from four_way import NAMES, REPORT, ROOT, SEEDS, runs, verify
from conflicts import read_masks

ARMS = ['A','perview1','fused4','C','fused1','fused2','fused3','B']


def covisible(path):
    """Use fixed camera pairs and exact scan Z for occlusion. No per-arm fitting."""
    with np.load(path) as gt:
        views, intr, masks, depth = [gt[k] for k in ('view','K','mask','depth')]
    src,dst=[],[]
    for i in range(6):
        y,x=np.nonzero(masks[i])
        rays=np.column_stack([x+.5,y+.5,np.ones_like(x)])@np.linalg.inv(intr[i]).T
        pts=(rays*depth[i,y,x,None]-views[i,:3,3])@views[i,:3,:3]
        for j in range(6):
            if i==j:
                continue
            cam=pts@views[j,:3,:3].T+views[j,:3,3]
            uvz=cam@intr[j].T
            u,w=np.floor(uvz[:,:2]/uvz[:,2:]).astype(int).T
            valid=(u>=0)&(u<320)&(w>=0)&(w<320)&(cam[:,2]>0)
            u,w=u.clip(0,319),w.clip(0,319)
            valid &= masks[j,w,u] & (np.abs(depth[j,w,u]-cam[:,2])<.01)
            src.append((i*320*320+y*320+x)[valid])
            dst.append((j*320*320+w*320+u)[valid])
    return np.concatenate(src),np.concatenate(dst)


def rgb(d):
    img=np.array(Image.open(d/'views.png').convert('RGB'))
    return img.reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(-1,3).astype('f')/255


def run():
    plan={(a.out.name,a.seed,a.arm):a for a in runs(ARMS)}
    n=0
    with (REPORT/'scores.partial').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('object seed arm loo true_iou cd fscore co_diff covered shared rgb_l1'.split())
        for idx,name in enumerate(NAMES):
            src,dst=covisible(plan[name,42,'A'].gt)
            for seed in SEEDS:
                group=[plan[name,seed,arm] for arm in ARMS]
                if not all((a.dest/'fusion48/scores.json').exists() for a in group):
                    if '--preview' in sys.argv:
                        continue
                    raise RuntimeError((name,seed,'incomplete'))
                masks=np.stack([read_masks(a.dest/'fusion48').ravel() for a in group])
                common=(masks[:,src]&masks[:,dst]).all(0)
                assert common.sum()>100
                for a,m in zip(group,masks):
                    verify(a)
                    row=json.loads((a.dest/'fusion48/scores.json').read_text())
                    assert (row['object'],row['seed'],row['arm'])==(name,seed,a.arm)
                    im=rgb(a.dest)
                    delta=np.abs(im[src[common]]-im[dst[common]]).mean()
                    stats=[row[x] for x in ('consistency','iou','cd','fscore')]
                    stats.extend([(m[src]^m[dst]).mean(),(m[src]&m[dst]).mean(),common.mean(),delta])
                    assert np.isfinite(stats).all()
                    w.writerow([idx,seed,a.arm]+[f'{x:.7f}' for x in stats])
                    n+=1
    if n==len(ARMS)*len(NAMES)*len(SEEDS):
        (REPORT/'scores.partial').replace(REPORT/'four-scores.csv')
    print(n,'paired rows',flush=True)


if __name__=='__main__':
    run()
