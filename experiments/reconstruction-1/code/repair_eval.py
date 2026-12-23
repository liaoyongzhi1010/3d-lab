"""All scan-dependent quantities are computed after generation and meshing."""
import csv
import json
import sys
import numpy as np
import torch
from conflicts import read_masks,from_rgb,project,audit
from four_eval import covisible
from four_way import verify,digest
from repair_cases import cases,OUT
from repair_screen import frames,component

ARMS=['A','repairG','repairL']


def group(entries,pixels):
    i,a=entries[0]
    src,dst=covisible(a.gt)
    with np.load(a.gt) as z:
        scan=z['mask']
    gt_errors=int(audit(scan,pixels,3).sum())
    folder=a.out/'repairG'/str(a.seed)
    with np.load(folder/'regions.npz') as z:
        w,hard=z['weight'],z['hard']
    im0=frames(a.dest).astype(float)
    assert digest(folder/'condition.png')==digest(a.out/'repairL'/str(a.seed)/'condition.png')
    assert json.loads((a.out/'repairL'/str(a.seed)/'generate.json').read_text())['gated_steps']==36
    ref_error=None
    box=component(hard)
    for _,b in entries:
        verify(b)
        shape=b.dest/'fusion48'
        row=json.loads((shape/'scores.json').read_text())
        assert (row['object'],row['arm'],row['seed'])==(a.out.name,b.arm,a.seed)
        m=read_masks(shape)
        rgb=from_rgb(shape,15)
        er=audit(rgb,pixels,3)
        if ref_error is None:
            ref_error=er
        # Segmentation sensitivity and an independent check of the source geometry.
        other=audit(m,pixels,3)
        joint=er&other
        x=m.ravel()
        delta=(np.abs(frames(b.dest).astype(float)-im0)/255.).mean(3)
        far=delta[w==0]
        inner=delta[w>.75]
        count=component(er)[0]
        yield [i,b.seed,b.arm,box[0],hard.sum(),er.sum(),count,other.sum(),joint.sum(),
               (er&ref_error).sum(),(er&~ref_error).sum(),gt_errors,
               np.mean(x[src]^x[dst]),np.mean(x[src]&x[dst]),row['consistency'],row['iou'],
               row['cd'],row['fscore'],np.mean(w>0),far.mean() if len(far) else 0,
               inner.mean() if len(inner) else 0,np.mean(delta),
               er.sum()/rgb.sum(),other.sum()/m.sum()]


def main():
    plan=list(cases(ARMS))
    pixels=project(256)
    rows=[]
    for j in range(0,len(plan),3):
        entries=plan[j:j+3]
        if not all((a.dest/'fusion48/scores.json').exists() for _,a in entries):
            if '--partial' in sys.argv:
                continue
            raise RuntimeError('missing mesh')
        block=list(group(entries,pixels))
        rows.extend(block)
        print(block[0][:2],[(int(r[5]),int(r[7]),round(r[17],3)) for r in block],flush=True)
    target='preview.csv' if '--partial' in sys.argv else 'scores.csv'
    with (OUT/target).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('case seed arm screen_component screen_total reject component alpha joint remaining new scan co_diff covered loo iou cd fscore area outside inside all_rgb reject_rate alpha_rate'.split())
        for row in rows:
            w.writerow(row[:12]+[f'{x:.8f}' for x in row[12:]])


if __name__=='__main__':
    main()
