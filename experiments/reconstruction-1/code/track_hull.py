"""Visual hull support for all six masks. Screen with A only, measure scan controls separately."""
import csv
import cv2, numpy as np
from track_screen import cases, D, ROOT, DATA
from track_fresh import cases as more
from conflicts import project, audit, from_rgb
from PIL import Image
import torch
cv2.setNumThreads(1)
def run(res,pad):
    pixels=project(res)
    print(torch.cuda.get_device_name(),res,pad,flush=True)
    folder=D/f'hull-{res}-{pad}'
    folder.mkdir(exist_ok=True)
    with (D/f'hull-{res}-{pad}.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('id view foreground unsupported fraction largest x y width height gt_foreground gt_unsupported'.split())
        for i,g,n in [*cases(),*more()]:
            path=ROOT/g/n/'A/42'
            m=from_rgb(path/'fusion48',12)
            bad=audit(m,pixels,pad)
            with np.load(DATA/g/n/'gt.npz') as data:gt=data['mask']
            check=audit(gt,pixels,pad)
            for j,e in enumerate(bad):
                _,_,stats,_=cv2.connectedComponentsWithStats(e.astype('uint8'))
                x,y,a,b,num=max(stats[1:],key=lambda t:t[-1],default=[0]*5)
                w.writerow([i,j+1,m[j].sum(),e.sum(),round(float(e.sum()/m[j].sum()),6),num,x,y,a,b,gt[j].sum(),check[j].sum()])
            Image.fromarray(np.hstack(bad)).save(folder/f'{i}.png')
            if i%10==0:print(i,flush=True)
if __name__=='__main__':
    import sys
    run(*map(int,sys.argv[1:]))
