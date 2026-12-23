"""Conservative pairwise test. Every static opaque point with in-frame projection
must have a target epipolar line crossing the silhouette (occluders included).
Use the full line, not a chosen depth. GT is only an independent calibration check.
"""
import csv, json
from pathlib import Path
import cv2, numpy as np
from track_screen import cases, read, DATA, ROOT, D
from track_fresh import cases as more
from pipeline import cameras
from conflicts import from_rgb
cv2.setNumThreads(1)

def matrix(src,dst,fov=47.1):
    views,k=cameras(fov=fov)
    r,t=views[src,:3,:3],views[src,:3,3]
    rot=views[dst,:3,:3] @ r.T
    a,b,c=views[dst,:3,3]-rot @ t
    cross=np.array([[0,-c,b],[c,0,-a],[-b,a,0]])
    return np.linalg.inv(k[dst]).T @ cross @ rot @ np.linalg.inv(k[src])

def line(src,dst,xy,fov=47.1):
    l=xy @ matrix(src,dst,fov).T
    return l/np.maximum(1e-10,np.linalg.norm(l[:,:2],axis=1,keepdims=True))

def hull(mask):
    xy=cv2.convexHull(cv2.findNonZero(mask.astype('uint8')))[:,0,:].astype(float)+.5
    return np.c_[xy,np.ones(len(xy))]

def gap(lines,h):
    dist=lines @ h.T
    return np.maximum(0,np.maximum(dist.min(1),-dist.max(1)))

def audit(m):
    H=[hull(t) for t in m]
    for j,f in enumerate(m):
        dt=cv2.distanceTransform(f.astype('uint8'),cv2.DIST_L2,5)
        y,x=np.where(dt>=3)
        if not len(x):continue
        xy=np.stack([x+.5,y+.5,np.ones(len(x))],axis=1)
        for k in range(6):
            if k==j:continue
            L=line(j,k,xy)
            g=gap(L,H[k])
            peak=g.argmax()
            yield dict(src=j+1,dst=k+1,x=int(x[peak]),y=int(y[peak]),gap=round(float(g[peak]),2),
                       pixels=int((g>6).sum()),tested=len(x),line=L[peak].tolist())

def main():
    output=[]
    for i,g,n in list(cases())+list(more()):
        path=ROOT/g/n/'A/42'
        if not (path/'generate.json').exists():raise FileNotFoundError(n)
        read(i,g,n)
        mask=from_rgb(path/'fusion48',12)
        assert not mask[:,[0,-1],:].any() and not mask[:,:,[0,-1]].any(),n
        pred=list(audit(mask))
        with np.load(DATA/g/n/'gt.npz') as gt:
            ctrl=list(audit(gt['mask']))
        ref={(r['src'],r['dst']):r for r in ctrl}
        for r in pred:
            q=ref.get((r['src'],r['dst']))
            output.append(dict(id=i,object=n,**r,gt_gap=q['gap'] if q else '',gt_pixels=q['pixels'] if q else ''))
        if i%10==0:print(i,flush=True)
    with (D/'pairs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(output)
    print(len(output),max(r['gt_gap'] or 0 for r in output))
if __name__=='__main__':main()
