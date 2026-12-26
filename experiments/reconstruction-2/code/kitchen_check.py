"""Offline sanity check. Do not register, warp, or rescore the predictions."""
from pathlib import Path
import sys, cv2 as cv
import numpy as np

d = Path(sys.argv[1])
a = np.load(d/"poses.npz")
b = np.load(d/"video/cameras.npz")
assert np.array_equal(a["trajectory"],b["indices"])
for field in ["T","K","timestamps"]:
    assert np.array_equal(a[field][b["indices"]],b[field])
gate = np.load(d/"gates/70.npz")
mask = (gate["seen"] & ~gate["edge"]).astype("uint8")*255
sift = cv.SIFT_create()
def features(group):
    return sift.detectAndCompute(cv.imread(str(d/group/"70.png"),0),mask)
def matches(x,y):
    return {(m.queryIdx,m.trainIdx) for m,n in cv.BFMatcher().knnMatch(x,y,k=2) if m.distance<.75*n.distance}
gt,f = features("GT")
for g in ["A","video","local"]:
    kp,v = features(g)
    mutual = matches(v,f) & {(i,j) for j,i in matches(f,v)}
    delta = np.array([kp[i].pt for i,j in sorted(mutual)])-np.array([gt[j].pt for i,j in sorted(mutual)])
    print(g,len(mutual),"median_xy",np.median(delta,axis=0),"median_px",np.median(np.linalg.norm(delta,axis=1)))
