"""Post-hoc check of the narrow extra division seen in the seed-42 bus.
Output the raw intervals, not a universal or trained detector.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from suite import ROOT

# Image coordinates in the actual 640 x 960 RGB sheet.
# x0, x1 inclusive, y at x0, slope. Same strips for both arms.
STRIPS = [(77,144,499,-.256),(391,437,471,-.264)]


def intervals(image, strip, delta, tau):
    x0,x1,y0,slope = strip
    x = np.arange(x0,x1+1)
    y = np.rint(y0+slope*(x-x0)).astype(int)+delta
    band = np.stack([image[y+d,x] for d in range(-2,3)]).mean(0)
    keep = band[:,0]-band[:,2] < tau
    edges = np.diff(np.r_[0,keep,0]).nonzero()[0].reshape(-1,2)
    return [(int(l+x0),int(r+x0-1)) for l,r in edges if r-l>=3]


if __name__=='__main__':
    for arm in ['A','weak']:
        rgb=np.asarray(Image.open(ROOT/'vehicles'/'SCHOOL_BUS'/arm/'42'/'views.png').convert('RGB'))
        for i,strip in enumerate(STRIPS,3):
            results=[len(intervals(rgb,strip,d,t)) for d in [-1,0,1] for t in [50,75,100]]
            print(arm,i,intervals(rgb,strip,0,75),results)
