"""Geometric diagnostic only. No GT, class, fixed part, colour, or aperture templates."""
import numpy as np,cv2
from local import align,foreground,disk
from pipeline import cameras
def test(rgb,depth,fg,adjust=False):
    E,K=cameras()
    raw=[foreground(x) for x in rgb]
    a=np.stack([align(x,m.astype('uint8'))[0] if adjust else x for x,m in zip(raw,fg)])
    pos=np.stack([cv2.erode(x,disk(4))>0 for x in a])
    neg=np.stack([cv2.dilate(x,disk(4))==0 for x in a])
    suspect=fg&neg&(depth>0)
    yes=np.zeros_like(fg,dtype='uint8')
    no=yes.copy();hidden=yes.copy();seen=yes.copy()
    for v,c in enumerate(suspect):
        y,x=np.where(c)
        if not len(y):continue
        xyz=np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K[v]).T
        xyz=(xyz*depth[v,y,x,None]-E[v,:3,3])@E[v,:3,:3]
        for j in range(6):
            if v==j:continue
            uvz=(xyz@E[j,:3,:3].T+E[j,:3,3])@K[j].T
            u,t=np.floor(uvz[:,:2]/uvz[:,2:]).astype(int).T
            good=(uvz[:,2]>.05)&(u>=0)&(u<320)&(t>=0)&(t<320)
            keep=np.flatnonzero(good)
            keep=keep[fg[j,t[keep],u[keep]]]
            z=uvz[keep,2];diff=z-depth[j,t[keep],u[keep]]
            occ=keep[diff>.02*z]
            hidden[v,y[occ],x[occ]]+=1
            ok=keep[abs(diff)<=.02*z]
            seen[v,y[ok],x[ok]]+=1
            yes[v,y[ok],x[ok]]+=pos[j,t[ok],u[ok]]
            no[v,y[ok],x[ok]]+=neg[j,t[ok],u[ok]]
    support=suspect&(yes>=1)&(no==0)
    reject=suspect&(no>=1)&(yes==0)
    return dict(dispute=suspect,support=support,reject=reject,unknown=suspect&~(support|reject),occluded_only=suspect&(seen==0)&(hidden>0))
