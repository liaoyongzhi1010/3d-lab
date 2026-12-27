"""Local, two-view support from point-conditioned predictions only."""
from facade_fit import np,cv2,rgb,blur
def lines(img,mask):
    out=np.zeros(mask.shape,np.float32)
    ls=cv2.createLineSegmentDetector().detect(img)[0]
    if ls is not None:
        for x,y,u,v in ls.reshape(-1,4):
            if abs(v-y)<82 or abs(u-x)>.19*abs(v-y):continue
            if not mask[int((v+y)/2),int((u+x)/2)]:continue
            cv2.line(out,(round(x),round(y)),(round(u),round(v)),1.,21)
    return blur(out,4)
def aligned(b,i,p,new):
    ids=np.load(b/"poses.npz")["trajectory"].tolist()
    j=ids[ids.index(i)-1] if i!=ids[1] else ids[2]
    q=rgb(b.parent.with_name("facade15-frontpoints-v1")/b.name/"video"/f"{j:02}.png")
    gray=lambda x:cv2.cvtColor(np.uint8(255*x),cv2.COLOR_RGB2GRAY)
    a,h=gray(p),gray(q)
    e=lines(a,new)
    if not e.any():return e[...,None]
    f=cv2.calcOpticalFlowFarneback(a,h,None,.5,4,25,4,7,1.5,0)
    Y,X=np.mgrid[:320,:512].astype("f")
    warp=lambda x:cv2.remap(x,X+f[...,0],Y+f[...,1],cv2.INTER_LINEAR)
    pair=warp(lines(h,np.ones_like(new)))
    valid=blur(abs(p-warp(q)).mean(2),4)
    wt=np.sqrt(e*pair)*np.exp(-(valid/.105)**2)
    return wt[...,None]
