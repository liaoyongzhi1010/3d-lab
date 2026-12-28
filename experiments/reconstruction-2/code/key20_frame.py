"""Optional two-panel completion when both rails, outer jamb and divider are visible."""
import numpy as np,cv2
def closure(w,unknown):
    h,W=w.shape[:2]
    reverse=unknown[:,:W//2].sum()>unknown[:,W//2:].sum()
    flip=lambda x:x[:,::-1].copy() if reverse else x
    a,m=flip(w),flip(unknown)
    lines=cv2.createLineSegmentDetector().detect(np.uint8(np.rint(255*a.mean(2))))[0]
    if lines is None:return w,False
    rails=[];posts=[]
    for x,y,u,v in lines[:,0]:
        if abs(u-x)<.14*abs(y-v) and abs(y-v)>h*.13:
            if y>v:x,y,u,v=u,v,x,y
            posts.append((float((x+u)*.5),y,v,u-x))
        elif abs(y-v)<.13*abs(u-x) and abs(x-u)>.12*W:
            rails.append((min(x,u),max(x,u),(y+v)*.5))
    Y,X=np.mgrid[:h,:W].astype('f')
    frontier=np.where(~m,X,-1).max(1)
    cut=np.median(frontier)
    for x,y,v,dx in sorted(posts,key=lambda q:q[1]-q[2]):
        H=v-y
        if H<h*.52 or x>cut-80:continue
        top=[l for l in rails if abs(l[2]-y)<.09*H and abs(l[0]-x)<.12*H and l[1]-l[0]>.5*H]
        bottom=[l for l in rails if abs(l[2]-v)<.09*H and abs(l[0]-x)<.12*H]
        if not top or not bottom:continue
        bars=[(u,t,s) for u,t,s,_ in posts if x+.27*H<u<cut-.1*H and t>y-.06*H and s<v+.06*H and s-t>.16*H and abs(2*u-x-cut)<.26*H]
        if len(bars)<2:continue
        c=np.median([b[0] for b in bars])
        if max(b[2] for b in bars)-min(b[1] for b in bars)<.43*H:continue
        if max(q[1] for q in top)<c:continue
        end=2*c-x
        if not cut-5<end<W-2:continue
        mirror=cv2.remap(a,(2*c-X).astype('f'),Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        samp=np.clip(frontier.astype(int)-12,0,W-1)
        flat=np.mean([a[np.arange(h),np.clip(samp+i,0,W-1)] for i in range(-6,6)],0)
        inside=cv2.GaussianBlur(flat[:,None,:],(1,7),1.5)
        # Copy only the trim and the area outside the opening, continue the nearest wall within.
        trim=(X>end-.075*H)|(Y<y+.08*H)|(Y>v-.065*H)
        wgt=cv2.GaussianBlur(trim.astype('f'),(7,7),1.4)[...,None]
        extended=wgt*mirror+(1-wgt)*inside
        return flip(np.where(m[...,None],extended,a)),dict(left=float(x),center=float(c),right=float(end),flip=bool(reverse))
    return w,False

