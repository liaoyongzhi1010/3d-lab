"""Require a repeated elongated edge in the projected original image and the auxiliary clip."""
import numpy as np,cv2
from extend_fit import paths,rgb,pcdir,R,blur
from extend_inputs import OUT
from PIL import Image


def describe(x):
    q=cv2.createLineSegmentDetector().detect(np.uint8(x.mean(2)*255))[0]
    if q is None:return []
    ret=[]
    for x,y,u,v in q.reshape(-1,4):
        if v<y:x,y,u,v=u,v,x,y
        if abs(u-x)>.23*(v-y) or v-y<30:continue
        ret.append((np.array([x,y,u,v],dtype="f")))
    return ret


def patch(im,line):
    x,y,u,v=line
    s,t=np.mgrid[-.12:1.12:64j,-13:13:27j].astype("f")
    return cv2.remap(im,(x+(u-x)*s+t).astype("f"),(y+(v-y)*s).astype("f"),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)


def pairs(im):
    lines=describe(im)
    ret=[]
    for i,l in enumerate(lines):
        for r in lines[i+1:]:
            width=(l-r)[[0,2]]
            if min(abs(width))<3 or max(abs(width))>13 or abs(width[0]-width[1])>3:continue
            if max(abs((l-r)[[1,3]]))>16:continue
            mid=(l+r)/2
            region=patch(im,mid)
            v=region[9:-9].mean((0,2))
            diff=.5*(v[:6].mean()+v[-6:].mean())-v[12:15].mean()
            if abs(diff)<.13:continue
            ret.append((mid,region,diff))
    return ret


def guides(n):
    k,b,d,a,gen,held=paths(n)
    o=R/k/"guides"
    for i in gen[1:]:
        f=f"{i:02}.png"
        A=rgb(b/"A"/f)
        P=rgb(pcdir(b)/"video"/f)
        m=np.load(d/f"{i:02}.npz")
        seen=m["visible"]
        poss=cv2.dilate(m["new"].astype("uint8"),np.ones((9,9),np.uint8))>0
        existing=pairs(A)
        out=np.zeros((320,512),dtype='f')
        for l,c1,d1 in pairs(P):
            x,y,u,v=l
            if not poss[int((y+v)/2),int((x+u)/2)]:continue
            for r,c2,d2 in existing:
                xx,yy,uu,vv=r
                if not seen[int((yy+vv)/2),int((xx+uu)/2)]:continue
                if d1*d2<=0 or not 20<abs(x-xx)<145:continue
                if max(abs(y-yy),abs(v-vv))>.33*(v-y):continue
                if abs((v-y)/(vv-yy)-1)>.38:continue
                score=np.corrcoef(c1.flatten(),c2.flatten())[0,1]
                if score<.35:continue
                cv2.line(out,(round(x),round(y)),(round(u),round(v)),1.,20)
                if i==gen[-1]:print(n,"pair",l,r,"score",score,flush=True)
        smooth=blur(out,2)*poss
        np.save(o/f"pair{i:02}.npy",smooth)
    print(k,"endpoint",int((smooth>.25).sum()),flush=True)
if __name__=="__main__":
    for n in range(3):guides(n)
