"""Validate each repeated pair against a visible counterpart in both projections.
Reuse texture from the visible part of the initial render. No real targets.
"""
from extend_lines import pairs,paths,np,cv2,rgb,blur,R,pcdir
from extend_inputs import OUT
import sys
from PIL import Image


def make_maps(n):
    k,b,d,a,gen,held=paths(n)
    y,x=np.mgrid[:320,:512].astype("f")
    for i in gen[1:]:
        f=f"{i:02}.png"
        A=rgb(b/"A"/f)
        P=rgb(pcdir(b)/"video"/f)
        m=np.load(d/f"{i:02}.npz")
        seen=m["visible"]
        poss=cv2.dilate(m["new"].astype("uint8"),np.ones((11,11),np.uint8))>0
        ar=pairs(A)
        pr=pairs(P)
        core=np.zeros_like(x)
        color=A.copy()
        weight=np.zeros_like(x)
        for l,c1,d1 in pr:
            cen=(l[:2]+l[2:])*.5
            if not poss[int(cen[1]),int(cen[0])]:continue
            choices=[]
            for r,c2,d2 in ar:
                other=(r[:2]+r[2:])*.5
                if not seen[int(other[1]),int(other[0])]:continue
                if d1*d2<=0 or not 20<abs(cen[0]-other[0])<145:continue
                if max(abs(l[1]-r[1]),abs(l[3]-r[3]))>.33*(l[3]-l[1]):continue
                if abs((l[3]-l[1])/(r[3]-r[1])-1)>.38:continue
                score=np.corrcoef(c1.flatten(),c2.flatten())[0,1]
                if score<.35:continue
                for s,c3,d3 in pr:
                    if np.abs(s-r).max()>12 or d1*d3<=0:continue
                    choices.append((score-abs(r[3]-r[1]-(s[3]-s[1]))/80,r,s))
            if not choices:continue
            _,ref,same=max(choices,key=lambda u:u[0])
            delta=(l-same).reshape(2,2)
            new=ref+(l-same)
            f0=(y-new[1])/(new[3]-new[1])
            shift=(1-f0)*delta[0,0]+f0*delta[1,0]
            shift_y=(1-f0)*delta[0,1]+f0*delta[1,1]
            xx=x-shift
            yy=y-shift_y
            texture=cv2.remap(A,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
            xx0=(1-f0)*new[0]+f0*new[2]
            extend=abs(shift)*.58
            w=(np.abs(x-xx0)<extend)&(f0>-.28)&(f0<1.25)
            w=blur(w.astype("f"),2.5)*blur(poss.astype("f"),1)
            narrow=(np.abs(x-xx0)<extend*.96)&(f0>-.17)&(f0<1.105)
            core=np.maximum(core,blur(narrow.astype("f"),2.1)*blur(poss.astype("f"),1.2))
            color[w>weight]=texture[w>weight]
            weight=np.maximum(w,weight)
            if i==gen[-1]:print(k,"support",l,"repeat",same,"source",ref,"target",new,flush=True)
        np.savez_compressed(R/k/"guides"/f"copy{i:02}.npz",w=np.uint8(weight*255),core=np.uint8(core*255),color=np.uint8(np.round(255*color)))
    print(k,"support pixels",int((weight>.5).sum()),flush=True)
    Image.fromarray(np.uint8(255*(A+(color-A)*weight[...,None]))).save(OUT/f"map{n}.jpg",quality=90)

if __name__=="__main__":
    for n in range(3):make_maps(n)
