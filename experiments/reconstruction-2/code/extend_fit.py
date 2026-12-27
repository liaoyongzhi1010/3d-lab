"""Fuse two cached conditions using recurrent source-supported edges. No evaluation images."""
from pathlib import Path
from unittest.mock import patch
import sys, json, hashlib
import numpy as np
import cv2
import structure_fit as sf
from structure_fit import paths,torch,rgb,root
from structure_front import old_depth
from extend_inputs import R,pcdir

def validate(b,a,gen):
    other=pcdir(b)
    meta=json.loads((other/"video/complete.json").read_text())
    orig=json.loads((b/"video/complete.json").read_text())
    assert meta["options"]==orig["options"] and meta["seed"]==orig["seed"]==123
    assert (other/"source.png").read_bytes()==(b/"source.png").read_bytes()
    assert (other/"poses.npz").read_bytes()==(b/"poses.npz").read_bytes()
    inputs=[other/"source.png"]+[other/"A"/f"{j:02}.png" for j in gen[1:]]
    assert meta["sha256_inputs"]==hashlib.sha256(b"".join(f.read_bytes() for f in inputs)).hexdigest()
    assert meta["sha256_inputs"]!=orig["sha256_inputs"]
    cam=np.load(other/"video/cameras.npz")
    assert cam["indices"].tolist()==gen
    assert all(np.array_equal(cam[key],a[key][gen]) for key in ("K","T","timestamps"))


def blur(v,s):return cv2.GaussianBlur(v,(0,0),s)
def shape_match(ref,pc,mask,seen):
    # Look for long straight contours with a parallel counterpart on a visible patch.
    u,v=[np.uint8(np.clip(x.mean(2)*255,0,255)) for x in [ref,pc]]
    lsd=cv2.createLineSegmentDetector()
    def lines(im):
        result=lsd.detect(im)[0]
        if result is None:return np.empty((0,4))
        a=result.reshape(-1,4)
        return a[np.linalg.norm(a[:,:2]-a[:,2:],axis=1)>28]
    lines_a=lines(u)
    lines_b=lines(v)
    guide=np.zeros_like(u)
    for x,y,X,Y in lines_b:
        dx,dy=X-x,Y-y
        length=np.hypot(dx,dy)
        tx,ty=dx/length,dy/length
        q,w=round((x+X)/2),round((y+Y)/2)
        if not mask[w,q]:continue
        for xx,yy,XX,YY in lines_a:
            ax,ay=XX-xx,YY-yy
            size=np.hypot(ax,ay)
            if abs(ax*ty-ay*tx)>.14*size or size<length*.48:continue
            m,h=round((xx+XX)/2),round((yy+YY)/2)
            if not seen[h,m]:continue
            across=abs((m-q)*ty-(h-w)*tx)
            along=abs((m-q)*tx+(h-w)*ty)
            if across<16 or across>145 or along>.65*max(size,length):continue
            cv2.line(guide,(round(x),round(y)),(round(X),round(Y)),255,14)
            break
    return blur(guide.astype("f")/255,3)


def prepare(n):
    k,b,d,a,gen,held=paths(n)
    validate(b,a,gen)
    od=R/k/"guides"
    od.mkdir(exist_ok=True,parents=True)
    for i in gen[1:]:
        f=f"{i:02}.png"
        A=rgb(b/"A"/f)
        V=rgb(b/"video"/f)
        P=rgb(pcdir(b)/"video"/f)
        m=np.load(d/f"{i:02}.npz")
        new=m["new"]
        possible=cv2.dilate(new.astype("uint8"),np.ones((9,9),np.uint8))>0
        lines=shape_match(A,P,possible,m["visible"])*possible
        diff=blur(np.abs(V-P).mean(2),3)
        agree=np.exp(-(diff/.14)**2)
        np.savez_compressed(od/f"{i:02}.npz",lines=lines.astype("f"),agree=agree.astype("f"))
    print(n, "guide area",int((lines>.35).sum()),"agreement",float(agree[new].mean()),flush=True)


def recurring(mode):
    return mode not in ["Ray","Line","Fuse"]

def anchored(mode):
    return mode in ["Core","Sharp","Shade","Depth"]

def copied(mode):
    return anchored(mode) or mode in ["Copy","Crisp","Front","Blend"]

def period(b,i,mode):
    item=np.load(R/b.name/"guides"/f"copy{i:02}.npz")
    return item["core" if anchored(mode) else "w"].astype("f")/255,item["color"].astype("f")/255

def signal(b,i,mode):
    f=f"{i:02}.png"
    a=rgb(b/"A"/f)
    v=rgb(b/"video"/f)
    guide=np.load(R/b.name/"guides"/f"{i:02}.npz")
    p=rgb(pcdir(b)/"video"/f)
    score=guide["lines"][...,None]
    if mode=="Ray":score=score*0
    if recurring(mode):
        score=np.load(R/b.name/"guides"/f"pair{i:02}.npy")[...,None]
    low=blur(v-a,6)
    hp=v-a-low
    err=np.abs(low-np.median(low.reshape(-1,3),axis=0)).mean(2,keepdims=True)
    w=np.exp(-np.square(err/.085))
    target=a+.88*hp+w*low
    if mode in ["Fuse","Joint"]:
        # Require appearance agreement to inject large brightness changes.
        agree=guide["agree"][...,None]
        target=a+(.8+.2*agree)*hp+(.5+.5*agree)*w*low
    if mode in ["Focus","Sculpt","Retain"]:
        # Keep contrast from V, but avoid transferring large smooth residuals.
        gain=.89 if mode=="Retain" else .96
        target=a+gain*hp+low*np.exp(-np.square(np.abs(low).mean(2,keepdims=True)/.11))
    # Preserve the target's broad colour, taking the edge contrast from the second clip.
    line=p-.4*blur(p-a,12)
    if copied(mode):
        sw,texture=period(b,i,mode)
        score=sw[...,None]
        line=texture
        if mode in ["Crisp","Front","Blend"]:
            # Prefer the full video luminance where offsets agree, attenuate isolated changes.
            mag=np.abs(low).mean(2,keepdims=True)
            wt=np.minimum(w,np.exp(-np.square(mag/.135)))
            target=a+.94*hp+wt*low
            if mode=="Blend":
                target=a+.93*hp+(.5*w+.5*wt)*low
    if anchored(mode):
        if mode in ["Sharp","Shade"]:
            target=a+.91*hp+w*low
        if mode=="Shade":
            target=a+.92*hp+low*(.6*w+.4*np.exp(-np.square(np.abs(low).mean(2,keepdims=True)/.115)))
    return np.clip((1-score)*target+score*line,0,1).astype("f")


def insert(b,d,a,gen,o,pc,mode):
    i=gen[-1]
    K,T=a["K"][i],a["T"][i]
    D=old_depth(pc,K,T)
    meta=np.load(o/"rays.npz")
    m=np.load(d/f"{i:02}.npz")
    guide=np.load(o/"guides"/f"{i:02}.npz")
    lines=guide["lines"]
    if mode=="Ray":lines=lines*0
    if recurring(mode):lines=np.load(o/"guides"/f"pair{i:02}.npy")
    if copied(mode):lines,_=period(b,i,mode)
    agree=guide["agree"]
    # Only use near foreground if the two videos agree in a local neighbourhood.
    z0=np.load(b/"depth_layers.npy")[0]
    near=meta["near"]&(meta["initial"]<.75*np.median(z0))
    near=cv2.morphologyEx(near.astype("uint8"),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))>0
    coherent=blur(agree,6)>.26
    foreground=near & coherent
    if anchored(mode) or mode in ["Solid","Sculpt","Retain","Copy","Crisp","Front","Blend"]:
        foreground=near & (blur(agree,8)>.12)
    if anchored(mode):
        foreground=meta["near"] & (blur(agree,8)>.16)
        foreground=cv2.morphologyEx(foreground.astype("uint8"),cv2.MORPH_OPEN,np.ones((7,7),np.uint8))>0
    shape=(lines>.12)&~foreground
    mask=meta["valid"]&(m["new"]|foreground|shape)
    mask=cv2.morphologyEx(mask.astype("uint8"),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
    y,x=np.where(mask)
    ray=np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T
    def back(z):return (ray*z[:,None]-T[:3,3])@T[:3,:3]
    z=meta["best"][mask].copy()
    # Slide along a ray only if source occlusion and source field of view permit.
    for factor in [.96,.86,.76,.66]:
        proposal=np.minimum(z,D[mask]*factor)
        Q=back(proposal)
        q=Q@a["K"][0].T
        u,v=(q[:,:2]/np.maximum(q[:,2:],.01)).T
        off=(u<-1)|(u>513)|(v<-1)|(v>321)
        hidden=Q[:,2]>1.025*z0[np.floor(v).astype(int).clip(0,319),np.floor(u).astype(int).clip(0,511)]
        use=(off|hidden)&(Q[:,2]>.05)&(proposal>.08)&((foreground|shape)[mask])
        if factor<.96:use &= foreground[mask]
        z[use]=proposal[use]
    if anchored(mode):
        # Where the observational tests disagree retain a soft prior, then let the
        # true source reconstruction loss penalise any actual source-view leakage.
        zs=D[mask]
        close=foreground[mask]&(zs>.12)
        z[close]=np.minimum(z[close],.9*zs[close])
    xyz=back(z)
    check=(xyz@T[:3,:3].T+T[:3,3])@K.T
    assert np.max(abs(check[:,:2]/check[:,2:]-np.stack([x+.5,y+.5],1)))<.001
    f=f"{i:02}.png"
    a0,v,p=[rgb(base/f) for base in [b/"A",b/"video",pcdir(b)/"video"]]
    fg=foreground[mask]
    edge=shape[mask]
    colors=signal(b,i,mode)[mask]
    colors[fg]=np.clip((v-.32*blur(v-a0,15))[mask][fg],0,1)
    colors[edge]=np.clip((p-.28*blur(p-a0,15))[mask][edge],0,1)
    if copied(mode):
        _,texture=period(b,i,mode)
        colors[edge]=texture[mask][edge]
    alpha=np.where(fg,.9,np.where(edge,.8,.07))
    if recurring(mode):
        alpha[edge]=.63
    if anchored(mode) or mode in ["Solid","Sculpt","Retain","Copy","Crisp","Front","Blend"]:
        # Preserve the actual generated rail colours and use a contiguous footprint.
        colors[fg]=np.clip((v-.15*blur(v-a0,12))[mask][fg],0,1)
        alpha[fg]=.95
        pts=pc["xyz"].cpu().numpy()
        q=(pts@T[:3,:3].T+T[:3,3])@K.T
        X,Y=np.floor(q[:,:2]/np.maximum(q[:,2:],.01)).astype(int).T
        inside=(X>=0)&(X<512)&(Y>=0)&(Y<320)&(q[:,2]>.05)
        X=X.clip(0,511)
        Y=Y.clip(0,319)
        znew=np.zeros_like(D)
        znew[y,x]=z
        # Only attenuate points that compete with the new surface in the endpoint
        # and expand strongly relative to their apparent size in the source.
        scale=pts[:,2]/np.maximum(q[:,2],.01)
        conflict=inside&foreground[Y,X]&(znew[Y,X]>0)&(scale>1.8)&(q[:,2]<1.08*znew[Y,X])
        pc["opacity"][torch.from_numpy(np.flatnonzero(conflict)).cuda()]*=.1

    if mode in ["Front","Blend"]:
        # Reduce competition from enlarged original splats, not the base wall.
        ix=inside & foreground[Y,X] & (znew[Y,X]>0) & (scale>1.3) & (q[:,2]<1.3*znew[Y,X])
        pc["opacity"][torch.from_numpy(np.flatnonzero(ix)).cuda()]*=.025
        colors[fg]=v[mask][fg]
        alpha[fg]=.975
    if anchored(mode):
        # The target colour of each new foreground sample is derived from video.
        colors[fg]=v[mask][fg] if mode!="Depth" else colors[fg]
        alpha[fg]=.9
        alpha[edge]=.44
    size=np.where(fg,.74 if anchored(mode) or mode in ["Solid","Sculpt","Retain","Copy","Crisp","Front","Blend"] else .61,.68)*z/np.sqrt(K[0,0]*K[1,1])
    N=len(z)
    extra=dict(xyz=xyz,opacity=alpha[:,None],scaling=np.repeat(size[:,None],3,axis=1),
         rotation=np.tile([1.,0,0,0],(N,1)),features_dc=((colors-.5)/.28209479177387814)[:,None,:],
         features_rest=np.zeros((N,3,3)))
    for name,val in pc.items():
        pc[name]=torch.cat([val,torch.as_tensor(extra[name],device=val.device,dtype=val.dtype)],dim=0)
    np.savez_compressed(o/mode/"insert.npz",x=x,y=y,z=z,foreground=fg,edge=edge)
    return dict(added=int(N),near_count=int(fg.sum()),line_count=int(edge.sum()))


def go(n,g):
    k,b,d,a,gen,held=paths(n)
    validate(b,a,gen)
    def aux(x,y):
        scale=2.7 if g in ["Sharp","Shade"] else 2.
        return scale*sf.residual(x,y)-(scale-1)*(x-y).abs().mean(0)
    with patch.object(sf,"R",R),patch.object(sf,"transfer",signal),patch.object(sf,"seed",insert):
        sf.fit(n,g,mode=g,insert=True,method=Path(__file__),video_loss=aux)


if __name__=="__main__":
    for n in range(3):
        for g in sys.argv[1:]:
            if g=="prep":prepare(n)
            elif g=="export":continue
            elif sys.argv[1]=="export":
                with patch.object(sf,"R",R):sf.export(n,g,True)
            else:go(n,g)
