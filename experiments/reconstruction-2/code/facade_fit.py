"""Single-video optimisation. No evaluation photographs. Fixed cameras, seed and frame order."""
import cv2,sys,json,hashlib,csv
from pathlib import Path
import numpy as np
from facade_data import paths,tracks,reports
from structure_fit import torch,rgb,settings,decode,residual,save,render,start,report,image
from structure_front import old_depth
cv2.setNumThreads(2)
def blur(x,s):return cv2.GaussianBlur(x,(0,0),s)
def plan(n):
    k,b,d,a,gen,held=paths(n)
    v=json.loads((b/"video/complete.json").read_text())
    cams=np.load(b/"video/cameras.npz")
    files=[b/"source.png"]+[b/"A"/f"{i:02}.png" for i in gen[1:]]
    assert hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()==v["sha256_inputs"]
    assert v["scene"]==k and v["seed"]==123 and cams["indices"].tolist()==gen
    assert all(np.array_equal(cams[key],a[key][gen]) for key in ("K","T","timestamps"))
    rng=np.random.default_rng(123)
    return np.concatenate([rng.permutation(gen[1:]) for _ in range(5)]).tolist()

def guides(n):
    k,b,d,a,gen,held=paths(n)
    plan(n)
    yy,xx=np.mgrid[:320,:512].astype("f")
    grid=np.dstack([xx,yy])
    def flow(a,b):
        gray=lambda x:cv2.cvtColor(np.uint8(255*x),cv2.COLOR_RGB2GRAY)
        return cv2.calcOpticalFlowFarneback(gray(a),gray(b),None,.5,4,17,4,7,1.5,0)
    def match(v,u):
        f=flow(v,u)
        q=grid+f
        warp=lambda x:cv2.remap(x,q,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        err=np.linalg.norm(f+warp(flow(u,v)),axis=2)
        diff=blur(abs(v-warp(u)).mean(2),2)
        return np.exp(-(err/2)**2-(diff/.09)**2)*((q[...,0]>=0)&(q[...,0]<511)&(q[...,1]>=0)&(q[...,1]<319))
    for j,i in enumerate(gen[1:],1):
        fn=f"{i:02}.png"
        v=rgb(b/"video"/fn)
        other=[rgb(b/"video"/f"{gen[t]:02}.png") for t in (j-1,j+1) if 0<t<len(gen)]
        w=np.mean([match(v,u) for u in other],axis=0)
        np.save(d/f"conf{i:02}.npy",w.astype("f"))
    print(k,"flow maps ready",flush=True)

def target(b,d,i,g):
    if g in ("Anchor","Trace","Lock","Contour","Support","Outline","Light","Glass","Patch","Fine","Blend","Direct","Hint","Luma","Vista","Joint","Bevel","Trim","Align","Taper"):
        from facade_recipe import complete
        return complete(b,d,i,"Trace" if g=="Anchor" else g)
    fn=f"{i:02}.png"
    v=rgb(b/"video"/fn)
    if g in ("B","Raw","Duo"):return v
    if g=="Ponly":return rgb(b.parent.with_name("facade15-frontpoints-v1")/b.name/"video"/fn)
    A=rgb(b/"A"/fn)
    with np.load(d/f"{i:02}.npz") as masks:
        new=masks["new"]
        visible=masks["visible"]
    if not new.any() and g in ("Lean","Sharp","Arc","Beam","Ponly","Duo"):return A
    c=np.load(d/f"conf{i:02}.npy")
    # Correct global exposure and attenuate local low-frequency drift.
    delta=v-A
    bias=np.median(delta[visible],axis=0)
    low=blur(delta,7)
    high=delta-low
    mag=abs(low-bias).mean(2,keepdims=True)
    limit=np.exp(-(mag/.11)**2)
    trusted=A+.90*high+limit*low
    gate=blur(new.astype("f"),2)[...,None]
    cf=c[...,None]
    if g in ("Guard","Fix"):
        t=A+(.35+.55*cf)*high+(.20+.8*cf)*limit*(low-bias)
    elif g=="Mix":
        t=A+(.5+.45*cf)*high+(.28+.6*cf)*(low-bias)
    elif g=="Calm":
        t=A+(.25+.34*cf)*high+.48*limit*(low-bias)
    elif g in ("Edge","Prior","Strip","Soft","Tone"):
        # When the generated region is a flat black occluder the optical flow
        # can be perfectly self-consistent. Reject it using the visible rows.
        prior=visible.astype("f")
        count=blur(prior.mean(1),4).reshape(-1,1,1)
        row=blur((A*prior[...,None]).mean(1),4).reshape(-1,1,3)/np.maximum(count,.001)
        lum=blur(v.mean(2),6)[...,None]
        dark=(lum<.048)&(row.mean(2,keepdims=True)>.14)
        color=low-bias
        compatible=np.exp(-np.square(mag/.14))*(~dark)
        texture=(.20+.80*cf)*np.sqrt(compatible)
        # Preserve the initial scene away from holes and at their boundaries.
        trusted=A
        scale=.55 if g=="Edge" else .25
        t=A+scale*texture*high+.62*compatible*color
        if g in ["Strip","Soft","Tone"]:
            gap=(row-A)
            extent=cv2.distanceTransform(new.astype("uint8"),cv2.DIST_L2,5)
            weight=(1-np.exp(-extent/28))[...,None]
            weight*=np.clip(count/.2,0,1)
            gain={"Strip":.62,"Soft":.30,"Tone":.50}[g]
            t+=gain*weight*gap*(1-compatible*.75)
        if g=="Tone":
            trusted=A+.45*limit*(v-A)
            t+=.23*texture*high
    elif g in ("Frame","Local","Plain","Span"):
        # Reject broad black failures. Emphasize long contrasts stable in adjacent frames.
        trusted=A
        lum=v.mean(2)
        dark=float(np.mean((lum<.045)[new])) if new.any() else 0
        invalid=float(np.mean((lum<.045)[visible]))
        collapsed=dark>max(.18,2*invalid)
        t=A+.25*(.2+.8*cf)*np.sqrt(limit)*high+.62*limit*(low-bias)
        if not collapsed and new.any():
            support=np.zeros_like(lum)
            lines=cv2.createLineSegmentDetector().detect(np.uint8(lum*255))[0]
            if lines is not None:
                for x,y,X,Y in lines.reshape(-1,4):
                    u,w=int((x+X)*.5),int((y+Y)*.5)
                    if not new[w,u] or np.hypot(x-X,y-Y)<33:continue
                    cv2.line(support,(round(x),round(y)),(round(X),round(Y)),1.,23)
            f=blur(support,7)[...,None]
            q=cf*.6+.4
            strength=np.maximum(.12,f) if g=="Local" else np.maximum(.46,f)
            if g=="Span":
                strength=.20+.8*np.minimum(1.,blur(support,17)[...,None]*2)
            if g=="Plain":strength=np.full_like(q,.75)
            amp=(.8 if g=="Local" else .68)
            alt=A+.90*q*high+amp*q*(low-bias)
            t=t+strength*(alt-t)
    elif g in ("Row","Wall","Band","Rim","Twin","Select","Cross","Line","Fade","Smooth","Stable","Pair","Lean","Sharp","Arc","Beam"):
        # Continue local colour horizontally from the last visible strip.
        # A smooth directional prior permits small texture, not sharp duplicated objects.
        trusted=A
        yy,xx=np.mgrid[:320,:512]
        right=bool(new[:,256:].sum()>=new[:,:256].sum())
        dist=np.where(visible,xx if right else 511-xx,0).max(1)
        dist=cv2.medianBlur(dist.astype("f")[:,None],5).ravel()
        side=dist[:,None]-(xx if right else 511-xx)
        anchor=np.clip((dist[:,None]-9-np.abs(side)%48),0,511).astype("f")
        if not right:anchor=511-anchor
        row=cv2.remap(blur(A,2.0),anchor,yy.astype("f"),cv2.INTER_LINEAR)
        mean=cv2.blur(row,(33,5))
        ramp=np.clip((-side-2)/26,0,1)[...,None]*(dist[:,None,None]>55)
        ring=np.exp(-np.square(abs(mean-A).mean(2,keepdims=True)/.31))
        base=A+.75*ramp*ring*(mean-A)
        # Reject unsupported occluders. Preserve a fraction of crisp high-pass change.
        mismatch=abs(low-bias).mean(2,keepdims=True)
        bad=(mismatch>.25)
        sound=np.exp(-np.square(mismatch/.18))
        stable=.25+.75*cf
        if g in ("Fade","Smooth","Stable","Pair","Lean","Sharp","Arc","Beam"):
            # Steer the low frequencies using support near the frontier. Smooth the
            # extension along y, avoid tiling and use low opacity for uncertain birth.
            mean=cv2.blur(row,(67,13))
            change=mean-A
            reliable=np.exp(-(blur(abs(change).mean(2),10)/.22)**2)[...,None]
            extent=cv2.distanceTransform(new.astype("uint8"),cv2.DIST_L2,5)
            wt=blur((ramp*reliable*change),10)
            amp={"Lean":.62,"Sharp":.78,"Arc":.65,"Beam":.80,"Smooth":.54,"Fade":.82,"Stable":.75,"Pair":.80}[g]
            smooth=A+amp*wt
            if g in ("Lean","Sharp","Arc","Beam"):
                alt=rgb(b.parent.with_name("facade15-frontpoints-v1")/b.name/"video"/fn)
                lo=blur(alt-A,7)
                local=alt-A-lo
                # Use the second condition to discard contradictory silhouettes.
                support=np.exp(-np.square(abs(lo).mean(2,keepdims=True)/.19))
                agree=np.exp(-np.square(blur(abs(alt-v).mean(2),6)[...,None]/.12))
                gate0=np.exp(-np.square(blur(abs(mean-A).mean(2),10)[...,None]/.115))
                strength=.38+.62*gate0
                smooth=A+amp*strength*wt
                pick=stable*sound/(stable*sound+support+.0001)
                detail=pick*high*sound+(1-pick)*local*support
                lowder=pick*(low-bias)*sound+(1-pick)*lo*support
                if g=="Lean":t=smooth+(.18+.36*agree)*detail+.14*lowder
                elif g=="Sharp":t=smooth+(.40+.41*agree)*detail+.25*lowder
                elif g=="Arc":t=smooth+(.14+.55*agree)*detail+.18*lowder
                elif g=="Beam":t=smooth+.34*local*support+.20*high*sound+.25*lowder
            elif g=="Smooth":
                t=smooth+.29*sound*stable*high+.22*sound*(low-bias)
            elif g=="Fade":
                t=smooth+.43*sound*stable*high+.18*sound*(low-bias)
            elif g=="Stable":
                t=smooth+.21*stable*sound*high+.15*sound*(low-bias)
            else:
                alt=rgb(b.parent.with_name("facade15-frontpoints-v1")/b.name/"video"/fn)
                lo=blur(alt-A,7)
                support=np.exp(-np.square(abs(lo).mean(2,keepdims=True)/.15))
                t=smooth+.24*stable*sound*high+.33*support*(alt-A-lo)+.18*sound*(low-bias)
        elif g=="Row":t=base+.26*stable*sound*high
        elif g=="Wall":t=.36*A+.64*base+.38*stable*sound*(high+.6*(low-bias))
        elif g=="Band":t=base+.60*stable*sound*high+.31*sound*(low-bias)
        elif g=="Rim":t=base+.78*stable*sound*high+.30*sound*(low-bias)+.18*ramp*ring*(row-mean)
        else:
            p=rgb(b.parent.with_name("facade15-frontpoints-v1")/b.name/"video"/fn)
            lo=blur(p-A,7)
            diff=p-A-lo
            pc_bias=np.median((p-A)[visible],axis=0)
            support=np.exp(-np.square(abs(lo-pc_bias).mean(2,keepdims=True)/.22))
            agree=np.exp(-np.square(blur(abs(p-v).mean(2),5)[...,None]/.16))
            if g=="Twin":t=base+.65*support*diff+.36*support*(lo-pc_bias)
            elif g=="Select":
                mix=blur((support/(sound+support+.01))[...,0],4)[...,None]
                t=base+.76*((1-mix)*sound*(high+.47*(low-bias))+mix*support*(diff+.47*(lo-pc_bias)))
            elif g=="Cross":
                t=base+.36*(1+agree)*(sound*high+support*diff)+.18*(sound*(low-bias)+support*(lo-pc_bias))
            else:
                t=base+.75*support*diff+.45*support*(lo-pc_bias)+.25*agree*sound*high
    else:raise ValueError(g)
    return np.clip((1-gate)*trusted+gate*t,0,1).astype("f")

def seed(pc,b,d,a,i,g,color):
    K,T=a["K"][i],a["T"][i]
    z0=np.load(b/"depth_layers.npy")[0]
    depth=old_depth(pc,K,T)
    mask=np.load(d/f"{i:02}.npz")["new"]
    y,x=np.where(mask)
    if not len(y):return 0
    ray=np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T
    init=depth[y,x]
    Z=np.where(init>.12,init,np.median(z0))
    ok=np.zeros(len(Z),bool)
    xyz=np.zeros((len(Z),3))
    z=np.zeros(len(Z))
    for r in (.92,.99,.83,1.05,.73,1.2,.60,1.5):
        u=Z*r
        q=(ray*u[:,None]-T[:3,3])@T[:3,:3]
        proj=q@a["K"][0].T
        X,Y=(proj[:,:2]/np.maximum(proj[:,2:],.001)).T
        off=(X<-2)|(X>514)|(Y<-2)|(Y>322)
        occluded=q[:,2]>1.05*z0[np.floor(Y).astype(int).clip(0,319),np.floor(X).astype(int).clip(0,511)]
        choose=(~ok)&(off|occluded)&(q[:,2]>.08)&(u>.06)
        xyz[choose]=q[choose]
        z[choose]=u[choose]
        ok|=choose
    N=int(ok.sum())
    y,x,z=y[ok],x[ok],z[ok]
    cf=np.load(d/f"conf{i:02}.npy")[y,x]
    alpha=.12+.46*cf
    if g=="Raw":alpha[:]=.64
    if g in ("Anchor","Trace","Lock","Contour","Support","Outline","Light","Glass","Patch","Fine","Blend","Direct"):alpha[:]=.49
    if g in ("Anchor","Trace","Lock","Contour","Support","Outline","Light","Glass","Patch","Fine","Blend","Direct","Hint","Luma","Vista","Joint","Bevel","Trim","Align","Taper") and g not in ("Anchor","Trace","Lock","Contour","Support","Outline","Light","Glass","Patch","Fine","Blend","Direct"):alpha[:]=.10
    if g in ("Fade","Smooth","Stable","Pair","Lean","Sharp","Arc","Beam"):alpha[:]=.14
    if g in ("Row","Wall","Band","Rim","Twin","Select","Cross","Line"):alpha[:]=.50
    if g in ("Local","Frame","Span","Plain"):alpha=.25+.48*cf
    if g in ("Edge","Soft","Strip","Tone"):alpha=.08+.22*cf
    if g in ("Anchor","Trace","Lock","Contour","Support","Outline","Light","Glass"):
        amp={"Anchor":.25,"Trace":.25,"Lock":.16,"Contour":.33,"Support":.23,"Outline":.60,"Light":.065,"Glass":.84}[g]
        v=rgb(b/"A"/f"{i:02}.png")
        salient=abs((color-v)-blur(color-v,4)).mean(2)
        alpha=.075+amp*np.minimum(1.,blur(salient,2)[y,x]/.035)
    size=.68*z/np.sqrt(K[0,0]*K[1,1])
    extra=dict(xyz=xyz[ok],opacity=alpha[:,None],scaling=np.repeat(size[:,None],3,axis=1),
        rotation=np.tile([1.,0,0,0],(N,1)),features_dc=((color[y,x]-.5)/.28209479177387814)[:,None,:],features_rest=np.zeros((N,3,3)))
    for key,val in pc.items():
        pc[key]=torch.cat([val,torch.as_tensor(extra[key],device=val.device,dtype=val.dtype)],dim=0)
    np.savez_compressed(d/g/"placed.npz",x=x,y=y,z=z)
    return N

def fit(n,g):
    k,b,d,a,gen,held=paths(n)
    dest=d/g
    dest.mkdir(exist_ok=True)
    if (dest/"stats.json").exists():return
    seq=plan(n)
    K,T=a["K"],a["T"]
    torch.cuda.empty_cache()
    t=start(g,12000)
    pc=torch.load(b/"layers.pt",weights_only=True,map_location="cuda")
    if g in ("Anchor","Trace","Lock","Contour","Support","Outline","Light","Glass","Patch","Fine","Blend","Direct","Hint","Luma","Vista","Joint","Bevel","Trim","Align","Taper","Lean","Sharp","Arc","Beam","Twin","Select","Pair","Cross","Line","Ponly","Duo") and n!=2:
        from extend_fit import validate
        validate(b,a,gen)
    mode=g
    if g in ("Lean","Arc","Sharp","Beam") and max(np.load(d/f"{i:02}.npz")["new"].sum() for i in gen[1:])<100:
        mode="Stable"
    colors={i:target(b,d,i,mode) for i in gen[1:]}
    added=0 if g in ("B","Ponly","Duo","Fix","Prior","Stable","Arc") else seed(pc,b,d,a,gen[-1],g,colors[gen[-1]])
    # A proximal position prior applies only to old Gaussians.
    original=pc["xyz"].detach().clone()
    original_count=len(original)-added
    pc["opacity"]=torch.logit(pc["opacity"],eps=1e-6)
    pc["scaling"]=pc["scaling"].clamp_min(1e-8).log()
    opt=torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=settings["lr"][key]) for key,x in pc.items()],eps=1e-8)
    src=image(b/"source.png")
    colors={i:torch.from_numpy(x).cuda().permute(2,0,1) for i,x in colors.items()}
    if g=="Anchor":
        # Preserve stable contrast on the final generated view throughout fitting.
        last=gen[-1]
        src_pc=target(b,d,last,"Ponly")
        new=np.load(d/f"{last:02}.npz")["new"]
        from facade_trace import aligned
        support=aligned(b,last,src_pc,new)[...,0]*new
        edge=torch.from_numpy(support.astype("f")).cuda()
        np.save(dest/"edge.npy",support)
    with (dest/"trace.csv").open("w") as fd:
        print("step,frame,source,aux",file=fd)
        for step,i in enumerate(seq,1):
            opt.zero_grad(set_to_none=True)
            p=decode(pc)
            main=residual(render(p,K[0],T[0]),src).mean()
            pred=render(p,K[i],T[i])
            aux=residual(pred,colors[i]).mean()
            if g=="Duo":
                other=image(b.parent.with_name("facade15-frontpoints-v1")/b.name/"video"/f"{i:02}.png")
                aux=.5*(aux+residual(pred,other).mean())
            loss=main+.5*aux
            if g=="Anchor" and step%2==0:
                endpoint=render(p,K[last],T[last])
                hold=residual(endpoint,colors[last])
                loss=loss+.05*(hold*edge).sum()/edge.sum().clamp_min(2300)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            if g in ("Anchor","Trace","Lock","Contour"):
                with torch.no_grad():pc["xyz"][:original_count].lerp_(original[:original_count],.07)
            print(step,i,main.item(),aux.item(),sep=",",file=fd)
    with torch.no_grad():
        p=decode(pc)
        assert all(torch.isfinite(x).all() for x in p.values())
        for i in gen:save(render(p,K[i],T[i]),dest/f"{i:02}.png")
        torch.save({key:x.cpu() for key,x in p.items()},dest/"final.pt")
    report(t,dest/"stats.json",scene=k,group=g,steps=len(seq),added=added,sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

@torch.no_grad()
def export(n,g):
    k,b,d,a,gen,held=paths(n)
    pc=torch.load(d/g/"final.pt",weights_only=True,map_location="cuda")
    for i in held:save(render(pc,a["K"][i],a["T"][i]),d/g/f"{i:02}.png")

if __name__=="__main__":
    for n in map(int,sys.argv[2].split(",")):
        if sys.argv[1]=="flow":guides(n)
        else:
            for g in sys.argv[3:]:{"fit":fit,"export":export}[sys.argv[1]](n,g)
