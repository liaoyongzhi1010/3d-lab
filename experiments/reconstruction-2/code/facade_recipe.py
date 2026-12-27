"""Conditional transfer of straight boundaries and coherent colour. Uses only cached predictions."""
from facade_fit import np,cv2,blur,rgb
def complete(b,d,i,g):
    f=f"{i:02}.png"
    A=rgb(b/"A"/f)
    m=np.load(d/f"{i:02}.npz")
    new=m["new"]
    if new.sum()<100:return A
    visible=m["visible"]
    v=rgb(b/"video"/f)
    p=rgb(b.parent.with_name("facade15-frontpoints-v1")/b.name/"video"/f)
    # Estimate a smooth strip of visible colour along each row.
    right=bool(new[:,256:].sum()>=new[:,:256].sum())
    yy,xx=np.mgrid[:320,:512]
    if not right:xx=511-xx
    last=np.where(visible,xx,0).max(1)
    last=cv2.medianBlur(last.astype("f")[:,None],5).reshape(-1,1)
    delta=xx-last
    weight=np.exp(-np.square((delta+20)/18))*visible
    row=(A*weight[...,None]).sum(1)/np.maximum(weight.sum(1)[:,None],1.)
    row=cv2.GaussianBlur(row,(1,25),5).astype("f")[:,None,:]
    bias=blur(abs(row-A).mean(2),8)[...,None]
    spread=(np.clip(-np.expm1(-np.maximum(delta,0)/28),0,1)*np.minimum(weight.sum(1)[:,None]/12,1))[...,None].astype("f")
    err=np.exp(-np.square(bias/.20))
    # A local change can be useful when the two generations agree that the
    # original splats were blurred. Suppress large areas of flat hallucination.
    def parts(x):
        offset=np.median((x-A)[visible],axis=0)
        diff=blur(x-A,8)
        mag=blur(abs(diff-offset).mean(2),5)[...,None]
        return diff-offset,x-A-diff,mag
    u,h,du=parts(v)
    w,r,dw=parts(p)
    weight0=np.load(d/f"conf{i:02}.npy")[...,None]
    conf1=np.exp(-np.square(du/.16))*(.6+.4*weight0)
    conf2=np.exp(-np.square(dw/.16))
    trust=blur(abs(v-p).mean(2),5)[...,None]
    agree=np.exp(-np.square(trust/.12))
    blend=conf1/(.005+conf1+conf2)
    detail=blend*h+(1-blend)*r
    lower=blend*u+(1-blend)*w
    # A high and uniform discrepancy is usually a spurious foreground.
    quality=np.maximum(conf1,conf2)
    bad=min(float(du[new].mean()),float(dw[new].mean()))
    gate=blur(new.astype("f"),2)[...,None]
    base=A+blur(spread*err*(row-A),12)*.84
    if g in ("Support","Outline","Light","Glass","Trace","Lock","Contour"):
        # Maintain a smooth base wherever video colours cannot be trusted.
        # Give isolated vertical lines support only when they cover a sizeable
        # fraction of the new area's height and stay away from a colour collapse.
        safe=blur((np.abs(v-p).mean(2)),12)[...,None]
        reliable=np.exp(-np.square(safe/.21))
        coverage=blur(np.maximum(conf1,conf2)[...,0],10)[...,None]
        spread0=spread*err
        context=np.exp(-np.square(blur(abs(row-A).mean(2),10)[...,None]/.125))
        # Keep the low frequency extrapolation smooth even where shelf texture is strong.
        prior=A+.84*blur(spread0*(row-A),16)
        wc=quality*(.42+.58*reliable)
        tgt=prior+.15*wc*lower+.13*wc*detail
        def vertical(rgb):
            z=np.zeros_like(new,dtype="f")
            found=cv2.createLineSegmentDetector().detect(np.uint8(rgb.mean(2)*255))[0]
            if found is not None:
                for X,Y,U,V in found.reshape(-1,4):
                    if not new[int((Y+V)/2),int((X+U)/2)]:continue
                    if abs(X-U)>.2*abs(Y-V) or abs(Y-V)<60:continue
                    cv2.line(z,(round(X),round(Y)),(round(U),round(V)),1.,21)
            return blur(z,5)[...,None]
        e1,e2=vertical(v),vertical(p)
        # The second condition is preferred only near a well supported contour.
        factor={"Trace":.0,"Support":.35,"Outline":.90,"Glass":1.22,"Light":.18,"Lock":.37,"Contour":.55}[g]
        level=blur((e1*conf1**.28+e2*conf2**.28)[...,0],4)[...,None]
        hr=(e1*conf1**.28*(h+.42*u)+e2*conf2**.28*(r+.42*w))/(.5+level)
        area=float(new.mean())
        # Unreliable late occluders move much of the frame at once.
        fidelity=np.exp(-np.square(min(np.mean(du[new]),np.mean(dw[new]))/.18))
        tgt+=factor*hr*(.25+.75*fidelity)*(.4+.6*coverage)
        if g in ("Trace","Lock","Contour"):
            # Suppress lines that the two videos place on opposite colour fields.
            # Penalise changes in near-uniform regions.
            pr=blur(err*spread*(row-A),18)
            ht=hr*(.24+.76*fidelity)*(.40+.60*coverage)
            edge_ok=np.exp(-(np.maximum(0,safe-.14)/.17)**2)
            transfer=wc*lower
            tgt=A+.80*pr+.14*transfer+.135*wc*detail
            tgt+=factor*edge_ok*(ht+.08*wc*detail)
        if g=="Trace":
            # Keep a small residual on uncertain surfaces. Restore the contrast of
            # long edges only when they persist after aligning another PC frame.
            from facade_trace import aligned
            keep=aligned(b,i,p,new)
            lowpass=blur(tgt-A,5)
            tgt=A+lowpass+.24*(tgt-A-lowpass)
            # A single source prevents duplicated, spatially offset edges.
            tgt+=keep*(.87*r+.45*w)
            tgt+=.06*wc*detail*(1-keep)
        if g in ("Glass","Support"):
            tgt+=.18*wc*detail
    elif g in ("Patch","Fine","Blend","Direct"):
        # Keep only source-supported texture on strongly disputed surfaces.
        # Sample a reflected strip, prevent crossing object boundaries and
        # compensate broad colour shifts across the strip.
        sample=last-8-np.abs(72-(np.maximum(delta,0)+72)%144)
        if not right:sample=511-sample
        strip=cv2.remap(A,sample.astype("f"),yy.astype("f"),cv2.INTER_LINEAR)
        fine=strip-blur(strip,4)
        coarse=blur(strip,4)
        safe=np.exp(-np.square(blur(abs(coarse-A).mean(2),6)[...,None]/.135))
        inside=cv2.remap(visible.astype("f"),sample.astype("f"),yy.astype("f"),cv2.INTER_LINEAR)
        safe*=blur(inside,4)[...,None]
        # Avoid adding unverified edges where both conditions disagree with geometry.
        match=np.exp(-np.square(blur(abs(row-A).mean(2),6)[...,None]/.16))
        lowbase=A+blur(spread*match*(row-A),11)*.86
        # Use camera-conditioned evidence with a soft rejection of large disagreements.
        a=blur(abs(u).mean(2),15)[...,None]
        b1=blur(abs(w).mean(2),15)[...,None]
        choice=np.exp(-np.square(a/.16))
        choice=choice/(choice+np.exp(-np.square(b1/.16))+.005)
        grad=(choice*h+(1-choice)*r)
        low1=choice*u+(1-choice)*w
        if g=="Patch":
            tgt=lowbase+.72*safe*fine+.36*grad*quality+.14*lower*quality
        elif g=="Fine":
            tgt=lowbase+.38*safe*fine+.26*grad*quality+.16*lower*quality
        else:
            # Detect sustained vertical transitions in the two videos independently.
            def strong(x):
                mask=np.zeros_like(new,dtype="f")
                lines=cv2.createLineSegmentDetector().detect(np.uint8(x.mean(2)*255))[0]
                if lines is not None:
                    for a,b,c,d in lines.reshape(-1,4):
                        if abs(d-b)<48 or abs(a-c)>.25*abs(d-b):continue
                        if not new[int((b+d)/2),int((a+c)/2)]:continue
                        cv2.line(mask,(round(a),round(b)),(round(c),round(d)),1.,28)
                return blur(mask,9)[...,None]
            l1,l2=strong(v),strong(p)
            m1=choice*l1*np.sqrt(conf1)
            m2=(1-choice)*l2*np.sqrt(conf2)
            amp=1. if g=="Direct" else .69
            tgt=lowbase+.35*safe*fine+.18*detail*quality+.15*lower*quality
            tgt+=amp*(m1*(h+.45*u)+m2*(r+.45*w))
    elif g in ("Hint","Luma","Vista","Joint"):
        low=.19*lower*quality
        if g=="Luma":
            tgt=base+low+.12*detail*quality
        elif g=="Hint":
            tgt=base+low+.42*detail*quality
        elif g=="Vista":
            tgt=base+low+(.3+.5*agree)*detail*quality
        else:
            tgt=base+low+.5*detail*quality+.22*agree*lower
    else:
        # Raw V and P often suggest different occluders. Prefer stable long lines,
        # reject contours that lead to strong colour changes across large patches.
        def lines(x):
            z=np.zeros_like(new,dtype="f")
            found=cv2.createLineSegmentDetector().detect(np.uint8(x.mean(2)*255))[0]
            if found is not None:
                for a,b,c,d in found.reshape(-1,4):
                    if not new[int((b+d)/2),int((a+c)/2)] or np.hypot(a-c,b-d)<38:continue
                    cv2.line(z,(round(a),round(b)),(round(c),round(d)),1.,16)
            return blur(z,6)[...,None]
        e1,e2=lines(v),lines(p)
        anchor=base+.20*detail*quality+.14*lower*quality
        if g=="Bevel":
            tgt=anchor+.72*e1*conf1**.45*(h+.47*u)+.44*e2*conf2**.45*(r+.41*w)
        elif g=="Trim":
            tgt=anchor+.72*e1*conf1**.65*h+.72*e2*conf2**.65*r
        elif g=="Align":
            tgt=anchor+.54*np.maximum(e1,e2)*quality**.4*(detail+.4*lower)
        elif g=="Taper":
            tgt=anchor+.34*e1*conf1**.65*h+.33*e2*conf2**.65*r
        else:raise ValueError(g)
    return np.clip(A+gate*(tgt-A),0,1).astype("f")
