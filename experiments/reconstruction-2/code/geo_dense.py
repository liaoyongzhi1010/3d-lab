"""One-time targeted insertion and paired TTO. No reference target photos."""
import json,sys,hashlib,time,csv
from pathlib import Path
from unittest.mock import patch
import numpy as np
import geo_tta as old
from geo_tta import p,digest,cases
from PIL import Image

version="geo-dense-v1"
out=p.root/"results"/version
variants=("dense","direct","direct_dense")
# In target pixels, isotropic standard deviation. Keep opacity finite at both ends.
rule=dict(frame="last generated camera",scale_px=.85,opacity=.5,depth_ratio=.95,occlusion_ratio=1.03,
          sample_stride=1,initial_color="video RGB",resample=False,prune=False)
def folders(c):
    k,b,v,d=old.paths(c)
    return k,d,out/k
def validate(c):
    k,d,r=folders(c)
    a=old.configure(c)
    info=json.loads((d/"gates/timing.json").read_text())
    assert p.gen==info["trajectory"] and p.held==info["held"]
    for f,h in info["inputs"].items():assert digest(d/f)==h
    for f,h in info["code"].items(): assert digest(Path(__file__).with_name(f))==h
    assert digest(d/"geo/final.pt")==json.loads((d/"geo/check.json").read_text())["final_sha256"]
    return a
def seed(c):
    k,d,r=folders(c)
    a=validate(c)
    import torch,cv2
    import scene as sc
    from scipy.ndimage import distance_transform_edt
    if (r/"seed.json").exists():return
    r.mkdir(exist_ok=True,parents=True)
    t=sc.start("insert",48000)
    end=p.gen[-1]
    pc=torch.load(d/"layers.pt",map_location="cuda",weights_only=True)
    K,T=a["K"][end],a["T"][end]
    W,H=p.W,p.H
    # Splat camera z and a constant with the same transmittance, then divide.
    @torch.no_grad()
    def estimate_depth():
        fx,fy=sc.focal2fov(K[0,0],W),sc.focal2fov(K[1,1],H)
        P=sc.getProjectionMatrix(.01,100.,fx,fy,2*K[0,2]/W-1,2*K[1,2]/H-1).cuda().T
        V=torch.as_tensor(T,dtype=torch.float32,device="cuda").T
        C=-V[3,:3]@V[:3,:3].T
        xyz=pc["xyz"]
        z=(xyz@V[:3,2]+V[3,2])
        colors=torch.stack((z,torch.ones_like(z),torch.zeros_like(z)),dim=1).contiguous()
        premul=sc.render_predicted(sc.render_cfg,pc,V,V@P,P,C,(fx,fy),(H,W),V.new_zeros((3,)),1,
                override_color=colors)["render"].cpu().numpy()
        alpha=premul[1]
        Z=premul[0]/np.maximum(alpha,1e-6)
        good=(alpha>.05)&np.isfinite(Z)&(Z>.02)
        assert good.any()
        nearest=distance_transform_edt(~good,return_distances=False,return_indices=True)
        Z=Z[tuple(nearest)]
        return cv2.medianBlur(Z.astype("f"),5),alpha
    depth,alpha=estimate_depth()
    gate=np.load(d/"gates"/f"{end:02}.npz")
    mask=gate["geo"]>0
    assert np.array_equal(mask,gate["new"])
    y,x=np.where(mask)
    depth0=np.load(d/"depth_layers.npy")[0]
    rays=np.stack([x+.5,y+.5,np.ones_like(x)],axis=1)@np.linalg.inv(K).T
    z=depth[y,x]*rule["depth_ratio"]
    X=(rays*z[:,None]-T[:3,3])@T[:3,:3]
    uvz=X@a["K"][0].T
    u,v=np.floor(uvz[:,:2]/np.maximum(uvz[:,2:],1.e-7)).astype(int).T
    inview=(u>=0)&(v>=0)&(u<W)&(v<H)&(X[:,2]>.01)
    hidden=X[:,2]>rule["occlusion_ratio"]*depth0[v.clip(0,H-1),u.clip(0,W-1)]
    ok=(~inview|hidden)&np.isfinite(X).all(1)&(z>.02)
    y,x,z,X=y[ok],x[ok],z[ok],X[ok]
    N=len(x)
    assert N>0
    q=(X@T[:3,:3].T+T[:3,3])@K.T
    reproj=np.max(np.abs(q[:,:2]/q[:,2:]-np.stack([x+.5,y+.5],1)))
    assert reproj<.02,reproj
    rgb=np.array(Image.open(d/"video"/f"{end:02}.png").convert("RGB"))[y,x]/255.
    size=rule["scale_px"]*z/np.sqrt(K[0,0]*K[1,1])
    add=dict(xyz=X,opacity=np.full((N,1),rule["opacity"]),scaling=np.repeat(size[:,None],3,axis=1),
         rotation=np.tile([1.,0,0,0],(N,1)),features_dc=((rgb-.5)/.28209479177387814)[:,None,:],
         features_rest=np.zeros((N,3,3)))
    orig=len(pc["xyz"])
    extended={key:torch.cat((val.cpu(),torch.tensor(add[key],dtype=val.dtype)),0) for key,val in pc.items()}
    for key,val in pc.items():assert torch.equal(val.cpu(),extended[key][:orig])
    torch.save(extended,r/"seed.pt")
    used=np.zeros_like(mask)
    used[y,x]=True
    np.savez_compressed(r/"insert.npz",depth=depth,alpha=alpha,used=used)
    sc.report(t,r/"seed.json",case=c,scene=k,rule=rule,frame=end,old=orig,new=N,total=N+orig,
        candidates=int(mask.sum()),rejected=int(mask.sum()-N),median_z=float(np.median(z)),
        z_05_95=np.percentile(z,[5,95]).tolist(),max_reprojection_px=float(reproj),
        source_hidden=int((inview&ok).sum()),outside_source=int((~inview&ok).sum()),
        layers_sha256=digest(d/"layers.pt"),seed_sha256=digest(r/"seed.pt"))
def fit(c):
    k,d,r=folders(c)
    a=validate(c)
    import optimize as opt,torch
    ref=json.loads((d/"geo/stats.json").read_text())
    assert opt.settings==ref["settings"]
    src,_=opt.paths(k)
    assert digest(src/"source.png")==digest(d/"source.png")
    seedinfo=json.loads((r/"seed.json").read_text())
    assert digest(r/"seed.pt")==seedinfo["seed_sha256"]
    def order(f):
        with f.open() as inp:return [(row["step"],row["frame"]) for row in csv.DictReader(inp)]
    expected=order(d/"geo/trace.csv")
    ids={int(i) for _,i in expected}
    assert ids.issubset(p.gen[1:]) and not ids.intersection(p.held)
    selected=sys.argv[3]
    assert selected in variants
    for name in (selected,):
        dense=name in ["dense","direct_dense"]
        full=name in ["direct","direct_dense"]
        run=r/name
        (run/"gates").mkdir(exist_ok=True,parents=True)
        for f,path in [("video",d/"video"),("layers.pt",r/"seed.pt" if dense else d/"layers.pt"),("poses.npz",d/"poses.npz")]:
            if not (run/f).exists():(run/f).symlink_to(path.resolve())
            assert (run/f).resolve()==path.resolve()
        for i in p.gen[1:]:
            f=f"{i:02}.npz"
            if full:
                w=np.full((p.H,p.W),float(i in ids),dtype="f")
                np.savez_compressed(run/"gates"/f,geo=w)
            else:
                if not (run/"gates"/f).exists():(run/"gates"/f).symlink_to((d/"gates"/f).resolve())
                assert digest(run/"gates"/f)==digest(d/"gates"/f)
        (run/"gates/timing.json").write_text(json.dumps(dict(mode=name,frames=sorted(ids),full_frame=full)))
        with patch.object(opt,"paths",lambda _:(src,run)):
            opt.run(k,"geo",local_only=not full,extra_views=p.gen[1:],minimum_free=48000)
        result=run/"geo"
        assert order(result/"trace.csv")==expected
        stats=json.loads((result/"stats.json").read_text())
        assert stats["updates"]==ref["updates"] and stats["gaussians"]==seedinfo["total" if dense else "old"]
        before,after=[torch.load(f,map_location="cpu",weights_only=True) for f in [run/"layers.pt",result/"final.pt"]]
        delta={}
        for key,val in before.items():
            dif=(val-after[key]).abs().flatten(1).amax(1)
            assert torch.isfinite(dif).all()
            delta[key]=[int((dif[:seedinfo["old"]]>1e-7).sum()),int((dif[seedinfo["old"]:]>1e-7).sum())]
        (result/"verified.json").write_text(json.dumps(dict(mode=name,matched_schedule=True,
           n_changed_old_new=delta,sha256=digest(result/"final.pt")),indent=2))
        print(c,name,delta["xyz"],flush=True)
if __name__=="__main__":{"seed":seed,"fit":fit}[sys.argv[1]](sys.argv[2])
