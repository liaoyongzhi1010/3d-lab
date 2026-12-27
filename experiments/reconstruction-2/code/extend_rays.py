"""Project video depths back into the real source. No reference images."""
from structure_fit import paths,rgb,project,cv2,np
from extend_inputs import R,OUT,pcdir
from PIL import Image
import sys
from wide15 import root
def prep(n):
    k,b,d,a,gen,held=paths(n)
    z0=np.load(b/"depth_layers.npy")[0]
    i=gen[-1]
    t=a["T"][i]
    K=a["K"][i]
    k0=a["K"][0]
    s=np.load(d/f"{i:02}.npz")
    z=np.load(root/"results/structure15"/k/"placement.npz")["depth"]
    y,x=np.mgrid[:320,:512]
    xy=np.stack((x+.5,y+.5,np.ones_like(x)),2)
    ray=xy@np.linalg.inv(K).T
    zt=((xy@np.linalg.inv(k0).T)*z0[...,None])@t[2,:3]+t[2,3]
    col,seen,edge=project(np.repeat(zt[...,None],3,2).astype("f"),z0,k0,K,t)
    src=col[...,0]
    assert np.array_equal(s["new"],~seen&~edge)
    out=R/k
    out.mkdir(exist_ok=True,parents=True)
    near=(z<.92*np.median(z0))&((~seen)|edge|(z<.8*src))
    elig=(~seen)|edge|near
    closest=np.full_like(z,np.inf)
    furthest=np.zeros_like(z)
    best=np.full_like(z,99.)
    depth=z.copy()
    for factor in np.exp(np.linspace(-1.1,1.1,65)):
        test=z*factor
        X=(ray*test[...,None]-t[:3,3])@t[:3,:3]
        q=X@k0.T
        u,v=(q[...,:2]/np.maximum(q[...,2:],.01)).transpose(2,0,1)
        zref=cv2.remap(z0,(u-.5).astype("f"),(v-.5).astype("f"),cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)
        visible=(u>=-1)&(u<=513)&(v>=-1)&(v<=321)&(X[...,2]<=1.025*zref)
        ok=(~visible)&(X[...,2]>.05)&elig
        closest[ok]=np.minimum(test[ok],closest[ok])
        furthest[ok]=np.maximum(test[ok],furthest[ok])
        cost=abs(np.log(factor))
        take=(best>cost)&ok
        best[take]=cost
        depth[take]=test[take]
    valid=np.isfinite(closest)
    np.savez_compressed(out/"rays.npz",near=near,eligible=elig,valid=valid,initial=z,best=depth,closest=closest,furthest=furthest,source=src)
    print(k,near.sum(),(near&valid).sum(),(s["new"]&valid).sum())
    v=rgb(b/"video"/f"{i:02}.png")
    old=np.load(root/"results/structure15"/k/"placement.npz")["mask"]
    maps=[v,v*.3+np.stack([near,valid,old],axis=2)*.6,np.where(near[...,None],v,rgb(b/"A"/f"{i:02}.png"))]
    Image.fromarray(np.uint8(255*np.concatenate(maps,axis=1))).save(OUT/f"rays{n}.jpg",quality=88)
if __name__=="__main__":
    for n in range(3):prep(n)
