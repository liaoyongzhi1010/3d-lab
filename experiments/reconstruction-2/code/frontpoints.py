"""Validation only. Condition ViewCrafter on a single front-surface RGB point cloud."""
import prepare as p
import json,sys,shutil,time,hashlib
import numpy as np
from PIL import Image
from pathlib import Path
cases={"hard":("kitchen20-v1","21e794f71e31becb"),
       "kitchen":("re10k-pilot-01","21e794f71e31becb"),
       "hall":("re10k-pilot-01","20d86cff490c0c42"),
       "sofa":("re10k-pilot-01","34b0658a5c200cdf")}
def setup(case):
    version,k=cases[case]
    assert p.scenes[k][0]=="validation"
    base=p.root/"results"/version/k
    spec=json.loads((Path(__file__).resolve().parents[1]/"configs/kitchen20.json").read_text()) if case=="hard" else p.cfg.copy()
    assert spec["version"]==version
    p.cfg.update(spec)
    p.cfg["version"]=version+"-frontpoints-v1"
    p.gen,p.held=spec["trajectory"],spec["holdout"]
    assert not set(p.gen)&set(p.held) and len(p.gen)==25
    target=p.root/"results"/p.cfg["version"]/k
    return k,base,target
def generate(case,stage):
    k,base,d=setup(case)
    gen=p.gen
    b=json.loads((base/"video/complete.json").read_text())
    inputs=[base/"source.png"]+[base/"A"/f"{i:02}.png" for i in gen[1:]]
    assert hashlib.sha256(b"".join(f.read_bytes() for f in inputs)).hexdigest()==b["sha256_inputs"]
    if stage=="video":
        import video
        video.main(k)
        after=json.loads((d/"video/complete.json").read_text())
        assert all(after[f]==b[f] for f in ("options","seed","scene"))
        assert after["sha256_inputs"]!=b["sha256_inputs"]
        return
    assert stage=="points"
    if (d/"A.json").exists(): return
    assert not (d/"video").exists()
    import torch
    from pytorch3d.renderer import PointsRasterizationSettings,PointsRasterizer,AlphaCompositor,PointsRenderer
    from pytorch3d.structures import Pointclouds
    from pytorch3d.utils import cameras_from_opencv_projection
    from scene import start,report
    t=start("point_condition",48000)
    (d/"A").mkdir(exist_ok=True,parents=True)
    for f in ("source.png","poses.npz"): shutil.copyfile(base/f,d/f)
    a=np.load(d/"poses.npz")
    assert gen==list(a["trajectory"])
    H,W=p.H,p.W
    def gpu(x):return torch.as_tensor(x,dtype=torch.float32,device="cuda")
    color=gpu(np.array(Image.open(base/"source.png").convert("RGB")))/255
    depth=gpu(np.load(base/"depth_layers.npy")[0])
    K,T=gpu(a["K"]),gpu(a["T"])
    y,x=torch.meshgrid(torch.arange(H,device="cuda"),torch.arange(W,device="cuda"),indexing="ij")
    xyz=(torch.stack([x+.5,y+.5,torch.ones_like(x)],dim=-1)@torch.linalg.inv(K[0]).T)*depth[...,None]
    assert torch.isfinite(xyz).all() and depth.min()>0
    cloud=Pointclouds(points=xyz.reshape(1,-1,3),features=color.reshape(1,-1,3))
    opts=PointsRasterizationSettings(image_size=(H,W),radius=.01,points_per_pixel=10,bin_size=0)
    renderer=PointsRenderer(rasterizer=PointsRasterizer(raster_settings=opts),compositor=AlphaCompositor())
    rows=[]
    with torch.no_grad():
        for i in gen:
            cam=cameras_from_opencv_projection(T[i:i+1,:3,:3],T[i:i+1,:3,3],K[i:i+1],gpu([[H,W]]))
            proj=cam.transform_points_screen(xyz.reshape(1,-1,3))[0,:,:2].reshape(H,W,2)
            q=xyz@T[i,:3,:3].T+T[i,:3,3]
            uv=q@K[i].T
            valid=q[...,2]>.1
            err=(proj-uv[...,:2]/uv[...,2:]).abs()[valid].max().item()
            assert err<.015,err
            render=renderer(cloud,cameras=cam)[0].clamp(0,1)
            if i==0:
                check=(render-color).abs().mean().item()*255
                print("source MAE",check,flush=True)
                assert check<12
                render=color
            Image.fromarray((render*255).round().byte().cpu().numpy()).save(d/"A"/f"{i:02}.png")
            rows.append(dict(frame=i,black_fraction=float((render.amax(-1)==0).float().mean()),max_projection_error_px=err))
    report(t,d/"A.json",scene=k,base=base.parent.name,source_mae_before_restore=check,
           points=H*W,radius=.01,points_per_pixel=10,bin_size=0,conditioning="front RGB points",frames=rows)
if __name__=="__main__":generate(*sys.argv[1:])
