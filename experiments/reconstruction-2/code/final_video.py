"""One video per scene. Point rendering and diffusion run in separate processes."""
import json,sys,shutil,time,hashlib,subprocess
import numpy as np
from PIL import Image
from final_tracks import paths, f, root

def render_condition(k,base,d,gen):
    if (d/"A.json").exists(): return
    assert not (d/"video").exists()
    import torch
    from pytorch3d.renderer import PointsRasterizationSettings,PointsRasterizer,AlphaCompositor,PointsRenderer
    from pytorch3d.structures import Pointclouds
    from pytorch3d.utils import cameras_from_opencv_projection
    from scene import start,report
    t=start("point_condition",12000)
    (d/"A").mkdir(exist_ok=True,parents=True)
    for f in ("source.png","poses.npz"): shutil.copyfile(base/f,d/f)
    a=np.load(d/"poses.npz")
    assert gen==list(a["trajectory"])
    H,W=320,512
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

def generate(k,d,gen):
    import random,torch,torch.utils.checkpoint
    from omegaconf import OmegaConf
    import imageio.v2 as io
    vc=root/"code/ViewCrafter"
    sys.path.insert(0,str(vc))
    from utils.diffusion_utils import instantiate_from_config,image_guided_synthesis,load_model_checkpoint
    H,W=320,512
    assert (d/"A.json").exists()
    v=d/"video"
    if (v/"complete.json").exists():
        print("Using cached video",k)
        return
    v.mkdir(exist_ok=True)
    inputs=[d/"source.png"]+[d/"A"/f"{i:02}.png" for i in gen[1:]]
    sha=hashlib.sha256(b"".join(p.read_bytes() for p in inputs)).hexdigest()
    a=np.load(d/"poses.npz")
    assert gen==a["trajectory"].tolist()
    np.savez(v/"cameras.npz",indices=gen,K=a["K"][gen],T=a["T"][gen],timestamps=a["timestamps"][gen])

    # One 11.2 GiB model. Require a sustained margin for other GPU users.
    quiet=0
    while quiet<3:
        free,util=map(int,subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,utilization.gpu","--format=csv,noheader,nounits","-i","0"]).decode().split(","))
        quiet=quiet+1 if free>=25500 and util<85 else 0
        print("GPU check",free,util,quiet,flush=True)
        if quiet<3:time.sleep(3 if quiet else 15)
    seed=123
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    config=OmegaConf.load(vc/"configs/inference_pvd_512.yaml").model
    p=config.params
    p.unet_config.params.use_checkpoint=False
    p.perframe_ae=True
    p.cond_stage_config.params.version=None
    p.img_cond_stage_config.params.version=None
    assert p.image_proj_stage_config.params.video_length==16  # 256 learned image queries, 25 output frames
    OmegaConf.save(config,v/"model.yaml")
    model=instantiate_from_config(config)
    model=load_model_checkpoint(model,str(root/"models/viewcrafter_25_512.ckpt"))
    model.requires_grad_(False).eval().cuda()
    model.cond_stage_model.device="cuda"
    model.perframe_ae=True
    x=torch.from_numpy(np.stack([np.array(Image.open(f)) for f in inputs])).cuda().float()/127.5-1
    assert x.shape==(25,H,W,3)
    x=x.permute(3,0,1,2)[None]
    opts=dict(ddim_steps=50,ddim_eta=1.,unconditional_guidance_scale=7.5,fs=10,
              text_input=True,timestep_spacing="uniform_trailing",guidance_rescale=.7,condition_index=[0])
    if (v/"raw.npy").exists(): raise FileExistsError("Samples exist. Restore frames from raw.npy.")
    with torch.no_grad(),torch.cuda.amp.autocast():
        out=image_guided_synthesis(model,["Rotating view of a scene"],x,[1,4,25,H//8,W//8],**opts)
    assert out.shape==(1,1,3,25,H,W) and torch.isfinite(out).all()
    y=out[0,0].permute(1,2,3,0).float().clamp(-1,1).cpu().numpy()
    np.save(v/"raw.npy",y)
    u=np.rint((y+1)*127.5).astype(np.uint8)
    for n,i in enumerate(gen):
        Image.fromarray(u[n]).save(v/f"{i:02}.png")
    io.mimwrite(v/"preview.mp4",u,fps=8,quality=9)
    torch.cuda.synchronize()
    stat=dict(scene=k,seed=seed,sha256_inputs=sha,seconds=time.monotonic()-t,
              peak_alloc_MiB=torch.cuda.max_memory_allocated()/2**20,
              peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,options=opts)
    (v/"complete.json").write_text(json.dumps(stat,indent=2))
    print(stat)

if __name__=="__main__":
    n=int(sys.argv[2])
    assert n in list(map(int,(f.reports/"chosen.txt").read_text().split()))
    k,base,_,_,gen,held=paths(n)
    d=base.parent.with_name(base.parent.name+"-frontpoints-v1")/k
    if sys.argv[1]=="points":render_condition(k,base,d,gen)
    elif sys.argv[1]=="video":generate(k,d,gen)
