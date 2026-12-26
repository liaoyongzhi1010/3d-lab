"""One cached ViewCrafter inference conditioned on RGB 0 and 24 Flash3D renders."""
import time,sys,json,random,hashlib,subprocess
from prepare import root,cfg,gen,W,H
import numpy as np
from PIL import Image
import torch,torch.utils.checkpoint
from omegaconf import OmegaConf
import imageio.v2 as io
vc=root/"code/ViewCrafter"
sys.path.insert(0,str(vc))
from utils.diffusion_utils import instantiate_from_config,image_guided_synthesis,load_model_checkpoint

def main(k):
    d=root/"results"/cfg["version"]/k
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
    while True:
        mem=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits","-i","0"]))
        if mem<1200:break
        print("Waiting for GPU",mem,flush=True)
        time.sleep(45)
    seed=cfg["seed"]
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
if __name__=="__main__":main(sys.argv[1])
