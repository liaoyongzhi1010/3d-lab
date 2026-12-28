"""Frozen ViewCrafter_25, single Scene Splatter segment, no reference pixels."""
from hq25_render import root,prev,base,rows,digest,sha256,sys,time,json,np,Image,os,Path
import random,subprocess
def free():return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0']))
def run(r):
    k=r['scene']
    folder=base/k
    out=folder/'video'
    out.mkdir(exist_ok=True)
    assert (folder/'condition.json').exists()
    if (out/'complete.json').exists():return
    assert not (out/'raw.npy').exists()
    meta=json.loads((folder/'condition.json').read_text())
    paths=[folder/'source.png']+[folder/'A'/f'{i:02d}.png' for i in range(1,25)]
    assert meta['input_hash']==sha256(b''.join(f.read_bytes() for f in paths)).hexdigest()
    assert meta['pose_sha']==digest(folder/'poses.npz')
    ck=root/'models/viewcrafter_25_1024.ckpt'
    expected='5676e29d8f9d5b6c9bebdaaf6c2fa048c79fd31486937adfb10cc58c918ce422'
    assert ck.stat().st_size==10437548346
    import torch,torch.utils.checkpoint
    from omegaconf import OmegaConf
    import imageio.v2 as io
    vc=root/'code/ViewCrafter'
    ss=root/'code/Scene-Splatter'
    sys.path.insert(0,str(ss))
    from viewcrafter.utils.diffusion_utils import image_guided_synthesis
    sys.path.insert(0,str(vc))
    from utils.diffusion_utils import instantiate_from_config,load_model_checkpoint
    seed=123
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    start=time.monotonic()
    config=OmegaConf.load(vc/'configs/inference_pvd_1024.yaml').model
    p=config.params
    p.unet_config.params.use_checkpoint=False
    p.perframe_ae=True
    p.cond_stage_config.params.version=None
    p.img_cond_stage_config.params.version=None
    OmegaConf.save(config,out/'model.yaml')
    model=instantiate_from_config(config)
    model=load_model_checkpoint(model,str(ck))
    headroom=free()
    while headroom<20500:
        print('Waiting for VRAM',headroom,flush=True)
        time.sleep(20)
        headroom=free()
    torch.cuda.set_per_process_memory_fraction(min(24000,headroom-2200)*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    model.requires_grad_(False).eval().cuda()
    model.cond_stage_model.device='cuda'
    model.perframe_ae=True
    rgb=torch.from_numpy(np.stack([np.asarray(Image.open(f).convert('RGB')) for f in paths])).cuda().float()/255.
    assert tuple(rgb.shape)==(25,576,1024,3)
    videos=(rgb*2-1).permute(3,0,1,2).unsqueeze(0)
    cond=rgb[0:1].permute(0,3,1,2)
    opts=dict(ddim_steps=50,ddim_eta=1.,unconditional_guidance_scale=7.5,fs=10,text_input=True,timestep_spacing='uniform_trailing',guidance_rescale=.7,condition_index=[0])
    # The image and text embeddings are fixed after conditioning. Free them before DDIM.
    def release(module,args):
        hook.remove()
        for m in [model.cond_stage_model,model.embedder,model.image_proj_model]:m.cpu()
        torch.cuda.empty_cache()
        print('Denoising',k,time.ctime(),flush=True)
    hook=model.model.diffusion_model.register_forward_pre_hook(release)
    def progress(i):
        if i==0 or (i+1)%5==0:
            print('DDIM',r['n'],i+1,round(time.monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    with torch.no_grad(),torch.cuda.amp.autocast():
        outvideo=image_guided_synthesis(model,['Rotating view of a scene'],videos,[1,4,25,72,128],confidence_map=None,cond_img=cond,callback=progress,**opts)
    assert tuple(outvideo.shape)==(1,1,3,25,576,1024) and torch.isfinite(outvideo).all()
    raw=outvideo[0,0].permute(1,2,3,0).float().clamp(-1,1).cpu().numpy()
    np.save(out/'raw.npy',raw)
    u=np.rint((raw+1)*127.5).astype(np.uint8)
    for i,img in enumerate(u):Image.fromarray(img).save(out/f'{i:02d}.png')
    io.mimwrite(out/'preview.mp4',u,fps=8,quality=9,ffmpeg_params=['-threads','2'])
    torch.cuda.synchronize()
    summary=dict(k=k,n=r['n'],options=opts,seed=seed,frames=25,perframe_ae=True,checkpoint=expected,
        inputs=meta['input_hash'],pose=meta['pose_sha'],sha=digest(out/'raw.npy'),seconds=time.monotonic()-start,
        peak_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
        version={p.name:subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip() for p in (vc,ss)})
    (out/'complete.json').write_text(json.dumps(summary,indent=2))
    print('FINISHED',summary,flush=True)
if __name__=='__main__':run(next(r for r in rows if str(r['n'])==sys.argv[1]))
