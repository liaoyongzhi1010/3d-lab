from scene import *
import hydra, cv2, shutil
from unittest.mock import patch
from omegaconf import OmegaConf
from models.model import GaussianPredictor
from misc.depth import estimate_depth_scale_ransac

def load_depth(*args,**kwargs):
    u=root/"code/Scene-Splatter/flash3d/UniDepth"
    sys.path.insert(0,str(u))
    from unidepth.models import UniDepthV1
    model=UniDepthV1(json.loads((u/"configs/config_v1_vitl14.json").read_text()))
    info=model.load_state_dict(torch.load(root/"models/unidepth.bin",map_location="cpu",weights_only=True),strict=False)
    print("UniDepth",info,flush=True)
    assert not model.pixel_encoder.use_norm and model.pixel_encoder.num_register_tokens==0
    assert not info.unexpected_keys and set(info.missing_keys)<={"pixel_encoder.register_tokens","pixel_encoder.norm.weight","pixel_encoder.norm.bias"}
    return model

@torch.no_grad()
def main(k):
    src,d=paths(k)
    if (d/"A.json").exists():raise FileExistsError("A already complete")
    (d/"A").mkdir(parents=True,exist_ok=True)
    t=start("A",12500)
    with hydra.initialize_config_dir(config_dir=str(root/"code/flash3d/configs"),version_base=None):
        c=hydra.compose(config_name="config",overrides=["+experiment=layered_re10k","model.depth.version=v1",
            "data_loader.batch_size=1",f"dataset.width={W}",f"dataset.height={H}","model.gaussian_rendering=false"])
    OmegaConf.save(c,d/"flash.yaml")
    with patch("torch.hub.load",load_depth):
        net=GaussianPredictor(c)
    weights=torch.load(root/"models/model_re10k_v2.pth",map_location="cpu",weights_only=True)["model"]
    info=net.load_state_dict({n:v for n,v in weights.items() if "backproject_depth" not in n},strict=False)
    missing=[n for n in info.missing_keys if "backproject_depth" not in n and ".unidepth." not in n]
    print("Flash3D mismatches",missing,info.unexpected_keys,flush=True)
    assert not missing and not info.unexpected_keys
    net.requires_grad_(False).eval().cuda()
    net.set_eval()
    a=np.load(src/"camera.npz")
    K,T=a["K"],a["T"]
    pad=cfg["pad"]
    K0=K[0].copy()
    K0[:2,2]+=pad
    shutil.copyfile(src/"source.png",d/"source.png")
    im=image(d/"source.png")
    inp={("color_aug",0,0):torch.nn.functional.pad(im[None],(pad,)*4),("K_src",0):torch.tensor(K0,dtype=torch.float32,device="cuda")[None]}
    o=net(inp)
    z=o["depth",0][:,0,pad:-pad,pad:-pad].contiguous()
    assert z.shape==(2,H,W) and torch.isfinite(z).all() and z.min()>0
    np.save(d/"depth_layers.npy",z.cpu().numpy())
    front=z[0].cpu().numpy()
    lo,hi=np.percentile(front,[2,98])
    cv2.imwrite(str(d/"front.png"),cv2.applyColorMap(np.uint8(255*np.clip((hi-front)/(hi-lo),0,1)),cv2.COLORMAP_INFERNO))
    sparse=np.load(src/"source_calibration.npy")
    assert len(sparse)>=30
    sparse[:,:2]=sparse[:,:2]/[W,H]*2-1
    sp=torch.tensor(sparse,dtype=torch.float32)
    scale=float(estimate_depth_scale_ransac(z[:1,None].cpu(),sp))
    pred=torch.nn.functional.grid_sample(z[:1,None].cpu(),sp[None,None,:,:2],align_corners=False).flatten()
    err=torch.abs(torch.log(pred/(scale*sp[:,2])))
    assert np.isfinite(scale) and scale>0
    T[:,:3,3]*=scale
    np.savez(d/"poses.npz",K=K,T=T,scale=scale,timestamps=a["timestamps"],crop=a["crop"],trajectory=gen,holdout=held)
    pc={"xyz":o["gauss_means"][:,:3].transpose(1,2).reshape(-1,3).contiguous()}
    for name in ["rotation","scaling","opacity","features_dc","features_rest"]:
        v=o["gauss_"+name].permute(0,2,3,1)
        pc[name]=v.reshape(-1,v.shape[-1]//3,3).contiguous() if name.startswith("features") else v.reshape(-1,v.shape[-1]).contiguous()
    assert all(torch.isfinite(x).all() for x in pc.values())
    torch.save({n:x.cpu() for n,x in pc.items()},d/"layers.pt")
    for i in gen+held:
        save(render(pc,K[i],T[i]),d/"A"/f"{i:02}.png")
    report(t,d/"A.json",scene=k,seed=cfg["seed"],gaussians=len(pc["xyz"]),layer_hw=[H+2*pad,W+2*pad],
           depth_range_2_98=[lo,hi],fx_fy=[K[0,0,0],K[0,1,1]],scale=scale,landmarks=len(sp),
           log_depth_med=float(err.median()),inliers_10pct=int((err<.1).sum()),end_displacement=float(np.linalg.norm(T[27,:3,3])))
if __name__=="__main__":main(sys.argv[1])
