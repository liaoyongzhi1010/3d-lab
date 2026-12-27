"""Predict metric depths at three generated views only. Batch size 1."""
import time
from wide15 import paths,root,torch,report,start,image
from initialize import hydra,patch,load_depth,GaussianPredictor,cfg,H,W
import numpy as np
R = root/"results/structure15"
@torch.no_grad()
def run():
    start("flash-depth",46000)
    with hydra.initialize_config_dir(config_dir=str(root/"code/flash3d/configs"),version_base=None):
        c=hydra.compose(config_name="config",overrides=["+experiment=layered_re10k","model.depth.version=v1",
            "data_loader.batch_size=1",f"dataset.width={W}",f"dataset.height={H}","model.gaussian_rendering=false"])
    with patch("torch.hub.load",load_depth):
        net=GaussianPredictor(c)
    weights=torch.load(root/"models/model_re10k_v2.pth",map_location="cpu",weights_only=True)["model"]
    info=net.load_state_dict({n:v for n,v in weights.items() if "backproject_depth" not in n},strict=False)
    assert not info.unexpected_keys
    assert not [n for n in info.missing_keys if "backproject_depth" not in n and ".unidepth." not in n]
    net.requires_grad_(False).eval().cuda()
    net.set_eval()
    pad=cfg["pad"]
    for n in range(3):
        k,b,d,a,gen,held=paths(n)
        out=R/k
        out.mkdir(exist_ok=True,parents=True)
        if (out/"depth.json").exists(): continue
        t=time.monotonic()
        for i in [gen[8],gen[16],gen[24]]:
            K=a["K"][i].copy()
            K[:2,2]+=pad
            im=image(b/"video"/f"{i:02}.png")
            o=net({("color_aug",0,0):torch.nn.functional.pad(im[None],(pad,)*4),
                   ("K_src",0):torch.tensor(K,dtype=torch.float32,device="cuda")[None]})
            z=o["depth",0][0,0,pad:-pad,pad:-pad].contiguous()
            assert z.shape==(H,W) and torch.isfinite(z).all() and z.min()>0
            np.save(out/f"z{i:02}.npy",z.cpu().numpy())
        report(t,out/"depth.json",scene=k,frames=[gen[x] for x in (8,16,24)])
if __name__=="__main__": run()
