"""Post-generation endpoint diagnostic. No fitting or selection."""
import csv, json
import numpy as np
import torch
from kitchen_mask import base, out, key, gen, p
from score import read, lpips, structural_similarity

@torch.no_grad()
def score():
    i = gen[-1]
    assert (out/"video/complete.json").exists()
    fn = f"{i:02}.png"
    ref = read(p.data/"evaluation"/base.parent.name/key/fn)
    mask = read(out/"mask"/fn)[:,:,0]>0
    net = lpips.LPIPS(net="alex",version="0.1").eval()
    def ten(u):
        return torch.from_numpy(2*u-1).permute(2,0,1)[None]
    rows = []
    for version,root in [("unmasked",base),("masked",out)]:
        rgb = read(root/"video"/fn)
        err = np.abs(rgb-ref)
        psnr = -10*np.log10(np.mean(err**2,dtype=np.float64))
        ssim = structural_similarity(rgb,ref,channel_axis=-1,data_range=1,gaussian_weights=True,
                                     sigma=1.5,use_sample_covariance=False)
        dist = net(ten(rgb),ten(ref)).item()
        stat = json.loads((root/"video/complete.json").read_text())
        rows.append([key,i,version,stat["seed"],psnr,ssim,dist,255*err[mask].mean(),255*err[~mask].mean(),
                     stat["seconds"],stat["peak_alloc_MiB"],stat["peak_reserved_MiB"]])
    with (out/"endpoint.csv").open("w") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["scene","index","condition","seed","PSNR","SSIM","LPIPS","mask_MAE255","outside_MAE255",
                    "seconds","peak_alloc_MiB","peak_reserved_MiB"])
        w.writerows(rows)

if __name__=="__main__":
    score()
