"""Offline evaluation. The endpoint has generated supervision; only held views are novel cameras."""
import csv, gzip, pickle
import numpy as np
import torch
from kitchen20 import d, key, p, gen, held
from score import read, lpips, structural_similarity

@torch.no_grad()
def evaluate():
    assert (d/"local/stats.json").exists()
    ref = p.data/"evaluation"/p.cfg["version"]/key
    ref.mkdir(parents=True,exist_ok=True)
    n = len(p.ids)
    m = pickle.load(gzip.open(p.data/"test.pickle.gz"))[key]
    shard = p.scenes[key][1]
    examples = torch.load(p.data/f"test{shard}.torch",map_location="cpu",weights_only=True)
    e = next(x for x in examples if x["key"]==key)
    a = np.load(d/"poses.npz")
    assert np.array_equal(e["timestamps"][:n].numpy(),a["timestamps"])
    assert np.allclose(e["cameras"][:n,6:].numpy().reshape(-1,3,4),m["poses"][:n],atol=1e-5)
    assert np.allclose(e["cameras"][:n,:4].numpy(),m["intrinsics"][:n,:4],atol=1e-5)
    end = gen[-1]
    for i in [end]+held:
        p.frame(e,i).save(ref/f"{i:02}.png")
    model = lpips.LPIPS(net="alex",version="0.1").eval()
    def ten(x): return torch.from_numpy(2*x-1).permute(2,0,1)[None]
    rows = []
    for i in [0,end]+held:
        gt = read(ref/f"{i:02}.png" if i else d/"source.png")
        if i:
            g = np.load(d/"gates"/f"{i:02}.npz")
            regions = [g["seen"] & ~g["edge"],~g["seen"] & ~g["edge"]]
        kind = "source" if not i else ("endpoint" if i==end else "held")
        for group in (["A","video","local"] if i==end else ["A","local"]):
            im = read(d/group/f"{i:02}.png")
            err = np.abs(im-gt)
            psnr = -10*np.log10(np.mean(err**2,dtype=np.float64))
            ssim = structural_similarity(im,gt,channel_axis=-1,data_range=1,gaussian_weights=True,
                                         sigma=1.5,use_sample_covariance=False)
            dist = model(ten(im),ten(gt)).item()
            mae = [255*err[r].mean() for r in regions] if i else ["",""]
            rows.append([key,kind,i,a["rotation_deg"][i],group,psnr,ssim,dist,*mae])
    with (d/"kitchen20.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["scene","view","index","rotation_deg","group","PSNR","SSIM","LPIPS",
                    "seen_interior_MAE255","uncovered_interior_MAE255"])
        w.writerows(rows)
        for group in ["A","local"]:
            avg = np.mean([row[5:] for row in rows if row[1]=="held" and row[4]==group],axis=0)
            w.writerow([key,"held_mean","","",group,*avg])

if __name__=="__main__":
    evaluate()
