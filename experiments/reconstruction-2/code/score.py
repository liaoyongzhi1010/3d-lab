"""Offline only. PSNR in dB, SSIM with an 11x11 Gaussian kernel, LPIPS-Alex v0.1."""
from prepare import root,cfg,held,data,scenes
import torch,lpips,json,csv,sys
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

def read(p):
    return np.array(Image.open(p).convert("RGB")).astype(np.float32)/255

@torch.no_grad()
def main(k,groups):
    d=root/"results"/cfg["version"]/k
    m=lpips.LPIPS(net="alex",version="0.1").eval()
    def ten(u):return torch.from_numpy(u*2-1).permute(2,0,1)[None]
    rows=[]
    for group in groups:
        for i in [0]+held:
            a=read(d/group/f"{i:02}.png")
            b=read(d/"source.png" if i==0 else data/"evaluation"/k/f"{i:02}.png")
            psnr=-10*np.log10(np.mean((a-b)**2,dtype=np.float64))
            ssim=structural_similarity(a,b,channel_axis=-1,data_range=1,gaussian_weights=True,sigma=1.5,use_sample_covariance=False)
            dist=m(ten(a),ten(b)).item()
            rows.append([k,scenes[k][0],group,"source" if i==0 else "holdout",i,psnr,ssim,dist])
    with (d/"views.csv").open("w") as f,(d/"means.csv").open("w") as g:
        header=["scene","split","group","view","index","PSNR","SSIM","LPIPS"]
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
        w=csv.writer(g);w.writerow(header[:4]+header[5:])
        for group in groups:
            for kind in ["source","holdout"]:
                avg=np.mean([a[5:] for a in rows if a[2:4]==[group,kind]],axis=0)
                print(group,kind,avg)
                w.writerow([k,scenes[k][0],group,kind,*avg])

if __name__=="__main__":main(sys.argv[1],sys.argv[2:] or ["A"])
