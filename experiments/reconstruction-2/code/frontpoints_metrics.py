"""Endpoint evaluator. LPIPS spatial is a regional diagnostic with context outside the mask."""
import sys,csv,json
import numpy as np
import torch,lpips
from skimage.metrics import structural_similarity
from frontpoints_eval import out,cases,p,setup,load,read,project
def metrics(case):
    torch.set_num_threads(2)
    k,base,d=setup(case)
    m=lpips.LPIPS(net="alex",version="0.1",spatial=True,verbose=False).cpu().eval()
    a=np.load(base/"poses.npz")
    i=int(a["trajectory"][-1])
    name=f"{i:02}.png"
    _,seen,edge=project(read(base/"source.png"),np.load(base/"depth_layers.npy")[0],a["K"][0],a["K"][i],a["T"][i])
    masks=dict(new=(~seen)&(~edge),visible=seen&(~edge),all=np.ones_like(edge))
    ref=p.root/"data/evaluation"
    if case=="hard":ref=ref/base.parent.name
    gt=load(ref/k/name)
    sources=dict(flash=base/"A",original=base/"video",points=d/"video")
    if case=="hard":
        for label,ver in [("black","kitchen20-mask-v1"),("soft","kitchen20-soft50-v1")]:
            sources[label]=p.root/"results"/ver/k/"video"
    def ten(img):return torch.tensor(img.copy()).permute(2,0,1).float()[None]/127.5-1
    rows=[]
    for key,folder in sources.items():
        img=load(folder/name)
        with torch.no_grad(): dist=m(ten(img),ten(gt))[0,0].numpy()
        _,ss=structural_similarity(gt,img,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
        for region,mask in masks.items():
            diff=img[mask].astype(float)-gt[mask]
            rows.append(dict(case=case,frame=i,method=key,region=region,n=int(mask.sum()),
                        mae=round(abs(diff).mean(),4),psnr=round(10*np.log10(255**2/np.mean(diff**2)),4),
                        local_ssim=round(float(ss[mask].mean()),5),spatial_lpips=round(float(dist[mask].mean()),5)))
    with (out/(case+"_metrics.csv")).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
if __name__=="__main__": metrics(sys.argv[1])
