"""Use all 24 generated RGB targets. No gate, no depth input or evaluation photographs."""
import json, sys, csv
from pathlib import Path
import prepare as p
import numpy as np
tracks={
 "open":("9e2a8cc5f32dd46b","frontpoints-dev15-v1","frontpoints-dev15-v1",75),
 "sofa":("34b0658a5c200cdf","re10k-pilot-01","re10k-pilot-01-frontpoints-v1",80)}
def main(c):
    import optimize as opt,torch
    from scene import start,render,save,image,report
    k,base,vid,steps=tracks[c]
    b=p.root/"results"/base/k
    v=p.root/"results"/vid/k/"video"
    folder=p.root/"results/geo-dense-v1"/k/"all24/geo"
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"stats.json").exists():return
    a=np.load(b/"poses.npz")
    cam=np.load(v/"cameras.npz")
    gen=cam["indices"].tolist()
    assert len(gen)==25 and gen[0]==0 and not set(gen).intersection(a["holdout"])
    for key in ["K","T","timestamps"]:assert np.array_equal(cam[key],a[key][gen])
    t=start("all24",48000)
    K,T=a["K"],a["T"]
    settings=opt.settings
    pc=torch.load(b/"layers.pt",map_location="cuda",weights_only=True)
    pc["opacity"]=torch.logit(pc["opacity"],eps=1e-6)
    pc["scaling"]=pc["scaling"].clamp_min(1e-8).log()
    adam=torch.optim.Adam([dict(params=[w.requires_grad_(True)],lr=settings["lr"][n]) for n,w in pc.items()],eps=1e-8)
    src=image(b/"source.png")
    rng=np.random.default_rng(123)
    seq=np.concatenate([rng.permutation(gen[1:]) for _ in range((steps+23)//24)])[:steps]
    assert set(seq)==set(gen[1:])
    trace=[]
    for step,i in enumerate(seq):
        target=image(v/f"{i:02}.png")
        adam.zero_grad(set_to_none=True)
        scene=opt.decode(pc)
        original=opt.residual(render(scene,K[0],T[0]),src).mean()
        video=opt.residual(render(scene,K[i],T[i]),target).mean()
        loss=original+settings["lambda"]*video
        assert torch.isfinite(loss)
        loss.backward()
        adam.step()
        trace.append([step,i,original.item(),video.item()])
    with (folder/"trace.csv").open("w") as f:
        wr=csv.writer(f,lineterminator="\n")
        wr.writerow(["step","frame","source","generated"])
        wr.writerows(trace)
    with torch.no_grad():
        after=opt.decode(pc)
        for i in gen+a["holdout"].tolist():save(render(after,K[i],T[i]),folder/f"{i:02}.png")
        torch.save({n:w.cpu() for n,w in after.items()},folder/"final.pt")
    report(t,folder/"stats.json",scene=k,seed=123,group="all24",updates=steps,valid_frames=24,gaussians=len(pc["xyz"]),settings=settings)
if __name__=="__main__":main(sys.argv[1])
