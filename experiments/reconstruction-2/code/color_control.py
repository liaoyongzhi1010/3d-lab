"""Frozen geometry. Source-only and residual supervision, without reading target photos."""
import csv,json,sys,time,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from scene import paths, render, save, image, start
from geo_tta import p, digest
from optimize import settings, residual, decode
from rgb_percept import store_json
OUT = p.root/"results/color-control-v1"
REPORTS = OUT/"reports"
DEV = [s[0] for s in p.cfg["validation"]]
TEST = [s[0] for s in p.cfg["test"]]
STEPS = 120


def fit(k,mode):
    assert mode in ("S","R","T","L")
    src,b = paths(k)
    d = OUT/k/mode
    d.mkdir(exist_ok=True,parents=True)
    if (d/"stats.json").exists():return
    a = np.load(b/"poses.npz")
    K,T = a["K"],a["T"]
    v = b/"video"
    ids = a["trajectory"].tolist()
    assert ids==p.gen and a["holdout"].tolist()==p.held
    cam = np.load(v/"cameras.npz")
    assert cam["indices"].tolist()==ids and not set(ids)&set(p.held)
    assert np.array_equal(K[ids],cam["K"]) and np.array_equal(T[ids],cam["T"])
    assert digest(b/"source.png")==digest(src/"source.png")
    assert hashlib.sha256(b"".join(f.read_bytes() for f in [b/"source.png"]+[b/"A"/f"{i:02}.png" for i in ids[1:]])).hexdigest()==json.loads((v/"complete.json").read_text())["sha256_inputs"]
    with (b/"B/trace.csv").open() as f: seq=[int(r["frame"]) for r in csv.DictReader(f)]
    assert len(seq)==STEPS and set(seq)==set(ids[1:])
    if torch.cuda.is_initialized(): torch.cuda.empty_cache()
    t = start("source control",46000)
    raw = torch.load(b/"layers.pt",weights_only=True,map_location="cuda")
    raw["opacity"]=torch.logit(raw["opacity"],eps=1e-6)
    raw["scaling"]=raw["scaling"].clamp_min(1e-8).log()
    assert len(raw["xyz"])==442368
    adam=torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=settings["lr"][n]) for n,x in raw.items() if n in ("features_dc","features_rest")],eps=1e-8)
    real=image(b/"source.png")
    pool=lambda x:F.avg_pool2d(x,8)
    frames={}
    if mode!="S":
        for i in ids[1:]:
            initial=pool(image(b/"A"/f"{i:02}.png"))
            frame=pool(image(v/f"{i:02}.png"))
            diff=frame-initial
            if mode in ("R","T"):
                # Reject a constant colour cast and smoothly bound outlying RGB changes.
                diff=diff-diff.flatten(1).median(1).values[:,None,None]
                diff=diff*torch.exp(-diff.abs().mean(0)/.08)
            frames[i]=(initial,diff)
    trace=[]
    for j,i in enumerate(seq,1):
        adam.zero_grad(set_to_none=True)
        pc=decode(raw)
        src_loss=residual(render(pc,K[0],T[0]),real).mean()
        v_loss=real.new_zeros(())
        if mode!="S":
            init,delta=frames[i]
            target=init+delta if mode!="T" else init
            v_loss=(pool(render(pc,K[i],T[i]))-target).square().mean()
        loss=src_loss+.5*v_loss
        assert torch.isfinite(loss)
        loss.backward()
        adam.step()
        trace.append([j,i,src_loss.item(),v_loss.item()])
    with torch.no_grad():
        pc=decode(raw)
        assert all(torch.isfinite(x).all() for x in pc.values())
        initial=torch.load(b/"layers.pt",weights_only=True,map_location="cpu")
        for param in ["xyz","rotation","scaling","opacity"]:
            assert torch.allclose(pc[param].cpu(),initial[param],atol=2e-5,rtol=1e-4),param
        for i in [0,*p.held,*(ids[1:] if k in DEV else [])]:
            save(render(pc,K[i],T[i]),d/f"{i:02}.png")
        torch.save({n:x.cpu() for n,x in pc.items()},d/"layers.pt")
    with (d/"trace.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["step","frame","real","aux"])
        w.writerows(trace)
    torch.cuda.synchronize()
    store_json(d/"stats.json",dict(scene=k,group=mode,updates=STEPS,seconds=time.monotonic()-t,
        peak_MiB=torch.cuda.max_memory_allocated()/2**20,initial=digest(b/"layers.pt"),final=digest(d/"layers.pt"),
        program=digest(Path(__file__))))
    print(k,mode,"complete",flush=True)


if __name__=="__main__":
    for k in {"dev":DEV,"test":TEST}[sys.argv[1]]:
        for m in sys.argv[2:]:
            fit(k,m)
