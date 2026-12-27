"""Three frozen development tracks. No reference cameras' photographs in the fit."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
from frontpoints_dev import pool, define, version
from scene import root, image, save, start, report, render, torch
from optimize import decode, residual, settings
from gate import project, read

ROOT = root / "results/wide15-v1"
GROUPS = ["S", "T", "B", "M", "W"]


def paths(n):
    k, end, _ = pool[n]
    spec = define(k, end)
    b = root/"results"/version/k
    d = ROOT/k
    a = np.load(b/"poses.npz")
    assert spec["trajectory"] == a["trajectory"].tolist()
    assert spec["holdout"] == a["holdout"].tolist()
    assert not set(spec["holdout"]) & set(spec["trajectory"])
    return k, b, d, a, spec["trajectory"], spec["holdout"]


def prepare(n):
    k,b,d,a,gen,held = paths(n)
    d.mkdir(exist_ok=True, parents=True)
    z = np.load(b/"depth_layers.npy")[0]
    src = read(b/"source.png")
    for i in gen[1:]+held:
        _,seen,edge = project(src,z,a["K"][0],a["K"][i],a["T"][i])
        np.savez_compressed(d/f"{i:02}.npz", new=~seen & ~edge, visible=seen & ~edge, edge=edge)
    print(k, gen, held, flush=True)


def fit(n):
    k,b,d,a,gen,held = paths(n)
    meta = json.loads((b/"video/complete.json").read_text())
    assert meta["seed"] == 123 and meta["scene"] == k
    files = [b/"source.png"] + [b/"A"/f"{i:02}.png" for i in gen[1:]]
    assert hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest() == meta["sha256_inputs"]
    cams = np.load(b/"video/cameras.npz")
    assert cams["indices"].tolist() == gen
    assert all(np.array_equal(cams[key], a[key][gen]) for key in ["K","T","timestamps"])
    rng = np.random.default_rng(123)
    schedule = np.concatenate([rng.permutation(gen[1:]) for _ in range(5)]).tolist()
    K,T = a["K"],a["T"]
    for g in GROUPS:
        out = d/g
        out.mkdir(exist_ok=True)
        if (out/"stats.json").exists():
            continue
        torch.cuda.empty_cache()
        t = start(g, 46000)
        raw = torch.load(b/"layers.pt",weights_only=True,map_location="cuda")
        raw["opacity"] = torch.logit(raw["opacity"],eps=1e-6)
        raw["scaling"] = raw["scaling"].clamp_min(1e-8).log()
        adam = torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=settings["lr"][name])
                                 for name,x in raw.items()],eps=1e-8)
        src = image(b/"source.png")
        targets = {}
        for i in gen[1:]:
            f = f"{i:02}.png"
            if g == "S":
                continue
            if g == "B":
                targets[i] = image(b/"video"/f)
                continue
            target = image(b/"A"/f)
            if g in ("M","W"):
                weight = 1. if g == "M" else .25
                mask = torch.from_numpy(np.load(d/f"{i:02}.npz")["new"]).cuda()
                target = target + weight * mask[None] * (image(b/"video"/f)-target)
            targets[i] = target
        with (out/"trace.csv").open("w") as log:
            print("step,frame,source,aux", file=log)
            for step,i in enumerate(schedule,1):
                adam.zero_grad(set_to_none=True)
                pc = decode(raw)
                main = residual(render(pc,K[0],T[0]),src).mean()
                aux = main.new_zeros(())
                if g != "S":
                    pred = render(pc,K[i],T[i])
                    if g == "B":
                        aux = residual(pred,targets[i]).mean()
                    else:
                        aux = (pred-targets[i]).square().mean()
                loss = main + .5*aux
                assert torch.isfinite(loss)
                loss.backward()
                adam.step()
                print(step,i,main.item(),aux.item(),sep=",",file=log)
        with torch.no_grad():
            pc = decode(raw)
            assert all(torch.isfinite(x).all() for x in pc.values())
            for i in [0]+held+[gen[-1]]:
                save(render(pc,K[i],T[i]),out/f"{i:02}.png")
            torch.save({name:x.cpu() for name,x in pc.items()},out/"final.pt")
        report(t,out/"stats.json",scene=k,group=g,updates=len(schedule),video=meta["sha256_inputs"],
               program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        del raw,pc,adam,targets,main,aux,loss


if __name__ == "__main__":
    for n in map(int,sys.argv[2:]):
        {"prepare":prepare,"fit":fit}[sys.argv[1]](n)
