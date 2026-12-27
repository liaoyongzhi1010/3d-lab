"""Frozen inputs. No evaluation photographs are loaded by this module."""
import csv, json, sys, time, hashlib
from pathlib import Path
import numpy as np
from geo_tta import cases, paths, digest, p
from rgb_percept import inputs, store_json, ROOT as PREV
from gate import read, project

CODE = Path(__file__).parent
ROOT = p.root/"results"/"region500-v1"
OUT = ROOT/"reports"
TEST = [r[0] for r in p.cfg["test"]]
DEV = ["open","sofa"]
STEPS = [120,500]
SEED = 123


def info(c):
    if c in DEV:
        k,b,v,d = paths(c)
        held,end = cases[c][3:5]
    else:
        assert c in TEST
        k = c
        b = v = p.root/"results"/p.cfg["version"]/k
        held,end = p.held,p.gen[-1]
    return k,b,v/"video",held,end


def check(c):
    k,b,v,held,end = info(c)
    a = np.load(b/"poses.npz")
    ids = a["trajectory"].tolist()
    assert len(set(ids))==len(ids)==25 and ids[0]==0 and ids[-1]==end
    assert a["holdout"].tolist()==held and not set(ids).intersection(held)
    cam = np.load(v/"cameras.npz")
    assert ids==cam["indices"].tolist()
    for key in ["K","T","timestamps"]:
        assert np.array_equal(cam[key],a[key][ids])
    meta = json.loads((v/"complete.json").read_text())
    assert meta["seed"]==SEED and meta["scene"]==k
    cond = [b/"source.png"] + [v.parent/"A"/f"{i:02}.png" for i in ids[1:]]
    assert meta["sha256_inputs"]==hashlib.sha256(b"".join(f.read_bytes() for f in cond)).hexdigest()
    files = [b/f for f in ["source.png","poses.npz","layers.pt","depth_layers.npy"]]
    files += [v/f"{i:02}.png" for i in ids[1:]]+[b/"A"/f"{i:02}.png" for i in ids[1:]]
    hashes = {str(f.relative_to(p.root)):digest(f) for f in files}
    rng = np.random.default_rng(SEED)
    seq = np.concatenate([rng.permutation(ids[1:]) for _ in range(21)])[:500].tolist()
    if c in DEV:
        assert seq==inputs(c)[3][:500]
        assert seq==json.loads((PREV/c/"B/manifest.json").read_text())["schedule"][:500]
    else:
        with (b/"B/trace.csv").open() as f:
            assert seq[:120]==[int(x["frame"]) for x in csv.DictReader(f)]
    return a,seq,hashes


def setup(c):
    k,b,v,held,end = info(c)
    a,seq,hashes = check(c)
    folder = ROOT/c
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"inputs.json").exists():
        assert json.loads((folder/"inputs.json").read_text())["hashes"]==hashes
        return
    t = time.monotonic()
    src = read(b/"source.png")
    depth = np.load(b/"depth_layers.npy")[0]
    rows = []
    for i in sorted(set(seq+held)):
        _,seen,edge = project(src,depth,a["K"][0],a["K"][i],a["T"][i])
        if c in DEV:
            old = np.load(paths(c)[3]/"gates"/f"{i:02}.npz")
            assert np.array_equal(seen & ~edge,old["visible"]) and np.array_equal(~seen & ~edge,old["new"])
        elif i not in held:
            old = np.load(b/"gates"/f"{i:02}.npz")
            assert np.array_equal(seen,old["seen"]) and np.array_equal(edge,old["edge"])
        np.savez_compressed(folder/f"{i:02}.npz",seen=seen,edge=edge)
        rows.append(dict(frame=i,visible=int((seen&~edge).sum()),new=int((~seen&~edge).sum()),edge=int(edge.sum())))
    store_json(folder/"inputs.json",dict(case=c,scene=k,hashes=hashes,sequence=seq,held=held,
        areas=rows,seconds=time.monotonic()-t,seed=SEED,generate=a["trajectory"].tolist()))
    print(c,"prepared",flush=True)


def fit(c,group):
    import torch
    import optimize as opt
    from scene import start, render, save, image
    assert group in ["B","V","P"]
    k,b,v,held,end = info(c)
    base = ROOT/c
    folder = base/group
    folder.mkdir(exist_ok=True,parents=True)
    a,seq,hashes = check(c)
    cfg = json.loads((base/"inputs.json").read_text())
    assert cfg["hashes"]==hashes and cfg["sequence"]==seq
    if (folder/"500/stats.json").exists():
        return
    settings = opt.settings
    assert settings["lambda"]==.5 and settings["ssim"]==.2 and p.cfg["seed"]==123
    K,T = a["K"],a["T"]
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    t = start(group,46000)
    raw = torch.load(b/"layers.pt",map_location="cuda",weights_only=True)
    raw["opacity"] = torch.logit(raw["opacity"],eps=1e-6)
    raw["scaling"] = raw["scaling"].clamp_min(1e-8).log()
    assert len(raw["xyz"])==442368 and set(raw)==set(settings["lr"])
    adam = torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=settings["lr"][n])
                             for n,x in raw.items()],eps=1e-8)
    src = image(b/"source.png")
    frames,weights,anchors = {},{},{}
    for i in sorted(set(seq)):
        frames[i] = image(v/f"{i:02}.png")
        with np.load(base/f"{i:02}.npz") as g:
            seen = torch.as_tensor(g["seen"],device="cuda")
        weights[i] = torch.where(seen,.05,1.) if group!="B" else torch.ones_like(seen,dtype=torch.float32)
        if group=="P":
            anchors[i] = image(b/"A"/f"{i:02}.png")
    trace = []
    for step,i in enumerate(seq,1):
        adam.zero_grad(set_to_none=True)
        pc = opt.decode(raw)
        real = opt.residual(render(pc,K[0],T[0]),src).mean()
        pred = render(pc,K[i],T[i])
        w = weights[i]
        video = (w*opt.residual(pred,frames[i])).sum()/w.sum()
        anchor = ((1-w)*opt.residual(pred,anchors[i])).mean() if group=="P" else pred.new_zeros(())
        loss = real+.5*(video+anchor)
        if not torch.isfinite(loss):
            raise FloatingPointError((c,group,step))
        loss.backward()
        adam.step()
        trace.append([step,i,real.item(),video.item(),anchor.item()])
        if step not in STEPS:
            continue
        sub = folder/str(step)
        sub.mkdir(exist_ok=True)
        with torch.no_grad():
            after = opt.decode(raw)
            assert all(torch.isfinite(x).all() for x in after.values())
            for j in [0,end,*held]:
                save(render(after,K[j],T[j]),sub/f"{j:02}.png")
            torch.save({n:x.cpu() for n,x in after.items()},sub/"layers.pt")
        with (sub/"trace.csv").open("w") as f:
            writer = csv.writer(f,lineterminator="\n")
            writer.writerow(["step","frame","source","video","anchor"])
            writer.writerows(trace)
        torch.cuda.synchronize()
        store_json(sub/"stats.json",dict(case=c,group=group,step=step,seconds=time.monotonic()-t,
              alloc_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
              hash=digest(sub/"layers.pt"),code=digest(Path(__file__))))
        print(c,group,step,flush=True)


if __name__=="__main__":
    for c in {"dev":DEV,"test":TEST}.get(sys.argv[1],[sys.argv[1]]):
        for group in sys.argv[2:]:
            if group=="setup":
                setup(c)
            else:
                fit(c,group)

