"""Fixed cameras, full-frame optimization on cached RGB only. Run on the chapter GPU."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from geo_tta import cases, digest, paths, p

VERSION = "rgb-percept-v1"
ROOT = p.root / "results" / VERSION
CHECKPOINTS = [100, 500, 1000, 2000]
LOSSES = {"B": "0.8 L1 + 0.2 local (1-SSIM)", "C": "LPIPS-Alex",
          "D": "0.5 L1 + 0.5 LPIPS-Alex"}
CODE = Path(__file__).parent
SEED = 123


def store_json(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def inputs(case):
    k, base, variant, prior = paths(case)
    video = variant / "video"
    a = np.load(base / "poses.npz")
    cam = np.load(video / "cameras.npz")
    ids = a["trajectory"].tolist()
    held, end = cases[case][3:5]
    assert a["holdout"].tolist() == held and not set(ids).intersection(held)
    assert len(set(ids)) == len(ids) == 25 and ids[0] == 0 and ids[-1] == end
    assert ids == cam["indices"].tolist()
    for key in ("K", "T", "timestamps"):
        assert np.array_equal(cam[key], a[key][ids])
    video_log = json.loads((video / "complete.json").read_text())
    assert video_log["seed"] == SEED and video_log["sha256_inputs"] == cases[case][-1]
    previous = json.loads((prior / "gates/timing.json").read_text())["inputs"]
    files = {s: base / s for s in ["source.png", "poses.npz", "layers.pt"]}
    files.update({f"video/{i:02}.png": video / f"{i:02}.png" for i in ids[1:]})
    hashes = {s: digest(f) for s, f in files.items()}
    assert all(previous[s] == h for s, h in hashes.items())
    rng = np.random.default_rng(SEED)
    sequence = np.concatenate([rng.permutation(ids[1:]) for _ in range((max(CHECKPOINTS)+23)//24)])
    sequence = sequence[:max(CHECKPOINTS)].tolist()
    assert set(sequence) == set(ids[1:])
    return base, video, a, sequence, hashes


def train(case, mode, stop):
    import torch
    import optimize as opt
    from scene import start, render, save, image

    assert mode in LOSSES and stop in CHECKPOINTS
    folder = ROOT / case / mode
    folder.mkdir(parents=True, exist_ok=True)
    base, video, a, seq, hashes = inputs(case)
    k = cases[case][0]
    K, T = a["K"], a["T"]
    settings = opt.settings
    assert settings["lambda"] == 0.5 and settings["ssim"] == 0.2 and p.cfg["seed"] == SEED
    manifest = dict(scene=k, group=mode, loss=LOSSES[mode], source_loss=LOSSES["B"],
                    source="real full image", video=video.parent.parent.name,
                    seed=SEED, schedule=seq, checkpoints=CHECKPOINTS, inputs=hashes,
                    lr=settings["lr"], video_weight=settings["lambda"], ssim=settings["ssim"],
                    gaussians=442368, trajectory=a["trajectory"].tolist(), held=a["holdout"].tolist(),
                    codes={f: digest(CODE / f) for f in ["rgb_percept.py","scene.py","optimize.py"]})
    log = folder / "manifest.json"
    if log.exists():
        assert json.loads(log.read_text()) == manifest
    else:
        store_json(log, manifest)
    done = [n for n in CHECKPOINTS if (folder / str(n) / "stats.json").exists()]
    if done and max(done) >= stop:
        print(case,mode,"cached",flush=True)
        return
    begin = max(done, default=0)
    assert begin == ([0] + CHECKPOINTS)[CHECKPOINTS.index(stop)]
    start_time = start("rgb_percept", 48000)
    src = image(base / "source.png")
    frames = {i: image(video / f"{i:02}.png") for i in sorted(set(seq))}
    if mode != "B":
        import lpips
        perceptual = lpips.LPIPS(net="alex",version="0.1",spatial=False,verbose=False)
        perceptual = perceptual.eval().requires_grad_(False).cuda()
    previous_time, previous_alloc, previous_reserved = 0., 0., 0.
    trace = []
    if begin:
        last = folder / str(begin)
        model = torch.load(last / "resume.pt", map_location="cpu", weights_only=True)
        raw = {n:w.cuda() for n,w in model["raw"].items()}
        previous = json.loads((last / "stats.json").read_text())
        previous_time = previous["elapsed_s"]
        previous_alloc = previous["peak_alloc_MiB"]
        previous_reserved = previous["peak_reserved_MiB"]
        with (last/"trace.csv").open() as f:
            trace = list(csv.reader(f))[1:]
        assert len(trace) == begin
    else:
        raw = torch.load(base / "layers.pt", map_location="cuda", weights_only=True)
        raw["opacity"] = torch.logit(raw["opacity"], eps=1e-6)
        raw["scaling"] = raw["scaling"].clamp_min(1e-8).log()
    assert set(raw) == set(settings["lr"])
    assert len(raw["xyz"]) == manifest["gaussians"]
    adam = torch.optim.Adam([dict(params=[w.requires_grad_(True)],lr=settings["lr"][n])
                             for n,w in raw.items()],eps=1e-8)
    if begin:
        adam.load_state_dict(model["adam"])
        del model
    print(case, mode, begin, "to", stop, flush=True)
    for step in range(begin+1,stop+1):
        i = seq[step-1]
        target = frames[i]
        adam.zero_grad(set_to_none=True)
        pc = opt.decode(raw)
        real = opt.residual(render(pc,K[0],T[0]),src).mean()
        pred = render(pc,K[i],T[i])
        if mode == "B":
            generated = opt.residual(pred,target).mean()
        else:
            distance = perceptual((2*pred.clamp(0,1)-1)[None],(2*target-1)[None]).mean()
            generated = distance if mode=="C" else .5*(distance + (pred-target).abs().mean())
        loss = real + settings["lambda"]*generated
        if not torch.isfinite(loss):
            raise FloatingPointError((case,mode,step))
        loss.backward()
        adam.step()
        trace.append([step,i,real.item(),generated.item(),loss.item()])
        if step % 100 == 0:
            print(case,mode,step,round(trace[-1][-1],5),flush=True)
        if step not in CHECKPOINTS:
            continue
        sub = folder / str(step)
        sub.mkdir(exist_ok=True)
        with torch.no_grad():
            after = opt.decode(raw)
            assert all(torch.isfinite(x).all() for x in after.values())
            for j in [0, cases[case][4], *cases[case][3]]:
                save(render(after,K[j],T[j]),sub/f"{j:02}.png")
            torch.save({n:x.cpu() for n,x in after.items()},sub/"layers.pt")
            if step == stop and step < max(CHECKPOINTS):
                torch.save(dict(raw={k:x.detach().cpu() for k,x in raw.items()},
                                adam=adam.state_dict()),sub/"resume.pt")
        with (sub/"trace.csv").open("w") as f:
            w = csv.writer(f,lineterminator="\n")
            w.writerow(["step","frame","source","generated","total"])
            w.writerows(trace)
        torch.cuda.synchronize()
        store_json(sub/"stats.json",dict(case=case,group=mode,step=step,elapsed_s=previous_time+time.monotonic()-start_time,
            peak_alloc_MiB=max(previous_alloc,torch.cuda.max_memory_allocated()/2**20),
            peak_reserved_MiB=max(previous_reserved,torch.cuda.max_memory_reserved()/2**20),
            last100_source=float(np.mean([float(t[2]) for t in trace[-100:]])),
            last100_generated=float(np.mean([float(t[3]) for t in trace[-100:]])),
            sha256=digest(sub/"layers.pt")))


if __name__=="__main__":
    train(sys.argv[1],sys.argv[2],int(sys.argv[3]))
