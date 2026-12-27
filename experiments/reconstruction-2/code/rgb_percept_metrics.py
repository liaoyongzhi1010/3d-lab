"""Offline CPU scoring on the server, independent of training."""
import csv
import json
import shutil
import sys

import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

from geo_tta_metrics import read, refdir, cases, paths, p, digest
from rgb_percept import ROOT, CHECKPOINTS, LOSSES

REPORTS = ROOT / "reports"
FIELDS = ("mae", "psnr", "ssim", "spatial_lpips")


def dump(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def avg(rows):
    return {s: round(float(np.mean([r[s] for r in rows])), 6) for s in FIELDS}


def tensor(img):
    return torch.tensor(img.copy()).permute(2, 0, 1).float()[None] / 127.5 - 1


@torch.no_grad()
def evaluate(step, groups=LOSSES, reports=REPORTS):
    assert step in CHECKPOINTS
    folder = reports / str(step)
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    net = lpips.LPIPS(net="alex", version="0.1", spatial=True, verbose=False).cpu().eval()
    rows, scores, costs = [], [], []
    for c in cases:
        k, base, variant, prior = paths(c)
        held, end = cases[c][3:5]
        models = {"A": base / "A"}
        control = None
        for m in groups:
            run = ROOT / c / m
            sub = run / str(step)
            manifest = json.loads((run / "manifest.json").read_text())
            assert manifest["held"] == held and manifest["scene"] == k
            shared = {a:b for a,b in manifest.items() if a not in ("group","loss")}
            if control is not None:
                assert shared == control
            control = shared
            assert not set(held).intersection(manifest["schedule"])
            assert set(manifest["schedule"][:step]) == set(manifest["trajectory"][1:])
            assert digest(base/"poses.npz") == manifest["inputs"]["poses.npz"]
            stat = json.loads((sub / "stats.json").read_text())
            assert stat["step"] == step and stat["sha256"] == digest(sub / "layers.pt")
            costs.append(stat)
            shutil.copyfile(run/"manifest.json",reports/f"{c}-{m}.json")
            models[m] = sub
        for split, ids in [("source", [0]), ("video_fit", [end]), ("endpoint", [end]), ("holdout", held)]:
            for i in ids:
                f = f"{i:02}.png"
                target = base / "source.png" if i == 0 else refdir(c) / f
                gt = read(variant / "video" / f if split == "video_fit" else target)
                masks = dict(full=np.ones(gt.shape[:2], bool))
                if i:
                    with np.load(prior / "gates" / f"{i:02}.npz") as g:
                        masks.update({u:g[u].astype(bool) for u in ["visible","new","edge"]})
                    assert np.all(sum(masks[u].astype(int) for u in ("visible","new","edge")) == 1)
                candidates = dict(models)
                if split == "endpoint":
                    candidates["video"] = variant / "video"
                for m, directory in candidates.items():
                    im = read(directory / f)
                    assert im.shape == gt.shape == (320,512,3)
                    dist = net(tensor(im), tensor(gt))[0,0].numpy()
                    _, ss = structural_similarity(gt, im, channel_axis=-1, data_range=255,
                        gaussian_weights=True, sigma=1.5, use_sample_covariance=False, full=True)
                    for region, mask in masks.items():
                        diff = im[mask].astype(float) - gt[mask]
                        assert len(diff)
                        rows.append(dict(case=c, scene=k, step=step, split=split, frame=i,
                            region=region, model=m, pixels=int(mask.sum()),
                            mae=round(float(np.abs(diff).mean()),6),
                            psnr=round(float(10*np.log10(255**2/(diff**2).mean())),6),
                            ssim=round(float(ss[mask].mean()),6),
                            spatial_lpips=round(float(dist[mask].mean()),6)))
        for region in ("full", "visible", "new", "edge"):
            for m in models:
                sample = [r for r in rows if r["case"] == c and r["split"] == "holdout"
                          and r["model"] == m and r["region"] == region]
                assert [r["frame"] for r in sample] == held
                scores.append(dict(case=c, scene=k, step=step, region=region, model=m,
                                   n_views=len(sample), **avg(sample)))
    with (p.root/"results/geo-dense-v1/reports/holdout.csv").open() as prev:
        baseline = [r for r in csv.DictReader(prev) if r["model"] == "A"]
    assert len(baseline) == len(cases)*4
    for old in baseline:
        cur = next(r for r in scores if all(r[s] == old[s] for s in ("case","region","model")))
        assert all(abs(cur[s]-float(old[s])) < 1e-5 for s in FIELDS)
    macro = []
    for region in ("full", "visible", "new", "edge"):
        for m in models:
            sample = [r for r in scores if r["region"] == region and r["model"] == m]
            assert len(sample) == len(cases)
            macro.append(dict(step=step, region=region, model=m, scenes=len(sample), **avg(sample)))
    dump(folder/"per_view.csv",rows)
    dump(folder/"holdout.csv",scores)
    dump(folder/"cost.csv",costs)
    for split in ("source","endpoint","video_fit"):
        dump(folder/f"{split}.csv",[r for r in rows if r["split"] == split])
    dump(folder/"macro.csv",macro)
    merged = []
    for n in CHECKPOINTS:
        f = reports / str(n) / "macro.csv"
        if f.exists():
            with f.open() as inp:
                merged.extend(csv.DictReader(inp))
    dump(reports/"progress.csv",merged)
    print("validated",step,len(rows),"region scores",flush=True)


if __name__ == "__main__":
    evaluate(int(sys.argv[1]))
