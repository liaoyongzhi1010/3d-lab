"""Offline endpoint audit of the six development scenes. Run from $R after env.sh.

python code/ch4/code/choice_eval.py --methods flash view genrec gen3c

All methods use rows 5..314 before computing image/feature/edge maps. The GT is
read only here. These are generator diagnostics, not held-out 3DGS results.
"""
import argparse
import csv
import json
import os
from itertools import islice
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["WIDTH_PROTOCOL"] = "padded"

import cv2 as cv
import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

from choice_panel import BOTTOM, FOCUS, TOP, box, panels
from trust7_common import dest, digest, inputs, root, trials
from trust7_recall import supported
from trust7_score import readref, rgb
from trust7_tracks import distance, edges


BASE = root / "results/choice8"
METHODS = ("flash", "view", "genrec", "gen3c")
REGIONS = ("all", "visible", "edge", "new")
VALID = slice(TOP, BOTTOM)
METRICS = ("psnr", "ssim", "lpips")
EDGE_FIELDS = ("missing", "fresh", "recovered", "verified", "recall", "precision", "recall4", "recall8")


def write_csv(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def uint8(arr):
    if arr.shape != (320, 512, 3) or not np.isfinite(arr).all():
        raise ValueError(f"Invalid RGB array {arr.shape}")
    return np.rint(arr * 255).astype("uint8")


def load_scene(t, rec, methods):
    name = t["name"]
    policy = dest / name / "policy.npz"
    if (rec["scene"] != t["scene"] or rec["inputs"] != inputs(t)
            or rec["policy"] != digest(policy)):
        raise ValueError(f"{name}: source, render, video or frozen policy mismatch")
    with np.load(policy) as f:
        zones = f["zones"]
    if zones.shape != (320, 512) or not np.isin(zones, [0, 1, 2]).all():
        raise ValueError(f"{name}: invalid trust7 partition")
    common = np.zeros_like(zones, dtype=bool)
    common[VALID] = True
    with np.load(dest / "preflight" / name / "calibration.npz") as c:
        if not np.array_equal(common, c["valid"]):
            raise ValueError(f"{name}: unexpected common camera support")
    masks = {"all": common[VALID]}
    masks.update({r: zones[VALID] == i for i, r in enumerate(REGIONS[1:])})
    if any(not mask.any() for mask in masks.values()):
        raise ValueError(f"{name}: empty region")

    # The Flash3D anchor defines novel edges even when omitted from the panel.
    paths = {"flash": t["A"]}
    for method in methods:
        if method != "flash":
            paths[method] = t["V"] if method == "view" else BASE / name / method / "final.png"
    frames = {m: uint8(rgb(path)) for m, path in paths.items()}
    frames["gt"] = uint8(readref(t))  # verifies provenance.csv GT hash
    meta = dict(name=name, scene=t["scene"], box_xyxy=box(name), policy=digest(policy),
                sha256={m: digest(path) for m, path in paths.items()})
    return frames, masks, meta


def contours(arr):
    # trust7_recall.supported indexes a 320x512 canvas. Pad only the contour
    # outputs, never the images, so invalid rows can't induce matching edges.
    e, d = edges(arr[VALID].astype("f") / 255)
    return (np.pad(e, ((TOP, 320 - BOTTOM), (0, 0))),
            np.pad(d, ((TOP, 320 - BOTTOM), (0, 0), (0, 0))))


def edge_stats(anchor, ref, pred, new):
    ea, _ = anchor
    eg, gd = ref
    ep, pd = pred
    novel = np.zeros_like(eg)
    novel[VALID] = new & (distance(ea)[VALID] > 2)
    missing = eg & novel
    fresh = ep & novel
    # Same signed-gradient test (30 degrees) and denominators as trust7_recall.
    # Recall counts GT omissions supported by *fresh* contours. Precision checks
    # fresh predictions against *all* valid GT edges. Neither counts pairs.
    n, k = int(missing.sum()), int(fresh.sum())
    hits = [int(supported(missing, gd, fresh, pd, r).sum()) for r in (2, 4, 8)]
    correct = int(supported(fresh, pd, eg, gd).sum())
    assert 0 <= hits[0] <= hits[1] <= hits[2] <= n and 0 <= correct <= k
    return dict(missing=n, fresh=k, recovered=hits[0], verified=correct,
                recall=hits[0] / n if n else "", precision=correct / k if k else "",
                recall4=hits[1] / n if n else "", recall8=hits[2] / n if n else "")


def tensor(im):
    return torch.tensor(im.copy()).permute(2, 0, 1).float()[None] / 127.5 - 1


def scores(im, ref, masks, net, spatial):
    """Match detail20_score: scalar full-field scores, map averages per region."""
    im, ref = im[VALID], ref[VALID]
    x, y = tensor(im), tensor(ref)
    lp = net(x, y).item()
    lp_map = spatial(x, y)[0, 0].numpy()
    ss, ss_map = structural_similarity(ref, im, channel_axis=-1, data_range=255,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False, full=True)
    mse = np.square(im.astype(float) - ref).mean(2)
    for region, mask in masks.items():
        psnr = 10 * np.log10(255**2 / max(1e-10, mse[mask].mean()))
        ssim = ss if region == "all" else float(ss_map[mask].mean())
        lpips_value = lp if region == "all" else float(lp_map[mask].mean())
        if not np.isfinite([psnr, ssim, lpips_value]).all():
            raise ValueError(f"Non-finite metric in {region}")
        yield dict(region=region, pixels=int(mask.sum()), psnr=psnr, ssim=ssim, lpips=lpips_value)


def macro(records, methods):
    for method in methods:
        for region in REGIONS:
            rows = [r for r in records if r["method"] == method and r["region"] == region]
            assert [r["name"] for r in rows] == list(FOCUS)
            row = dict(method=method, region=region, scenes=len(rows))
            for field in (*METRICS, "recall", "precision", "recall4", "recall8"):
                values = [r[field] for r in rows if r[field] != ""]
                row[field] = float(np.mean(values)) if values else ""
                if field in ("recall", "precision"):
                    row["n_" + field] = len(values)
            yield row


@torch.no_grad()
def evaluate(methods):
    cv.setNumThreads(2)
    torch.set_num_threads(3)
    ts = list(islice(trials(), 6))
    if any(t["tag"] != "high" for t in ts) or [t["name"] for t in ts] != list(FOCUS):
        raise ValueError("Unexpected trust7 scene list")
    frozen = json.loads((dest / "frozen.json").read_text())["records"]
    meta = {r["name"]: r for r in frozen if r["tag"] == "high"}
    jobs = [(t, *load_scene(t, meta[t["name"]], methods)) for t in ts]
    out = BASE / "tables" / "_".join(methods)
    out.mkdir(exist_ok=True, parents=True)
    panels(out, [(t, frames) for t, frames, _, _ in jobs], methods)
    net = lpips.LPIPS(net="alex", version="0.1", verbose=False).cpu().eval()
    spatial = lpips.LPIPS(net="alex", version="0.1", spatial=True, verbose=False).cpu().eval()
    records = []
    for t, frames, masks, _ in jobs:
        contours_by_method = {m: contours(frame) for m, frame in frames.items()}
        for method in methods:
            edge = edge_stats(contours_by_method["flash"], contours_by_method["gt"],
                              contours_by_method[method], masks["new"])
            if method == "flash":
                assert edge["fresh"] == edge["recovered"] == 0
            for score in scores(frames[method], frames["gt"], masks, net, spatial):
                details = edge if score["region"] == "new" else dict.fromkeys(EDGE_FIELDS, "")
                records.append(dict(name=t["name"], scene=t["scene"], angle=t["angle"],
                                    method=method, **score, **details))
        print(t["name"], "scored", flush=True)
    means = list(macro(records, methods))
    write_csv(out / "scenes.csv", records)
    write_csv(out / "means.csv", means)
    manifest = dict(methods=methods, common_xyxy=[0, TOP, 512, BOTTOM], scenes=[j[3] for j in jobs],
                    code={p: digest(Path(__file__).with_name(p)) for p in
                          ("choice_eval.py", "choice_panel.py", "trust7_recall.py", "trust7_tracks.py")})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for row in means:
        if row["region"] == "new":
            print(row)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    if len(args.methods) != len(set(args.methods)):
        parser.error("A method may occur only once")
    evaluate(args.methods)
