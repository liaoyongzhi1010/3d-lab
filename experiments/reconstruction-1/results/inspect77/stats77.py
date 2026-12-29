"""Offline paired audit of original six-view RGB, U2-Net masks and 3DGS diagnostics.

python3 -B inspect77/stats77.py [--strict] [--check-only] [--fields DIR] [--out DIR]
Set CH3_PROJECT to the directory containing inspect69, inspect72, inspect74, inspect75.
Only archived RGB scores are used. GT masks always refer to the original six views.
No comparison of the new cameras to the original GT images is made.

Rates are fractions. All six views contribute equally to a seed mean. A/F must both
be present for that seed to enter a paired mean. Within each object average available
paired seeds, then give each object equal weight. Bootstrap 10,000 paired object
means with seed 7401 as in inspect74. Partial snapshots report denominators.

mask_fn_gt and mask_fp_gt divide unsupported and excess U2-Net pixels by GT
area. lost_gt and recovered_gt compare U2-Net to the original thresholded RGB
proxy within GT area. lost_fraction_of_correct divides lost GT pixels by the
intersection of the RGB proxy and GT. The mask comparison alone does not isolate
a causal U2-Net error. A missing PLY is reported as unverified locally.
"""
import argparse
import csv
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

if not __debug__:
    raise RuntimeError("Run without -O to enforce all archival checks")

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("CH3_PROJECT", HERE.parent))
sys.path.insert(0, str(PROJECT))
from inspect74.stats74 import ARCH, BASE, plan, sample, read, sha

ANGLES = [[90, 0], [270, 0], [115, 12], [190, 15], [305, 0], [40, 0]]
RGB = ("met3r", "lpips", "overlap", "iou", "err1", "err3")
MASK = ("mask_iou", "mask_fn_gt", "mask_fp_gt", "lost_gt", "recovered_gt",
        "lost_fraction_of_correct", "mask_iou_minus_rgb")
FIELD = ("poses_mean_error_deg", "splats", "scale")
KEYS = RGB + MASK + FIELD
STAGES = {k: label for label, keys in [("rgb", RGB), ("u2net", MASK),
                                      ("diagnostic", FIELD)] for k in keys}


def save(folder, name, rows):
    target = folder / f"stage-{name}.csv"
    temp = target.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)


def tiles(p, mode, strip=False):
    with Image.open(p) as im:
        assert im.format == "PNG" and im.size == ((1920, 320) if strip else (640, 960)), p
        x = np.asarray(im.convert(mode))
    h, w = (1, 6) if strip else (3, 2)
    return x.reshape(h, 320, w, 320, *x.shape[2:]).swapaxes(1, 2).reshape(6, 320, 320, *x.shape[2:])


def silhouette(rgb):
    """NumPy equivalent of real37_eval.mask. Keep 8-connected components >=48 px."""
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(edge, axis=0)
    threshold = max(12., 6 * np.median(np.sqrt(((edge-bg)**2).mean(-1))))
    active = ((rgb-bg)**2).sum(-1) > 3 * threshold**2
    y, x = np.nonzero(np.diff(active, axis=1, prepend=False, append=False))
    spans = list(zip(y[::2].tolist(), x[::2].tolist(), x[1::2].tolist()))
    parent = list(range(len(spans)))
    def root(j):
        while parent[j] != j:
            parent[j] = parent[parent[j]]
            j = parent[j]
        return j
    first = 0
    for j, (row, left, stop) in enumerate(spans):
        while spans[first][0] < row-1:
            first += 1
        for k in range(first, j):
            sy, sl, ss = spans[k]
            if sy == row or sl > stop:
                break
            if ss >= left:
                parent[root(k)] = j
    area = [0]*len(spans)
    for j, (_, left, stop) in enumerate(spans):
        area[root(j)] += stop-left
    for j, (row, left, stop) in enumerate(spans):
        if area[root(j)] < 48:
            active[row, left:stop] = False
    return active


def mask_stats(pred, rgb, truth):
    """FP and FN use GT area. Lost/recovered are differences of binary proxies."""
    denom = int(truth.sum())
    tp = int((rgb & truth).sum())
    lost = int((rgb & truth & ~pred).sum())
    recovered = int((~rgb & truth & pred).sum())
    assert denom > 0 and tp + recovered - lost == (pred & truth).sum()
    iou = (pred & truth).sum() / (pred | truth).sum()
    return dict(mask_iou=iou, mask_fn_gt=(truth & ~pred).sum()/denom,
                mask_fp_gt=(pred & ~truth).sum()/denom, lost_gt=lost/denom,
                recovered_gt=recovered/denom, lost_fraction_of_correct=lost/tp if tp else "",
                mask_iou_minus_rgb=iou-(rgb & truth).sum()/(rgb | truth).sum())


def field_stats(folder, arm, record):
    marker = folder / f"{arm}-field.json"
    if not marker.exists():
        return {}
    data = read(marker)
    assert record["mask_sha"] and data["source"] == record["rgb_sha"], marker
    assert (data["arm"], data["mask"], data["angles"]) == (arm, "u2net", ANGLES), marker
    assert data["splats"] > 0 and .45 <= data["scale"] <= 2.2, marker
    assert re.fullmatch("[0-9a-f]{64}", data["ply"]), marker
    for key, ext in (("field", "png"), ("poses", "npz"), ("alpha", "png")):
        path = folder / f"{arm}-{key}.{ext}"
        record[key+"_sha"] = sha(path)
        if ext == "png":
            tiles(path, "RGB" if key == "field" else "L", strip=True)
    assert data["render"] == record["field_sha"], marker
    with np.load(folder/f"{arm}-poses.npz", allow_pickle=False) as z:
        for k, shape in (("camera", (6, 4, 4)), ("render", (6, 4, 4)),
                         ("intrinsic", (6, 4)), ("error", (6,))):
            assert z[k].shape == shape and np.isfinite(z[k]).all(), (marker, k)
        assert np.allclose(z["intrinsic"], [1.1471826, 1.1471826, .5, .5]), marker
        assert np.isclose(z["error"].mean(), data["poses_mean_error_deg"]), marker
    record["ply_sha_reported"] = data["ply"]
    for directory in (folder, folder.parent.parent/"models"/folder.name):
        ply = directory / f"{arm}.ply"
        if ply.is_file():
            assert sha(ply) == data["ply"], ply
            record["ply_verified_locally"] = 1
    return {k: data[k] for k in FIELD}


def analyze(folder):
    with (PROJECT/"inspect69/data/matched.csv").open(encoding="utf-8-sig") as f:
        archived = list(csv.DictReader(f))
    ledger = {(r["id"], int(r["seed"])): r for r in archived}
    assert len(archived) == len(ledger) == 78
    jobs = read(HERE/"plan.json")
    planned = {(r["id"], r["seed"]): r for r in jobs}
    assert len(jobs) == 78 and ledger.keys() == planned.keys()
    pairs, views, manifest = [], [], []
    for i, cfg in plan.items():
        base = BASE / "bases" / i
        gt = tiles(base/"gt-mask.png", "RGB")[..., 0] > 0
        depth_fg = tiles(base/"raw.png", "RGBA")[..., 3] > 127
        projected_iou = (depth_fg & gt).sum((1, 2)) / (depth_fg | gt).sum((1, 2))
        hashes = {k: sha(base/f"{name}.png") for k, name in (("gt", "GT"),
                  ("gt_mask", "gt-mask"), ("input", "input"), ("reference", "reference"),
                  ("depth_F", "raw"))}
        assert len(set(cfg["seeds"])) == 3
        for idx, n in enumerate(cfg["seeds"]):
            saved = ledger[i, n]
            job = planned[i, n]
            assert all(saved[k] == h for k, h in hashes.items()), (i, n)
            assert job["depth"] == hashes["depth_F"] and job["reference"] == hashes["reference"]
            tag = f"{i}-{n}"
            dst = folder/tag
            pair = dict(id=i, label=cfg["label"], seed=n, tgs_iou=projected_iou.mean())
            for a in "AF":
                score = sample(i, idx, a)
                rgb_path = ARCH/job[a][0]
                assert rgb_path.parent.name == tag and rgb_path.name == a+".png"
                assert saved["status_"+a] == "verified" and score["sha"] == saved["sha_"+a], (tag, a)
                assert score["sha"] == job[a][1] == sha(rgb_path), (tag, a)
                if i == "N10" and a == "F" and n in (123, 2026):
                    # inspect58 stored the optional spatial map hash in "strength".
                    # Its fixed scalar .75 was also checked in a pixel-exact replay.
                    replay = read(PROJECT/"inspect75"/"records"/tag/"result.json")
                    assert (replay["strength"], replay["maximum"]) == (.75, 0)
                    assert replay["rgb"] == score["sha"] and replay["depth"] == hashes["depth_F"]
                rec = dict(id=i, seed=n, arm=a, **hashes, rgb_sha=score["sha"], mask_sha="",
                           field_sha="", poses_sha="", alpha_sha="", ply_sha_reported="", ply_verified_locally=0)
                masks = None
                src = dst / f"{a}-input.json"
                if src.is_file():
                    meta = read(src)
                    path = dst / f"{a}-masks.png"
                    assert meta["source"] == score["sha"] and meta["mask"] == sha(path), src
                    rec["mask_sha"] = meta["mask"]
                    masks = tiles(path, "L", strip=True) > 127
                    rgb = tiles(rgb_path, "RGB")
                field = field_stats(dst, a, rec)
                manifest.append(rec)
                obs = []
                for j, orig in enumerate(score["views"]):
                    row = dict(id=i, seed=n, arm=a, view=j+1, next=(j+1)%6+1,
                               tgs_iou=projected_iou[j], **{k: orig[k] for k in RGB},
                               **{k: "" for k in MASK})
                    if masks is not None:
                        fg = silhouette(rgb[j])
                        assert (abs((fg & gt[j]).sum()/(fg | gt[j]).sum()-orig["iou"]) < 1e-6
                                and fg.sum() == orig["pixels"]), (tag, a, j+1)
                        row.update(mask_stats(masks[j], fg, gt[j]))
                    obs.append(row)
                views.extend(obs)
                for k in RGB + MASK:
                    values = [r[k] for r in obs if r[k] != ""]
                    value = np.mean(values) if len(values) == 6 else ""
                    if k in RGB:
                        assert abs(value-score["avg"][k]) < 1e-6 and abs(value-float(saved[k+"_"+a])) < 1e-6
                    pair[a+"_"+k] = value
                pair.update({a+"_"+k: field.get(k, "") for k in FIELD})
            for k in KEYS:
                x, y = (pair[a+"_"+k] for a in "AF")
                pair["delta_"+k] = y-x if "" not in (x,y) else ""
            pair["both_lower"] = int(pair["delta_met3r"] < 0 and pair["delta_lpips"] < 0)
            pairs.append(pair)
    assert (len(pairs), len(views), len(manifest)) == (78, 936, 156)
    return pairs, views, manifest


def summarize(pairs):
    objects, summary = [], []
    for name in plan:
        group = [r for r in pairs if r["id"] == name]
        row = dict(id=name, label=group[0]["label"], tgs_iou=group[0]["tgs_iou"],
                   both_lower_seeds=sum(r["both_lower"] for r in group))
        for key in KEYS:
            selected = [r for r in group if r["delta_"+key] != ""]
            row["seeds_"+key] = len(selected)
            for prefix in ("A_", "F_", "delta_"):
                k = prefix+key
                row[k] = np.mean([r[k] for r in selected]) if selected else ""
        objects.append(row)
    for k in KEYS:
        selected = [r for r in objects if r["seeds_"+k]]
        count = len(selected)
        if not count:
            continue
        delta = np.array([r["delta_"+k] for r in selected])
        rng = np.random.default_rng(7401)
        means = delta[rng.integers(count, size=(10000, count))].mean(1)
        lo, hi = np.quantile(means, [.025,.975]) if count > 1 else ("","")
        entries = [r for r in pairs if r["delta_"+k] != ""]
        summary.append(dict(stage=STAGES[k], metric=k, objects=count, pairs=len(entries),
            complete_objects=sum(r["seeds_"+k] == 3 for r in selected),
            A=np.mean([r["A_"+k] for r in selected]), F=np.mean([r["F_"+k] for r in selected]),
            delta=delta.mean(), lo=lo, hi=hi, lower_pairs=sum(r["delta_"+k] < 0 for r in entries),
            lower_objects=(delta < 0).sum()))
    return objects, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--fields", type=Path, default=HERE/"fields")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    pairs, views, manifest = analyze(args.fields)
    objects, summary = summarize(pairs)
    print("RGB both lower",sum(r["both_lower"] for r in pairs),"/ 78. All seeds",
          sum(r["both_lower_seeds"] == 3 for r in objects),"/ 26. Mean TGS IoU",np.mean([r["tgs_iou"] for r in objects]))
    for row in summary:
        print(row["metric"], row["pairs"], "A %.7f F %.7f diff %+.7f" % (row["A"],row["F"],row["delta"]))
    if args.strict:
        assert all(x["field_sha"] and x["mask_sha"] for x in manifest), "Incomplete field return"
    if not args.check_only:
        args.out.mkdir(exist_ok=True, parents=True)
        for name, rows in (("pairs",pairs), ("views",views), ("objects",objects),
                           ("summary",summary), ("manifest",manifest)):
            save(args.out, name, rows)


if __name__ == "__main__":
    main()
