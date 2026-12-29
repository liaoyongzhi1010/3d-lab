"""CPU-only, matched six-view audit. No inference, pose fitting or model selection.
python3 -B stats78.py [--conditioned] [--strict] [--out DIR] [--previous ../inspect77]
"""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import os
import re
import numpy as np
from PIL import Image

if not __debug__:
    raise RuntimeError("Run without -O to retain audit assertions")

ROOT = Path(__file__).resolve().parent
DA3_CHECKPOINT = "1e47a08338ca73a6d6a21d37fd060b26b993b672bc6ddf6295fe474df2592001"
PROJECT = Path(os.environ.get("CH3_PROJECT", ROOT.parent))
PREVIOUS = Path(os.environ.get("CH3_BASELINE", PROJECT/"inspect77"))
N = [[90, 0], [270, 0], [115, 12], [190, 15], [305, 0], [40, 0]]
V = [[30, 30], [90, -20], [150, 30], [210, -20], [270, 30], [330, -20]]
METRICS = ("iou", "lpips", "psnr", "union_psnr", "miss", "extra", "iou_64", "iou_191")
HIGHER = {"iou", "psnr", "union_psnr", "iou_64", "iou_191"}
CONTRASTS = {"backend_A": ("FS_A", "DA3_A"), "backend_F": ("FS_F", "DA3_F"),
             "guidance_DA3": ("DA3_A", "DA3_F"), "guidance_FS": ("FS_A", "FS_F")}
SPLITS = {"main": ".", "transfer": "transfer", "side": "side"}
EXPECTED = {"main": 78, "transfer": 6, "side": 6}
GROUPS = {"all": 78, "synthetic": 51, "GSO": 27, "transfer": 6, "side": 6}
ID = ["split", "group", "id", "label"]
DELTA = [p + k for k in METRICS for p in ("base_", "test_", "delta_")]
STATUS = ["outcome", "both_better", "both_worse"]
PAIR = ID + ["seed", "contrast", "base", "test"] + DELTA + STATUS


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def strip(p, mode):
    with Image.open(p) as im:
        assert im.size == (1920, 320) and im.mode == mode, p
        return np.stack(np.split(np.asarray(im), 6, axis=1))


def rig(angles):
    poses = []
    for a, h in np.deg2rad(angles):
        front = -np.array([np.cos(h)*np.cos(a), np.cos(h)*np.sin(a), np.sin(h)])
        right = np.cross([0., 0., -1.], front)
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.stack([right, np.cross(front, right), front], axis=1)
        pose[:3, 3] = -2*front
        poses.append(pose)
    return np.array(poses)


def check_cameras(p, nominal):
    """Check view ordering, relative rotations, centres and intrinsics without using RGB."""
    with np.load(p, allow_pickle=False) as z:
        inputs, targets, k = z["camera"], z["render"], z["intrinsic"]
        saved_error = z["error"] if "error" in z else None
    assert inputs.shape == targets.shape == (6, 4, 4) and np.isfinite(inputs).all(), p
    f = 0.5 / np.tan(np.deg2rad(47.1) / 2)
    assert k.shape == (6, 4) and np.allclose(k, [f, f, .5, .5], atol=2e-5), p
    # Estimated inputs can differ from nominal poses. Check both rigs only when supplied.
    c = np.concatenate([inputs, targets]) if nominal else targets
    ref = rig(V + N if nominal else N)
    assert np.allclose(c[:, 3], [0, 0, 0, 1], atol=1e-5), p
    r = ref[0, :3, :3] @ c[0, :3, :3].T
    assert np.isclose(np.linalg.det(r), 1, atol=2e-4), p
    assert np.allclose(r @ c[:, :3, :3], ref[:, :3, :3], atol=2e-4), p
    def centred(x):
        y = x[:, :3, 3].astype(float)
        y -= y.mean(0)
        return y / max(np.linalg.norm(y), 1e-12)
    assert np.allclose(centred(c) @ r.T, centred(ref), atol=2e-4), p
    # Camera diagnostic, not a score on the novel renders.
    u, _, vt = np.linalg.svd((rig(N)[:, :3, :3] @ targets[:, :3, :3].transpose(0, 2, 1)).sum(0))
    aligned = (u @ vt) @ inputs[:, :3, :3]
    cos = (np.sum(rig(V)[:, :3, :3] * aligned, axis=(1, 2)) - 1) / 2
    err = np.rad2deg(np.arccos(np.clip(cos, -1, 1)))
    if saved_error is not None:
        assert saved_error.shape == (6,) and np.allclose(saved_error, err, atol=0.1), p
    return float(np.mean(err if saved_error is None else saved_error))


def targets(prev, archive, row, split):
    i = row["id"]
    gt = prev / "gt" / i
    meta = load(gt / "meta.json")
    assert meta["id"] == i and meta["source_verified"] and meta["verified_standard_views"] == 6, gt
    assert meta["angles"] == N and (meta["radius"], meta["fov"], meta["size"]) == (2, 47.1, 320), gt
    if split == "side":
        assert meta["world_angles"] == [[(a+90) % 360, h] for a, h in N], gt
    assert sha(gt/"novel.png") == meta["rgb"] and sha(gt/"mask.png") == meta["mask"], gt
    base = (archive/"inspect65" if split == "main" else prev) / "bases" / i
    for name, digest in [("reference", row["reference"]), ("raw", row["depth"]),
                         ("GT", meta["gt"]), ("gt-mask", meta["gt_mask"]), ("input", meta["input"])]:
        assert sha(base / (name+".png")) == digest, base/name
    truth = strip(gt/"mask.png", "L") > 127
    assert np.array_equal(truth.sum((1, 2)), meta["pixels"]) and truth.any((1, 2)).all(), gt
    return meta, strip(gt/"novel.png", "RGB"), truth


def score_view(v, x, alpha, y, gt):
    err = np.square((x.astype(float)-y) / 255).mean(-1)
    pred = alpha > 127
    def psnr(mse):
        return -10*np.log10(max(float(mse), 1e-12))
    checks = dict(psnr=psnr(err.mean()), union_psnr=psnr(err[gt | pred].mean()),
                  miss=(gt & ~pred).sum() / gt.sum(), extra=(pred & ~gt).sum() / gt.sum())
    for threshold, key in [(127, "iou"), (64, "iou_64"), (191, "iou_191")]:
        f = alpha > threshold
        checks[key] = (gt & f).sum() / (gt | f).sum()
    for key, expected in checks.items():
        assert abs(v[key] - expected) < 1e-7, (key, v[key], expected)
    assert np.isfinite(v["lpips"]) and v["lpips"] >= -1e-6, v
    return np.array([float(v[key]) for key in METRICS])


def conditioning_protocol(root, renderer):
    # Read the frozen pilot list without importing GPU code or executing the model.
    assert sha(renderer) == sha(root/"fields78.py"), renderer
    assignments = [n for n in ast.parse(renderer.read_text()).body
                   if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PRIORITY"]
    assert len(assignments) == 1, renderer
    pilot = ast.literal_eval(assignments[0].value)
    assert len(set(pilot)) == len(pilot) == 8, renderer
    return set(pilot), sha(root/"posed78.py"), sha(root/"complete78.py")


def check_conditioning(info, protocol, diagnostics, arm, d):
    assert info["mode"] == "pose-conditioned", d
    assert info["pilot_script"] == protocol["pilot_script"], d
    if protocol["pilot"]:
        assert "completion" not in info, d
    else:
        assert info["completion"] == protocol["completion"], d
    for field in ("median_ray_error_px", "adapter_scale", "offset_px"):
        assert type(info[field]) in (int, float) and np.isfinite(info[field]), (d, field)
        diagnostics[arm+"_"+field] = info[field]
    assert 0 <= info["median_ray_error_px"] < 5, d


def verify_model(root, row, masks, gt, script, renderer=None, nominal=False,
                 protocol=None, diagnostics=None):
    da3 = renderer is not None
    tag = f"{row['id']}-{row['seed']}"
    d = root/"fields"/tag
    sc = load(root/"novel"/tag/"metrics.json")
    meta, rgb, truth = gt
    assert sc["id"] == row["id"] and sc["seed"] == row["seed"] and sc["angles"] == N, d
    assert sc["script"] == script and sc["gt"] == meta["rgb"] and sc["gtmask"] == meta["mask"], d
    output = {}
    for arm in "AF":
        info = load(d/(arm+"-field.json"))
        assert info["arm"] == arm and info["source"] == row[arm][1] and info["angles"] == N, d
        if da3:
            assert info["id"] == row["id"] and info["seed"] == row["seed"], d
            assert info["script"] == renderer and info["checkpoint"] == DA3_CHECKPOINT, d
            assert info["model"] == "DA3-GIANT-1.1" and info["splats"] > 0, d
            if protocol is not None:
                assert not nominal and diagnostics is not None, d
                check_conditioning(info, protocol, diagnostics, arm, d)
            else:
                assert info["mode"] != "pose-conditioned" and (info["mode"] != "unposed") == nominal, d
            assert info["mask_sha"] == masks[arm] and info["alpha"] == sc[arm]["alpha"], d
        else:
            assert info["mask"] == "u2net", d
        obs = sc[arm]
        assert obs["render"] == info["render"] and obs["ply"] == info["ply"], d
        assert re.fullmatch("[0-9a-f]{64}", obs["ply"]), d
        for key, suffix in [("render", "-field.png"), ("alpha", "-alpha.png"), ("poses", "-poses.npz")]:
            assert sha(d/(arm+suffix)) == obs[key], (d, arm, key)
        angle = check_cameras(d/(arm+"-poses.npz"), nominal)
        if "poses_mean_error_deg" in info:
            assert abs(angle - info["poses_mean_error_deg"]) < .1, d
        x = strip(d/(arm+"-field.png"), "RGB")
        alpha = strip(d/(arm+"-alpha.png"), "L")
        assert [v["view"] for v in obs["views"]] == list(range(1, 7)), d
        name = ("DA3_" if da3 else "FS_") + arm
        output[name] = (np.stack([score_view(v, x[j], alpha[j], rgb[j], truth[j])
                                  for j, v in enumerate(obs["views"])]), angle)
    return output


def verify_pair(prev, current, archive, row, split, script, renderer, nominal,
                protocol=None, diagnostics=None):
    tag = f"{row['id']}-{row['seed']}"
    gt = targets(prev, archive, row, split)
    masks = {}
    folder = prev/"fields"/tag
    for arm in "AF":
        raw = (archive if split == "main" else prev) / row[arm][0]
        info = load(folder/(arm+"-input.json"))
        assert raw.parent.name == tag and raw.name == arm+".png", raw
        assert sha(raw) == row[arm][1] == info["source"], raw
        with Image.open(raw) as im:
            assert im.size == (640, 960), raw
            im.verify()
        p = folder/(arm+"-masks.png")
        masks[arm] = sha(p)
        assert masks[arm] == info["mask"], p
        strip(p, "L")
    data = verify_model(prev, row, masks, gt, script)
    data.update(verify_model(current, row, masks, gt, script, renderer, nominal, protocol, diagnostics))
    return data, gt[0]["asset"]


def compare(baseline, candidate):
    values = {}
    for idx, metric in enumerate(METRICS):
        x = float(baseline[idx])
        y = float(candidate[idx])
        values.update({"base_"+metric: x, "test_"+metric: y, "delta_"+metric: y-x})
    i, l = values["delta_iou"], values["delta_lpips"]
    won = i > 0 and l < 0
    lost = i < 0 and l > 0
    outcome = ("both_better" if won else "both_worse" if lost else "tie_or_one_tied"
               if i == 0 or l == 0 else "iou_only" if i > 0 else "lpips_only")
    return dict(values, outcome=outcome, both_better=int(won), both_worse=int(lost))


def objects_for(pairs):
    columns = []
    grouped = {}
    for r in pairs:
        grouped.setdefault((r["split"], r["id"], r["contrast"]), []).append(r)
    for group in grouped.values():
        key = group[0]
        x, y = [np.array([[p[side + m] for m in METRICS] for p in group]).mean(0)
                for side in ["base_", "test_"]]
        planned = 3 if key["split"] == "main" else 1
        columns.append(dict({k: key[k] for k in ID+["contrast", "base", "test"]},
                            seeds=len(group), planned_seeds=planned,
                            seeds_both_better=sum(p["both_better"] for p in group),
                            seeds_both_worse=sum(p["both_worse"] for p in group),
                            **compare(x, y)))
    return columns


def aggregate(pairs, objects, order):
    summary, wins = [], []
    for group, expected in GROUPS.items():
        for contrast, (base, test) in CONTRASTS.items():
            def eligible(r):
                return r["contrast"] == contrast and (
                    r["split"] == "main" if group == "all" else r["group"] == group)
            p = [item for item in pairs if eligible(item)]
            o = [item for item in objects if eligible(item)]
            if not o:
                continue
            o.sort(key=lambda r: order[r["id"]] if r["split"] == "main" else r["id"])
            complete = [r for r in o if r["seeds"] == r["planned_seeds"]]
            n = len(o)
            boot = np.random.default_rng(7401).integers(0, n, size=(10000, n))
            def ci(x):
                if n < 2:
                    return "", ""
                return np.quantile(np.asarray(x)[boot].mean(1), [.025, .975])
            info = dict(group=group, contrast=contrast, base=base, test=test,
                        pairs=len(p), planned_pairs=expected, objects=n, complete_objects=len(complete))
            rates = [r["seeds_both_better"]/r["seeds"] for r in o]
            lo, hi = ci(rates)
            wins.append(dict(info, both_better=sum(r["both_better"] for r in p),
                             both_worse=sum(r["both_worse"] for r in p),
                             iou_only=sum(r["outcome"]=="iou_only" for r in p),
                             lpips_only=sum(r["outcome"]=="lpips_only" for r in p),
                             tied_any=sum(r["outcome"]=="tie_or_one_tied" for r in p),
                             object_weighted_rate=np.mean(rates), rate_lo=lo, rate_hi=hi,
                             objects_both_better=sum(r["both_better"] for r in o),
                             all_seeds_both_better=sum(r["seeds"] == r["seeds_both_better"] for r in complete)))
            for m in METRICS:
                sign = 1 if m in HIGHER else -1
                delta = [r["delta_"+m] for r in o]
                lo, hi = ci(delta)
                summary.append(dict(info, metric=m, higher=int(sign > 0),
                                    base_mean=np.mean([r["base_"+m] for r in o]),
                                    test_mean=np.mean([r["test_"+m] for r in o]),
                                    delta=np.mean(delta), lo=lo, hi=hi,
                                    wins=sum(r["delta_"+m]*sign>0 for r in p),
                                    ties=sum(r["delta_"+m]==0 for r in p),
                                    wins_obj=sum(d*sign>0 for d in delta)))
    return summary, wins


def save(out, name, rows, columns=None, conditioned=False):
    path = out/f"backend-{name}.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        fields = columns or list(rows[0])
        if conditioned:
            fields = ["da3_mode"] + fields
            rows = (dict(r, da3_mode="pose-conditioned") for r in rows)
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def run(args):
    prev = args.previous
    archive = args.archive or prev.parent/"inspect69/archive"
    script = sha(prev/"score77.py")
    renderer_path = args.renderer or args.current/"fields78.py"
    renderer = sha(renderer_path)
    current = args.current/"conditioned" if args.conditioned else args.current
    out = args.out or (current if args.conditioned else ROOT)
    if args.conditioned:
        if out.resolve() in (ROOT.resolve(), args.current.resolve()):
            raise ValueError("Refusing to overwrite the unconditioned reports")
        pilot, pilot_sha, completion_sha = conditioning_protocol(args.current, renderer_path)
        seen = set()
    with (prev/"stage-objects.csv").open(encoding="utf-8-sig") as f:
        names = {r["id"]: r["label"] for r in csv.DictReader(f)}
    order = {i: j for j, i in enumerate(names)}
    pairs, views, missing, poses = [], [], [], []
    for split, rel in SPLITS.items():
        old, new = prev/rel, current/rel
        jobs = load(old/"plan.json")
        tags = {f"{r['id']}-{r['seed']}" for r in jobs}
        assert len(jobs) == len(tags) == EXPECTED[split], split
        if split == "main":
            assert len(names) == 26 and {r["id"] for r in jobs} == names.keys()
            for i in names:
                assert {r["seed"] for r in jobs if r["id"] == i} == {2718 if i=="X174" else 42, 123, 2026}
        else:
            assert tags == {f"Q{j:02d}-42" for j in range(1, 7)}
        extras = {p.parent.name for p in (new/"novel").glob("*/metrics.json")} - tags
        assert not extras, (split, extras)
        for row in jobs:
            i, seed = row["id"], row["seed"]
            tag = f"{i}-{seed}"
            required = [new/"novel"/tag/"metrics.json"]
            required.extend(new/"fields"/tag/(a+s) for a in "AF"
                            for s in ["-field.json", "-field.png", "-alpha.png", "-poses.npz"])
            pending = [p.name for p in required if not p.is_file()]
            if pending:
                missing.append(dict(split=split, id=i, seed=seed, missing=" ".join(pending)))
                continue
            diagnostics, protocol = {}, None
            if args.conditioned:
                key = rel + "/" + tag
                protocol = dict(pilot=key in pilot, pilot_script=pilot_sha, completion=completion_sha)
                diagnostics["pilot"] = int(protocol["pilot"])
                seen.add(key)
            try:
                data, asset = verify_pair(old, new, archive, row, split, script, renderer, args.nominal,
                                          protocol, diagnostics)
            except Exception as e:
                raise ValueError(f"Verification failed for {split}/{tag}: {e}") from e
            group = split if split != "main" else ("GSO" if asset["source"] == "GSO" else "synthetic")
            meta = dict(split=split, group=group, id=i, label=names.get(i, asset["spec"]), seed=seed)
            poses.append(dict(meta, da3_nominal=int(args.nominal), **diagnostics,
                              **{name+"_deg": y[1] for name, y in data.items()}))
            for c, (base, test) in CONTRASTS.items():
                k = dict(meta, contrast=c, base=base, test=test)
                x, y = data[base][0], data[test][0]
                pairs.append(dict(k, **compare(x.mean(0), y.mean(0))))
                for j, (az, el) in enumerate(N):
                    views.append(dict(k, view=j+1, az=az, el=el, **compare(x[j], y[j])))
    if args.strict and missing:
        raise RuntimeError(f"{len(missing)} pair(s) not ready, first: {missing[0]}")
    if not pairs:
        raise RuntimeError("No complete pairs yet. No output written.")
    objects = objects_for(pairs)
    summary, wins = aggregate(pairs, objects, order)
    if args.strict:
        if args.conditioned:
            assert pilot <= seen and len(seen - pilot) == 82
        assert len(wins) == 20 and all(r["pairs"] == r["planned_pairs"] for r in wins)
    for r in wins:
        if r["group"] not in ("synthetic", "GSO"):
            print(f"{r['group']:8} {r['contrast']:13} {r['both_better']}/{r['pairs']} both improved, "
                  f"{r['both_worse']} both worse")
    print(f"Verified {len(pairs)//4} matched sets, pending {len(missing)}")
    if args.check_only:
        return
    out.mkdir(exist_ok=True, parents=True)
    def emit(name, items, columns=None):
        save(out, name, items, columns, args.conditioned)
    emit("poses", poses)
    emit("pairs", pairs, PAIR)
    emit("views", views)
    emit("objects", objects)
    emit("summary", summary)
    emit("wins", wins)
    emit("failures", [r for r in pairs if not r["both_better"]], PAIR)
    emit("pending", missing, ["split", "id", "seed", "missing"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current", type=Path, default=ROOT)
    p.add_argument("--previous", type=Path, default=PREVIOUS)
    p.add_argument("--archive", type=Path, default=os.environ.get("CH3_ARCHIVE"))
    p.add_argument("--renderer", type=Path, help="Exact DA3 script used for this run")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--conditioned", action="store_true", help="Evaluate predicted poses with camera conditioning under --current/conditioned")
    mode.add_argument("--nominal", action="store_true", help="Validate a DA3 run with input poses fixed to the nominal rig")
    p.add_argument("--out", type=Path, help="CSV destination, defaults to conditioned/ when --conditioned")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--check-only", action="store_true")
    run(p.parse_args())
