"""Offline CPU adapter for the second six development endpoints.

From $R after env.sh, run e.g.
python code/ch4/code/choice_extra_eval.py --methods flash view genrec
"""
import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import choice_eval as score
import choice_panel as panel
import choice_roi as roi
import choice_viewer as viewer
from choice_eval import digest, np

BASE = score.BASE
EXTRA = BASE / "extra"
COHORT = {
    "032": "2177ca3a775a9ee9",
    "211": "b8191dcd04692f41",
    "225": "0c916bcc9351521e",
    "069": "cf2f6b8cf233a07d",
    "129": "2b1da1fbe7f18f7e",
    "224": "ed952d18d27ec9c8",
}


# Offline captions describe what is actually inside the locked boxes at t=1.
# The selection ledger retains the original source-based hypotheses.
ENDPOINT_CAPTIONS = {
    "211": "越过扶手后的客厅与壁炉",
    "069": "白色柜体下方的抽屉与地面",
    "224": "壁挂电视、绿植与壁炉",
}


def plans():
    rows = json.loads((EXTRA / "choices.json").read_text())
    ts = [dict(r, tag="high", name=f"{int(r['n']):03d}") for r in rows]
    if len(ts) != 6 or {t["name"]: t["scene"] for t in ts} != COHORT:
        raise ValueError("Unexpected extra cohort")
    focus = {}
    for t in ts:
        x, y = t["x"], t["y"]
        if not (0 <= x <= 312 and panel.TOP <= y <= panel.BOTTOM - 124):
            raise ValueError(f"{t['name']}: box outside the common field")
        focus[t["name"]] = (t["title"], ENDPOINT_CAPTIONS.get(t["name"], t["focus"]), x, y)
    return ts, focus


def partition(path):
    with np.load(path) as z:
        seen, edge = (z[k].astype(bool) for k in ("seen", "edge"))
    if seen.shape != (320, 512) or edge.shape != seen.shape:
        raise ValueError(f"Wrong mask grid at {path}")
    # Same priority as trust7_freeze: edge first, then source coverage.
    masks = dict(all=np.ones_like(seen), visible=seen & ~edge, edge=edge, new=~seen & ~edge)
    masks = {k: v[score.VALID] for k, v in masks.items()}
    if any(not m.any() for m in masks.values()):
        raise ValueError(f"Empty evaluation region at {path}")
    return masks


def preflight(ts, methods):
    """Check every candidate across all six scenes before opening any reference."""
    with (EXTRA / "calibration.csv").open() as f:
        calibration = {r["name"]: r for r in csv.DictReader(f)}
    jobs = {}
    for t in ts:
        name, key = t["name"], t["scene"]
        row = calibration[name]
        pre = EXTRA / "preflight" / name
        folder = EXTRA / "hq25" / key
        post = folder / ("post" if "view" in methods else "geom")
        if row["scene"] != key or int(t["start"]) != 0:
            raise ValueError(f"{name}: source/scene mismatch")
        if row.get("source_sha") and digest(pre / "source.png") != row["source_sha"]:
            raise ValueError(f"{name}: source hash mismatch")
        if row.get("input_pose_sha") and digest(folder / "poses.npz") != row["input_pose_sha"]:
            raise ValueError(f"{name}: pose hash mismatch")
        valid = np.zeros((320, 512), bool)
        valid[score.VALID] = True
        with np.load(pre / "calibration.npz") as c:
            if not np.array_equal(c["valid"], valid):
                raise ValueError(f"{name}: expected 512 x 310 common field")
            if "K_common" in c and not np.allclose(c["K_common"][-1], t["K"]):
                raise ValueError(f"{name}: target intrinsics mismatch")
            if "target_c2w_scene_units" in c and not np.allclose(
                    np.linalg.inv(c["target_c2w_scene_units"][-1]), t["T"], atol=1e-5):
                raise ValueError(f"{name}: target pose mismatch")
        paths = {"flash": post / "render.png"}
        for method in methods:
            if method == "view":
                paths[method] = post / "raw.png"
            elif method != "flash":
                paths[method] = BASE / name / method / "final.png"
                vf = paths[method].with_name("valid.npy")
                if vf.exists():
                    support = np.load(vf)
                    if support.shape != valid.shape or not support[valid].all():
                        raise ValueError(f"{name}: {method} does not cover the common field")
        gate = post / "gate.npz"
        masks = partition(gate)
        frames = {m: score.uint8(score.rgb(path)) for m, path in paths.items()}
        info = dict(tag="high", name=name, scene=key, box_xyxy=panel.box(name),
                    policy=digest(gate), calibration=digest(pre / "calibration.npz"),
                    sha256={m: digest(p) for m, p in paths.items()})
        jobs[name] = (frames, masks, info)
    return jobs


def evaluate(methods):
    ts, focus = plans()
    out = EXTRA / "tables" / "_".join(methods)
    with ExitStack() as ctx:
        # All four imported modules share this dictionary. Restore it on exit.
        ctx.enter_context(patch.dict(panel.FOCUS, focus, clear=True))
        jobs = preflight(ts, methods)
        out.mkdir(parents=True, exist_ok=True)
        # The original runners require a frozen-record manifest. Keep this one
        # specific to the method subset; the initial trust7 files are untouched.
        stamp = dict(choices=digest(EXTRA / "choices.json"), calibration=digest(EXTRA / "calibration.csv"),
                     methods=methods, records=[j[2] for j in jobs.values()])
        (out / "frozen.json").write_text(json.dumps(stamp, indent=2) + "\n")
        hashes = json.loads((EXTRA / "refs/hashes.json").read_text())
        for name, (frames, _, info) in jobs.items():
            ref = EXTRA / "refs" / name / "GT.png"
            if digest(ref) != hashes[name]:
                raise ValueError(f"{name}: unverified target photograph")
            frames["gt"] = score.uint8(score.rgb(ref))
            info["gt_sha"] = hashes[name]

        def load(t, record, requested):
            if record["scene"] != t["scene"] or requested != methods:
                raise ValueError("Unexpected scene or methods")
            return jobs[t["name"]]

        for module in (score, roi, viewer):
            ctx.enter_context(patch.multiple(module, BASE=EXTRA, dest=out,
                                             trials=lambda: iter(ts), load_scene=load))
        # The first viewer hard-codes its six navigation keys. Use the frozen
        # order here, including for numeric keys that browsers would re-sort.
        html = viewer.HTML.replace("['102','123','038','030','078','013']", json.dumps(list(focus)))
        html = html.replace("keys.includes('030')?'030':keys[0]", json.dumps(ts[0]["name"]))
        ctx.enter_context(patch.object(viewer, "HTML", html))
        score.evaluate(methods)
        roi.audit(methods)
        viewer.run(methods)
        manifest = out / "manifest.json"
        record = json.loads(manifest.read_text())
        record["code"].update({f: digest(Path(__file__).with_name(f)) for f in
                               ("choice_extra_eval.py", "choice_roi.py", "choice_viewer.py")})
        record["frozen"] = digest(out / "frozen.json")
        manifest.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=score.METHODS, default=list(score.METHODS))
    args = parser.parse_args()
    if len(args.methods) < 2 or len(set(args.methods)) != len(args.methods):
        parser.error("Select at least two distinct methods for paired comparisons")
    evaluate(args.methods)
