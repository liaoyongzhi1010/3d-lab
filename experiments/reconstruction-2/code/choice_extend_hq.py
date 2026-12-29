"""Extra development scenes. Run via choice_extend_hq.sh (one worker per stage).

Reuse the original HQ25 trajectory, renderer, sampler and centre crop. The
existing detail20 caches are inputs only. No target RGB is decoded here.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

import hq25_render as hq


ROOT = Path(os.environ["R"]).resolve()
OLD = ROOT / "results/detail20"
EXTRA = ROOT / "results/choice8/extra"
OUT = EXTRA / "hq25"


def cache(r):
    n = r["n"]
    return OLD / ("new" if n < 100 else "shelves" if n < 200 else "books") / r["scene"]


def selected(numbers):
    rows = json.loads((EXTRA / "choices.json").read_text())
    by_id = {r["n"]: r for r in rows}
    scenes = {r["scene"] for r in rows}
    if not rows or len(rows) != len(by_id) or len(rows) != len(scenes):
        raise ValueError("Need unique scene IDs and numbers in extra/choices.json")
    if scenes.intersection(r["scene"] for r in hq.rows):
        raise ValueError("Extra cohort overlaps the original six scenes")
    if len(numbers) != len(set(numbers)):
        raise ValueError("Repeated scene number")
    return [by_id[n] for n in numbers] if numbers else rows


def check(r):
    k, n = r["scene"], r["n"]
    if not re.fullmatch(r"[0-9a-f]{16}", k) or r["start"] != 0:
        raise ValueError(f"{n}: HQ25 requires a frame-zero RE10K scene")
    b, wide, dest = cache(r), OLD / "init" / k, OUT / k
    if dest.resolve() != dest or any(p.is_symlink() for p in dest.rglob("*")):
        raise ValueError(f"{dest}: output must not use symlinks")
    required = [ROOT / "data" / f"test{int(r['shard'])}.torch", OLD / k / "W.png",
                wide / "wide.pt", wide / "wide_depth.npy", wide / "wide.png",
                b / "source.png", b / "init/poses.npz", b / "init/depth_layers.npy"]
    for p in required:
        if not p.is_file() or not p.stat().st_size:
            raise FileNotFoundError(p)
    src = np.asarray(Image.open(b / "source.png").convert("RGB"))
    assert src.shape == (320, 512, 3)
    assert np.array_equal(src, np.asarray(Image.open(wide / "wide.png"))[:, 28:-28])
    with np.load(b / "init/poses.npz") as a:
        j = r.get("frame", 1)
        assert np.allclose(a["T"][0], np.eye(4), atol=1e-6)
        assert np.allclose(a["T"][j], r["T"]) and np.allclose(a["K"][j], r["K"]), n
        if "timestamp" in r:
            assert int(a["timestamps"][j]) == r["timestamp"], n
        K0 = a["K"][0]
    if (dest / "condition.json").exists():
        meta = json.loads((dest / "condition.json").read_text())
        assert meta["scene"] == k and meta["n"] == n and meta["seed"] == 123
        assert meta["pose_sha"] == hq.digest(dest / "poses.npz")
        with np.load(dest / "poses.npz") as a:
            assert np.allclose(a["center"][0], K0)
            assert np.allclose(a["center"][24], r["K"]) and np.allclose(a["T"][24], r["T"])


def render(r):
    k, b = r["scene"], cache(r)
    # HQ25 expects two files under sweep/. Mirror only the required read paths
    # temporarily, retaining the original checks on the source and W endpoint.
    with TemporaryDirectory(dir=EXTRA, prefix=".hq25-input-") as temp:
        prev = Path(temp)
        sweep = prev / k / "sweep"
        sweep.mkdir(parents=True)
        (sweep / "poses.npz").symlink_to(b / "init/poses.npz")
        (sweep / "source.png").symlink_to(b / "source.png")
        (prev / k / "W.png").symlink_to(OLD / k / "W.png")
        (prev / "init").symlink_to(OLD / "init", target_is_directory=True)
        with patch.object(hq, "prev", prev):
            hq.prepare(r)


def post(r):
    # width_masks.project only needs gate. Avoid importing training modules
    # which create unrelated reports directories as a side effect.
    isolated = SimpleNamespace(root=ROOT, out=OUT / r["scene"], f=None, idx=None)
    with patch.dict(sys.modules, {"width_source": isolated}):
        import hq25_post
        hq25_post.paths = lambda n, test: (r["scene"], cache(r) / "init")
        hq25_post.run(r)


def main():
    if not __debug__:
        raise RuntimeError("HQ25 integrity checks require Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "render", "video", "post"])
    parser.add_argument("numbers", type=int, nargs="*")
    args = parser.parse_args()
    rows = selected(args.numbers)
    for r in rows:
        check(r)
    if args.stage == "check":
        print(" ".join(str(r["n"]) for r in rows))
        return
    if len(rows) != 1:
        parser.error("Use choice_extend_hq.sh to run multiple scenes")
    r = rows[0]
    hq.base = OUT  # video and post import this binding on first use
    if args.stage == "render":
        render(r)
    elif args.stage == "video":
        import hq25_video
        hq25_video.run(r)
    else:
        post(r)


if __name__ == "__main__":
    main()
