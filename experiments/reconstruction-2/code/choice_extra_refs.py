"""Extract the six locked RE10K endpoints on CPU after the requested generators finish.

From $R after env.sh: python code/ch4/code/choice_extra_refs.py --methods flash view genrec
Only the offline evaluator consumes extra/refs. Do not import this in a generator.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import pickle
from tempfile import NamedTemporaryFile
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from PIL import Image

import prepare as p
from choice_extra_lock import bucket, cases, d, out, sha


def read(path):
    return json.loads(path.read_text())


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def check_outputs(r, methods):
    """Verify the six-scene batch before any target JPEG is opened."""
    name, key = f"{r['n']:03d}", r["scene"]
    hq = out / "hq25" / key
    condition = read(hq / "condition.json")
    assert condition["scene"] == key and condition["n"] == r["n"]
    assert condition["source_sha"] == sha(hq / "source.png")
    assert condition["pose_sha"] == sha(hq / "poses.npz")
    with np.load(hq / "poses.npz") as a:
        same(a["T"][0], np.eye(4))
        same(a["T"][24], r["T"])
        same(a["center"][24], r["K"])
    post = hq / ("post" if "view" in methods else "geom")
    files = {"flash": sha(post / "render.png"), "gate": sha(post / "gate.npz")}
    if "view" in methods:
        complete = read(hq / "video/complete.json")
        ready = read(hq / "post/ready.json")
        assert complete["k"] == ready["scene"] == key and complete["frames"] == 25
        assert complete["pose"] == condition["pose_sha"] and complete["sha"] == ready["video"]
        files["view"] = sha(hq / "post/raw.png")
    for model in ("genrec", "gen3c"):
        if model not in methods:
            continue
        folder = out.parent / name / model
        files[model] = sha(folder / "final.png")
        if model == "genrec":
            meta = read(folder / "complete.json")
            assert meta["scene"] == key and meta["output"] == files[model]
            assert meta["input_pose_sha"] == condition["pose_sha"]
            assert meta["source_sha"] == sha(out / "preflight" / name / "source.png")
            with np.load(folder / "poses.npz") as c:
                same(c["T"][-1], r["T"])
                same(c["K_common"][-1], r["K"])
        else:
            meta = read(folder / "config.json")
            assert meta["scene"] == key and meta["status"] == "complete"
            assert meta["final_sha"] == files[model] and meta["pose_sha"] == condition["pose_sha"]
            assert meta["source_sha"] == condition["source_sha"]
            with np.load(folder / "cameras.npz") as c:
                same(c["T_scene"][-1], r["T"])
    return dict(name=name, scene=key, pose_sha=condition["pose_sha"], outputs=files)


def check_pair(r, selection, meta, seen_urls):
    # frame=1 is an index into the compact pose cache. target is the actual
    # frame number in the original video, often many frames after the source.
    key, j, i = r["scene"], r["frame"], r["target"]
    assert r["start"] == 0 and j == 1 and i > j and selection["scene"] == key
    cache = d / bucket(r["n"]) / key
    entries = torch.load(p.data / f"test{r['shard']}.torch", weights_only=True, map_location="cpu")
    e, = (item for item in entries if item["key"] == key)
    del entries
    assert e["url"] not in seen_urls
    seen_urls.add(e["url"])
    pair = [0, i]
    stamps = e["timestamps"][pair].numpy()
    assert int(stamps[1]) == r["timestamp"] and stamps[0] < stamps[1]
    np.testing.assert_array_equal(stamps, np.asarray(meta["timestamps"])[pair])
    with patch.object(p, "ids", range(i + 1)):
        E, T, K = p.camera(meta)
    same(e["cameras"][pair, 6:].numpy().reshape(2, 3, 4), E[pair, :3])
    same(e["cameras"][pair, :4].numpy(), meta["intrinsics"][pair, :4])
    with np.load(cache / "init/poses.npz") as a:
        np.testing.assert_array_equal(a["timestamps"][[0, j]], stamps)
        same(a["crop"], p.A)
        scale = float(a["scale"])
        assert np.isfinite(scale) and scale > 0
        T[:, :3, 3] *= scale
        same(a["T"][[0, j]], T[pair])
        same(a["K"][[0, j]], K[pair])
    same(T[i], r["T"])
    same(K[i], r["K"])
    hq = out / "hq25" / key
    with np.load(hq / "poses.npz") as a:
        same(a["center"][[0, 24]], K[pair])
        same(a["T"][[0, 24]], T[pair])
    assert sha(cache / "source.png") == selection["source_sha"]
    np.testing.assert_array_equal(np.asarray(p.frame(e, 0)), np.asarray(Image.open(cache / "source.png")))
    first = Image.open(io.BytesIO(e["images"][0].numpy().tobytes())).convert("RGB")
    high = first.resize((1024, 576), Image.Resampling.LANCZOS)
    np.testing.assert_array_equal(np.asarray(high), np.asarray(Image.open(hq / "source.png")))
    return e["images"][i].clone()


def publish(path, content):
    """Atomic create, with identical re-runs allowed and no file replacement."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent) as f:
        f.write(content)
        f.flush()
        try:
            os.link(f.name, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"Conflicting offline reference at {path}")


def extract(methods):
    if not __debug__:
        raise RuntimeError("Run without -O to retain the camera and identity checks")
    rows = read(out / "choices.json")
    assert [r["n"] for r in rows] == [c[0] for c in cases] and len(rows) == 6
    with (out / "selection.csv").open() as f:
        selected = {r["name"]: r for r in csv.DictReader(f)}
    records = [check_outputs(r, methods) for r in rows]
    with gzip.open(p.data / "test.pickle.gz", "rb") as f:
        metadata = pickle.load(f)
    seen = set()
    pending = [check_pair(r, selected[a["name"]], metadata[r["scene"]], seen)
               for r, a in zip(rows, records)]
    # All source/camera checks succeeded. Decode only the six registered targets.
    refs = out / "refs"
    hashes = {}
    for r, record, jpeg in zip(rows, records, pending):
        i, name = r["target"], record["name"]
        gt = p.frame({"images": {i: jpeg}}, i)
        assert gt.size == (512, 320) and gt.mode == "RGB"
        buf = io.BytesIO()
        gt.save(buf, format="PNG")
        path = refs / name / "GT.png"
        publish(path, buf.getvalue())
        hashes[name] = sha(path)
        record.update(target=i, timestamp=r["timestamp"], source_sha=selected[name]["source_sha"],
                      raw_sha=hashlib.sha256(jpeg.numpy().tobytes()).hexdigest(), gt_sha=hashes[name])
        print(name, "verified", r["scene"], "frame", i, flush=True)
    proof = dict(choices_sha=sha(out / "choices.json"), methods=methods, records=records)
    publish(refs / ("provenance_" + "_".join(methods) + ".json"), json.dumps(proof, indent=2).encode())
    publish(refs / "hashes.json", json.dumps(hashes, indent=2).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=["flash", "view", "genrec", "gen3c"],
                        default=["flash", "view", "genrec"])
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods) or not set(args.methods) - {"flash"}:
        parser.error("Select a distinct set of methods including a generator")
    extract(args.methods)
