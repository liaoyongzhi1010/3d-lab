"""Evaluation only. Recover the archived source camera's Z by CPU ray casting.

Run on the lab machine from inspect72 after generating predictions:
    source ./env.sh
    CUDA_VISIBLE_DEVICES="" nice -n 19 "$P" -B source_eval.py --gso

There is no model call and no link to generation. An object is exported only
after an exact RGBA check at the native resolution and a depth/mask sanity
check at 320. Do not use these depths for fitting, inference or case selection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
SOURCE_E = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [-1, 0, 0, 2],
                     [0, 0, 0, 1]], dtype=np.float32)


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def choose(*paths):
    for p in paths:
        if p.is_file():
            return p
    raise FileNotFoundError("Missing " + " or ".join(map(str, paths)))


def load_input(report, cid):
    path = choose(report / "inspect65/bases" / cid / "input.png",
                  report / "inspect69/archive/inspect65/bases" / cid / "input.png")
    record = read(report / "inspect57/gen" / cid / "record.json")
    check(record["id"] == cid and hashlib.sha256(path.read_bytes()).hexdigest() == record["input"],
          f"{cid} input digest mismatch")
    with Image.open(path) as im:
        check(im.mode == "RGBA" and im.size == (640, 640), f"{cid} wrong source image")
        return np.array(im)


def verify(cid, rgba, truth, z640):
    check(rgba.shape == truth.shape and rgba.dtype == np.uint8, f"{cid} wrong image format")
    mismatch = (rgba != truth).any(axis=-1)
    check(not mismatch.any(), f"{cid} source pixel mismatch at {mismatch.sum()} RGBA pixels")
    check(np.isfinite(z640).all() and np.array_equal(z640 > 0, truth[..., 3] > 127),
          f"{cid} ray hits disagree with source foreground")


def intrinsic(n):
    f = n / (2 * np.tan(np.deg2rad(47.1) / 2))
    return np.array([[f, 0, n / 2], [0, f, n / 2], [0, 0, 1]], dtype=np.float32)


def hn_depth(cid, source):
    from ch42_shapes import SETS, specs, scene_of, cast
    shape = (SETS if cid[0] == "H" else specs)[int(cid[1:]) - 1]
    scene, colors = scene_of(shape)
    rgba, z640 = cast(scene, colors, SOURCE_E, intrinsic(640), 640)
    verify(cid, rgba, source, z640)
    rgba320, z = cast(scene, colors, SOURCE_E, intrinsic(320), 320)
    check(np.array_equal(z > 0, rgba320[..., 3] > 127), f"{cid} 320 mask mismatch")
    return z


def visible_depth(cid, source, idx):
    """Match visible31.shapes and track_objects.render without rewriting assets."""
    import open3d as o3
    from visible31 import shapes
    scene = o3.t.geometry.RaycastingScene(nthreads=2)
    colors = []
    for mesh, col, _ in shapes(idx):
        scene.add_triangles(o3.core.Tensor(np.asarray(mesh.vertices, "f")),
                            o3.core.Tensor(np.asarray(mesh.faces, "uint32")))
        colors.append(col)

    def cast(h):
        k = intrinsic(h)
        y, x = np.mgrid[:h, :h].astype("f") + .5
        q = np.stack([(x - h/2) / k[0, 0], (y - h/2) / k[1, 1],
                      np.ones_like(x)], -1) @ SOURCE_E[:3, :3]
        origin = -(SOURCE_E[:3, :3].T @ SOURCE_E[:3, 3])
        rays = np.concatenate([np.broadcast_to(origin, q.shape), q], -1)
        hits = scene.cast_rays(o3.core.Tensor(rays), nthreads=2)
        z = hits["t_hit"].numpy()
        keep = np.isfinite(z)
        obj = hits["geometry_ids"].numpy()[keep]
        normals = hits["primitive_normals"].numpy()[keep]
        shade = .72 + .28 * np.maximum(0, normals @ np.array([.5, -.4, .76]))
        rgb = np.full((h, h, 4), 127, np.uint8)
        rgb[:, :, 3] = 255 * keep
        rgb[keep, :3] = np.clip(np.array(colors)[obj] * shade[:, None], 0, 255)
        return rgb, np.where(keep, z, 0)

    rgba, z640 = cast(640)
    verify(cid, rgba, source, z640)
    rgba320, z = cast(320)
    check(np.array_equal(z > 0, rgba320[..., 3] > 127), f"{cid} 320 mask mismatch")
    return z


def gso_depth(cid, source, objdir):
    from render_gso import load_mesh, render
    data = load_mesh(objdir / "model.obj")
    with Image.open(objdir / "texture.png") as im:
        tex = np.array(im.convert("RGB"))
    z640, mask, uv, _, _ = render(data, SOURCE_E, intrinsic(640), 640)
    xy = np.rint(np.clip(uv, 0, 1) * (np.array(tex.shape[1::-1]) - 1)).astype(int)
    rgba = np.zeros_like(source)
    rgba[mask, :3] = tex[tex.shape[0] - 1 - xy[:, 1], xy[:, 0]]
    rgba[mask, 3] = 255
    verify(cid, rgba, source, z640)
    z, mask, _, _, _ = render(data, SOURCE_E, intrinsic(320), 320)
    check(np.array_equal(z > 0, mask), f"{cid} 320 mask mismatch")
    return z


def save(cid, depth):
    z = np.ascontiguousarray(depth, dtype=np.float32)
    check(z.shape == (320, 320) and np.isfinite(z).all() and z.min() == 0 and z.max() > 0,
          f"{cid} invalid optical depth")
    out = HERE / "source_truth" / f"{cid}.npz"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        with np.load(out, allow_pickle=False) as old:
            check(old.files == ["depth"] and np.array_equal(old["depth"], z),
                  f"{cid} different existing evaluation file, refusing to replace")
    else:
        with out.open("xb") as f:
            np.savez_compressed(f, depth=z)
    print(f"{cid}: exact 640 RGBA; {int((z>0).sum())} foreground rays at 320", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=HERE.parent)
    parser.add_argument("--lab", type=Path, default=Path(os.environ.get("LAB", "/home/3d-lab")))
    parser.add_argument("--gso", action="store_true", help="also render nine GSO meshes")
    parser.add_argument("--check-inputs", action="store_true", help="validate archived inputs only")
    parser.add_argument("--ids", nargs="+", help="restrict to these IDs")
    args = parser.parse_args()
    report, lab = args.report.resolve(), args.lab.resolve()
    os.environ["LAB"] = str(lab)
    sys.path[:0] = [str(report / "chapter47/code/upstream"), str(lab / "chapter3"),
                    str(report / "inspect66/bundle/实验/chapter47/code/upstream")]
    cases = read(choose(HERE / "plan.json", report / "inspect70/plan.json"))
    ids = {item["id"] for item in cases}
    check(len(ids) == len(cases) == 26, "Expected the 26 development objects")
    if args.ids:
        check(set(args.ids) <= ids, f"Unknown IDs {set(args.ids)-ids}")
    done, skipped, failures = [], [], {}
    for cid in sorted(ids if not args.ids else set(args.ids)):
        try:
            source = load_input(report, cid)
            record = read(report / "inspect57/gen" / cid / "truth.json")
            name = Path(record["source"])
            if args.check_inputs:
                print(cid, "verified input", name, flush=True)
            elif cid[0] in "HN":
                save(cid, hn_depth(cid, source))
            elif name.parent.parent.name == "depth35" and name.parent.name.startswith("W"):
                save(cid, visible_depth(cid, source, int(name.parent.name[1:])))
            elif args.gso and name.parts[:2] == ("datasets", "pilot-v1"):
                save(cid, gso_depth(cid, source, lab / "datasets/gso" / name.parent.name))
            else:
                skipped.append(cid)
                continue
            done.append(cid)
        except Exception as exc:
            failures[cid] = repr(exc)
            print(f"FAILED {cid} {exc!r}", file=sys.stderr, flush=True)
    print(f"checked={len(done)} skipped={skipped} failed={len(failures)}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
