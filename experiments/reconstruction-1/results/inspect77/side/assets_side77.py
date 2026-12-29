"""Paired +90-degree yaw sensitivity check. CPU only, no asset downloads.

From inspect77/side: source ../env.sh && "$P" -B assets_side77.py
Only the six frozen transfer models and their identity records are reused.
No predictions or scores enter the rendering or the choice of input angle.
"""
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"transfer"
sys.path.insert(0, str(HERE.parent))
import gt77 as gt
from gt77 import sha, save, match

PARENT = "8910b63fa9b2f0bd2c9db6fa6ea3f1f9d2fa34c8a123bfc399691ba3c7748d5b"
OFFSET = 90
TRAIN = gt.TRAIN
NOVEL = gt.ANGLES
# World-to-camera extrinsics compose on the right with Rz(-90).
R = np.array([[0,1,0,0],[-1,0,0,0],[0,0,1,0],[0,0,0,1]], dtype="f")


def world(angles):
    return [((a+OFFSET)%360,h) for a,h in angles]


def record(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False)+"\n"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(payload):
            raise ValueError(f"Existing metadata disagrees: {path}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(payload)
    tmp.replace(path)


def grid(tiles):
    return np.vstack([np.hstack(tiles[t:t+2]) for t in (0,2,4)])


def render_checked(render, angles, size):
    # Compare direct world azimuth against the independently rotated relative camera.
    direct = gt.camera(world(angles), size)
    for (e,k,n),(e0,k0,n0) in zip(direct, gt.camera(angles, size)):
        indirect = e0 @ R
        np.testing.assert_allclose(e, indirect, atol=1.e-6, rtol=0)
        match("intrinsics", k, k0)
        rgb, mask = render(e,k,n)
        rgb2, mask2 = render(indirect,k0,n0)
        match("rotated mask", mask, mask2)
        match("rotated RGB", rgb, rgb2)
        if not mask.any() or mask[[0,-1]].any() or mask[:,[0,-1]].any():
            raise ValueError("Empty or clipped region")
        yield rgb,mask


def prepare(case):
    i,name = case["id"],case["object_id"]
    original = json.loads((OLD/"bases"/i/"source.json").read_text())
    if original["selection"] != PARENT or original["object_id"] != name:
        raise ValueError(f"Unexpected object or selection for {i}")
    for file,digest in original["files"].items():
        if sha(OLD/"datasets/gso"/name/file) != digest:
            raise ValueError(f"Asset changed: {name}/{file}")
    gt.GSO[i] = name
    render,asset = gt.renderer(i)
    b,d = HERE/"bases"/i, HERE/"gt"/i
    b.mkdir(parents=True,exist_ok=True)
    d.mkdir(parents=True,exist_ok=True)
    rgb,mask = next(render_checked(render, [(0,0)],640))
    image = np.zeros((640,640,4), dtype=np.uint8)
    image[mask,:3] = rgb[mask]
    image[mask,3] = 255
    source_hash = save(image,b/"input.png")
    im = Image.fromarray(image)
    fg = im.crop(im.getchannel("A").point(lambda p: 255 if p > 127 else 0).getbbox())
    size = round(max(fg.size)/.65)
    ref = Image.new("RGBA",(size,size))
    ref.paste(fg, ((size-fg.width)//2,(size-fg.height)//2))
    ref_hash = save(np.asarray(ref), b/"reference.png")
    views,masks = zip(*render_checked(render,TRAIN,320))
    gt_hash = save(grid(views),b/"GT.png")
    mask_hash = save(grid(masks).astype("uint8")*255,b/"gt-mask.png")
    novel,alpha = zip(*render_checked(render,NOVEL,320))
    common = dict(id=i, camera_az_el=[OFFSET,0], input=source_hash, gt=gt_hash,
                  gt_mask=mask_hash, background=127, script=sha(__file__),
                  camera_frame="angles relative to input, world_angles in GSO coordinates")
    record(d/"meta.json",dict(**common, asset=asset, angles=NOVEL, world_angles=world(NOVEL),
        radius=2., fov=47.1, size=320, source_verified=True, verified_standard_views=6,
        verified_novel_views=6, check="direct azimuth vs relative extrinsics @ Rz(-90)",
        pixels=[int(m.sum()) for m in alpha], rgb=save(np.hstack(novel),d/"novel.png"),
        mask=save(np.hstack(alpha).astype("uint8")*255,d/"mask.png"), helper=sha(gt.__file__)))
    record(b/"source.json",dict(**common, object_id=name, focus=case["focus"],
        revision=original["revision"],dataset=original["dataset"],license=original["license"],
        files=original["files"], split="side77", selection=sha(HERE/"selection.json"),
        reference=ref_hash, angles=TRAIN, world_angles=world(TRAIN), foreground=.65,
        novel_meta=sha(d/"meta.json")))
    print("READY",i,name,flush=True)


def main():
    if sha(OLD/"selection.json") != PARENT:
        raise ValueError("Frozen split changed")
    meta = json.loads((OLD/"selection.json").read_text())
    if [r["id"] for r in meta["cases"]] != [f"Q{i:02d}" for i in range(1,7)]:
        raise ValueError("Missing or reordered subject")
    if len(set(world([(0,0)]+TRAIN+NOVEL))) != 13:
        raise ValueError("Duplicate camera in this condition")
    meta.update(parent_selection=PARENT, camera_az_el=[OFFSET,0],
                policy="Post-hoc paired input yaw sensitivity check. All six subjects, +90 degrees throughout.")
    record(HERE/"selection.json",meta)
    gt.LAB = OLD  # gt.renderer only reads the OBJ and texture from the frozen cache.
    for case in meta["cases"]:
        prepare(case)
    print("ALL_READY",sha(HERE/"selection.json"),flush=True)


if __name__ == "__main__":
    main()
