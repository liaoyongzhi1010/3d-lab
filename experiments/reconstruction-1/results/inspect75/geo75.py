"""Make view-to-view token projections from F's unnormalized TGS field.

No generated image, GT, class, annotation, seed or activation is used.
Run from the workspace with python3 -B inspect75/geo75.py --reference H05 H19
"""
from pathlib import Path
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("CH3_PROJECT", HERE.parent))
ROOT = Path(os.environ.get("THESIS3", Path.home() / "thesis/第三章"))
sys.path.insert(0, str(PROJECT))
from inspect69.oracle import cameras, encode, grid, read, sha
from inspect70.splat import render

SOURCE = np.array([[0,1,0,0], [0,0,-1,0], [-1,0,0,2], [0,0,0,1]], np.float32)
OUTPUT = HERE / "geo"


def fields(oid):
    """Replay F geometry, camera intrinsics, and the exact reference-image crop."""
    base = PROJECT / "inspect69/archive/inspect65/bases" / oid
    rec = read(PROJECT / "inspect57/gen" / oid / "record.json")
    field = next(ROOT.glob(f"07-*/raw/{oid}/gs_raw.npz"), None)
    if field is None:
        field = next(ROOT.glob(f"02-*/geometry/{oid}/gs_raw.npz"))
    diag = read(base / "diagnosis.json")
    assert sha(field) == rec["gs"] and sha(base / "input.png") == rec["input"]
    assert sha(base / "raw.png") == diag["depth"] and sha(base / "reference.png") == diag["reference"]
    E,K = cameras()
    E = np.concatenate([E, SOURCE[None]])
    K = np.concatenate([K, K[:1]])
    z, alpha = render(field, E, K)
    encoded,_ = encode(z[:6], z[:6] > 0)
    expected = np.asarray(Image.open(base / "raw.png").convert("RGBA"))
    assert np.array_equal(grid(encoded)[...,3], expected[...,3])
    err = float(np.abs(grid(encoded).astype(np.float32)[...,0]-expected[...,0]).mean())
    assert err < .1
    src, ref = [Image.open(base / x).convert("RGBA") for x in ("input.png","reference.png")]
    assert src.size == (640,640) and ref.width == ref.height
    # Crop and pad change the reference origin, not its foreground pixels.
    assert np.array_equal(np.asarray(src.crop(src.getbbox())),np.asarray(ref.crop(ref.getbbox())))
    offset = np.subtract(ref.getbbox()[:2], src.getbbox()[:2])
    src_mask = np.asarray(src.getchannel("A")).reshape(320,2,320,2).mean((1,3)) > 127.5
    rendered = z[-1] > 0
    iou = np.logical_and(src_mask,rendered).sum() / np.logical_or(src_mask,rendered).sum()
    src_mask_ref = np.asarray(ref.getchannel("A")) > 127
    sy,sx = np.where(src_mask_ref)
    ry,rx = np.where(np.asarray(src.getchannel("A")) > 127)
    assert np.array_equal(rx + offset[0], sx) and np.array_equal(ry + offset[1], sy)
    meta = dict(id=oid, field=rec["gs"], depth=diag["depth"], reference=diag["reference"],
                input=rec["input"], source_iou=float(iou), reference_offset=offset.tolist(),
                reference_side=ref.width, foreground_identical=True, replay_depth_mae8=err)
    # Source-only visibility needs BOTH TGS coverage and input foreground.
    alpha[-1] *= src_mask
    return z,alpha,E.astype(float),K.astype(float),offset,ref.width,meta


def correspondences(data, r, reference=True):
    """Build token-center correspondences. View major, row major within a view."""
    z,alpha,E,K,offset,side,meta = data
    nref = r * 512 // 320
    assert nref * 320 == r * 512 and 320 % r == 0
    cams = 7 if reference else 6
    span = 320/r
    # First probe is the center. Require agreement from adjacent sub-token rays.
    offsets = np.array([(0,0)] + [(a,b) for b in (-1,0,1) for a in (-1,0,1) if a or b])
    ij = np.indices((r,r))[::-1].reshape(2,-1).T
    uv = (ij[:,None] + .5 + offsets[None]*.25) * span
    xi, yi = np.moveaxis(uv.astype(int),2,0)
    xy = np.full((6, r*r, cams, 2), -100., np.float32)
    state = np.zeros((6, r*r, cams), np.int8)
    for t in range(6):
        depth = z[t,yi,xi]
        stable = (alpha[t,yi,xi] > .7) & (np.abs(depth - depth[:,:1]) <= .05 * depth[:,:1])
        valid = stable[:,0] & (stable.sum(1) >= 5)
        if not valid.any():
            continue
        q = uv[valid]
        rays = (q - K[t,:2,2]) / K[t,0,0]
        points = np.concatenate([rays, np.ones_like(rays[:,:,:1])],2) * depth[valid,:,None]
        xyz = (points - E[t,:3,3]) @ E[t,:3,:3]
        for s in range(cams):
            if s == t:
                xy[t,valid,s] = ij[valid]
                state[t,valid,s] = 1
                continue
            p = xyz @ E[s,:3,:3].T + E[s,:3,3]
            pz = p[...,2]
            proj = K[s,:2,2] + K[s,0,0] * p[...,:2] / np.maximum(1.e-6,pz[...,None])
            # Project into the actual Zero123++ reference pixel frame only after
            # testing geometric visibility in TGS's native 320x320 camera frame.
            token = proj / span - .5 if s < 6 else (2*proj + offset) * (nref/side) - .5
            xy[t,valid,s] = token[:,0]
            n = r if s < 6 else nref
            outside = ((token < -.5) | (token >= n-.5)).any(2) | (pz <= 0)
            inside = ((proj >= 0) & (proj < 320)).all(2) & ~outside
            sx,sy = np.moveaxis(np.clip(proj,0,319).astype(int),2,0)
            zs = z[s,sy,sx]
            supported = inside & (alpha[s,sy,sx] > .7) & stable[valid]
            delta = pz - zs
            # Reprojection to the originating camera must return to the query.
            from_s = (p * (zs / np.maximum(pz,1.e-6))[...,None] - E[s,:3,3]) @ E[s,:3,:3]
            back = from_s @ E[t,:3,:3].T + E[t,:3,3]
            roundtrip = K[t,:2,2] + K[t,0,0] * back[...,:2] / np.maximum(1.e-6,back[...,2:])
            dist = np.linalg.norm(roundtrip - q, axis=2)
            mutual = supported & (np.abs(delta) <= .015*pz) & (dist <= 4.)
            blocked = supported & (delta > .04*pz)
            v = np.zeros(len(q), np.int8)
            v[mutual[:,0] & (mutual.sum(1) >= 5)] = 1
            v[blocked[:,0] & (blocked.sum(1) >= 6)] = -1
            v[outside[:,0] & ((outside & stable[valid]).sum(1) >= 6)] = -2
            state[t,valid,s] = v
    xy = xy.reshape(6*r*r,cams,2)
    state = state.reshape(6*r*r,cams)
    own = np.arange(len(state)) // (r*r)
    self_valid = state[np.arange(len(state)),own] == 1
    assert np.all(state[~self_valid] == 0) and np.isfinite(xy).all()
    assert np.array_equal(xy[np.arange(len(state)),own][self_valid], np.tile(ij,(6,1))[self_valid])
    for j in range(cams):
        visible = xy[state[:,j]==1,j]
        assert ((visible>=-.5) & (visible < (r if j<6 else nref)-.5)).all()
    return xy,state,self_valid


def generate(oid, reference):
    data = fields(oid)
    meta = data[-1]
    meta.update(source_enabled=reference)
    for r in (20,40):
        xy,state,fg = correspondences(data,r,reference)
        own = np.arange(len(state))//(r*r)
        nonself = (np.arange(6) != own[:,None]) & fg[:,None]
        counts = {name:int((state[:,:6][nonself]==value).sum()) for value,name in
                  [(1,"visible"),(-1,"occluded"),(-2,"outside"),(0,"unknown")]}
        assert sum(counts.values()) == 5*fg.sum()
        counts["query_count"] = int(fg.sum())
        counts["any_neighbor"] = int(np.any((state[:,:6]==1)&nonself,axis=1).sum())
        if reference:
            counts["reference_visible"] = int((state[:,6]==1).sum())
            counts["reference_occluded"] = int((state[:,6]==-1).sum())
        meta[str(r)] = counts
        path = OUTPUT / f"{oid}-{r}.npz"
        np.savez_compressed(path,xy=xy,state=state,fg=fg,
                            ref_size=np.int32(r*512//320 if reference else 0))
    print(oid, round(meta["source_iou"],3), meta["20"], flush=True)
    (OUTPUT / f"{oid}.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="also map to the 512-square reference")
    parser.add_argument("ids",nargs="*")
    args=parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    for key in args.ids or [row["id"] for row in read(PROJECT/"inspect72/plan.json")]:
        generate(key,args.reference)
