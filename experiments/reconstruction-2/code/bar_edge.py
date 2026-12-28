"""Ablate motion compensation and the Gaussian footprint on one development track.
No target photographs enter this program. Inputs are the old run's frozen caches.
"""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from extend_fit import validate
from facade_data import paths
from facade_fit import plan, target, blur
from facade_trace import aligned
from structure_fit import image, save, rgb, decode, residual, render, settings, start, report

N = 4
VARIANTS = ("BarNative1", "BarWarp1", "BarNarrow1")
W, H = 512, 320


def relative(a, ref, i, z):
    # A fronto-parallel local patch in the final generated camera, z in scene units.
    K, T = a["K"], a["T"]
    R = T[i, :3, :3] @ T[ref, :3, :3].T
    t = T[i, :3, 3] - R @ T[ref, :3, 3]
    R = R.astype(float)
    R[:, 2] += t / z
    shift = np.array([[1., 0, .5], [0, 1., .5], [0, 0, 1.]])
    return np.linalg.inv(shift) @ K[i] @ R @ np.linalg.inv(K[ref]) @ shift


def warp(im, mat):
    return cv2.warpPerspective(im, mat, (W, H), flags=cv2.INTER_LINEAR)


def gradient(im):
    return cv2.Sobel(blur(im.mean(2), 1.), cv2.CV_32F, 1, 0, scale=.125)


def estimate(a, gen, frames, m, z0):
    # Match signed edges with the preceding five generated frames. No optical
    # flow enters the scoring function: test actual camera motion for each depth.
    ref = gen[-1]
    dy = gradient(frames[ref])
    y, x = np.where((m > .22) & (abs(dy) > .018))
    if len(y) < 30:
        raise ValueError("Too few persistent edges in generated frames")
    xy = np.stack([x, y, np.ones(len(x))])
    v = dy[y, x]
    grid = np.geomspace(.45, 2.2, 33) * z0
    rows = []
    grads = {i: gradient(frames[i]) for i in gen[-6:-1]}
    for z in grid:
        scores = []
        for i, dx in grads.items():
            q = relative(a, ref, i, z) @ xy
            uv = (q[:2] / np.maximum(q[2:], 1.e-5)).T.astype("f")[:, None, :]
            g = cv2.remap(dx, uv, None, cv2.INTER_LINEAR).ravel()
            scores.append(float(2 * np.dot(v, g) / (v @ v + g @ g + 1.e-8)))
        rows.append((float(z), float(np.median(scores)), *scores))
    z, score, *_ = max(rows, key=lambda row: row[1] - .03*abs(np.log(row[0]/z0)))
    return (z if score > .12 else z0), rows


def prepare(b, d, a, gen, native):
    last = gen[-1]
    masks = {i: np.load(d/f"{i:02}.npz")["new"] for i in gen[1:]}
    base = {i: target(b, d, i, "Trace") for i in gen[1:]}
    frames = {i: target(b, d, i, "Ponly") for i in gen[1:]}
    guide = frames[last]
    keep = aligned(b, last, guide, masks[last])[..., 0] * masks[last]
    keep = np.minimum(1., 1.45 * keep)
    with np.load(d/"Trace/placed.npz") as placed:
        y, x, z = (placed[k] for k in ["y", "x", "z"])
    assert masks[last][y, x].all()
    active = keep[y, x] > .25
    if active.sum() < 50:
        raise ValueError("No supported new Gaussians")
    z0 = float(np.median(z[active]))
    plane, sweep = estimate(a, gen, frames, keep, z0)

    # Project a single, sharp, locally colour-corrected patch. Do not blend
    # competing edges at the same surface. Only its disoccluded interior is used.
    diff = guide - base[last]
    patch = np.clip(guide - .60 * blur(diff, 12), 0, 1)
    weights, targets = {}, {}
    for i in gen[1:]:
        M = relative(a, last, i, plane)
        w = warp(keep, M) * masks[i]
        patch_i = warp(patch * keep[..., None], M) / np.maximum(w[..., None], 1.e-5)
        if native and i != last:
            # Identical masks and initial Gaussians, changing only the target pixels.
            patch_i = np.clip(frames[i]-.60*blur(frames[i]-base[i],12),0,1)
        targets[i] = (base[i] + w[..., None]*(patch_i-base[i])).clip(0, 1)
        weights[i] = w
    return targets, weights, (y, x, z), plane, sweep, base[last]


def insert(pc, b, a, last, setup, narrow, dest):
    targets, weights, (y, x, z), plane, sweep, base = setup
    K, T = a["K"][last], a["T"][last]
    rays = np.stack([x+.5, y+.5, np.ones(len(y))], 1) @ np.linalg.inv(K).T
    w = weights[last][y, x]
    trial = (rays*plane - T[:3, 3]) @ T[:3, :3]
    q = trial @ a["K"][0].T
    u, v = (q[:, :2] / np.maximum(q[:, 2:], .001)).T
    off = (u < -2) | (u > W+2) | (v < -2) | (v > H+2)
    depth0 = np.load(b/"depth_layers.npy")[0]
    occ = trial[:, 2] > 1.05*depth0[np.floor(v).astype(int).clip(0,H-1),
                                       np.floor(u).astype(int).clip(0,W-1)]
    move = (w > .15) & (off | occ) & (trial[:, 2] > .08)
    final_z = np.where(move, plane, z)
    xyz = (rays*final_z[:, None] - T[:3, 3]) @ T[:3, :3]
    check = (xyz @ T[:3, :3].T + T[:3, 3]) @ K.T
    assert np.max(abs(check[:, :2]/check[:, 2:] - np.stack([x+.5, y+.5], 1))) < .002
    delta = base - rgb(b/"A"/f"{last:02}.png")
    detail = blur(np.abs(delta-blur(delta,4)).mean(2), 2)
    alpha = .075 + .25*np.minimum(1., detail[y, x]/.035)
    # All arms use identical opacity, point counts, positions and colours.
    alpha = alpha + (.78-alpha)*w
    footprint = .68 - (.27*w if narrow else 0.)
    size = footprint*final_z/np.sqrt(K[0,0]*K[1,1])
    n = len(x)
    extra = dict(xyz=xyz, opacity=alpha[:,None], scaling=np.repeat(size[:,None],3,axis=1),
                 rotation=np.tile([1.,0.,0.,0.],(n,1)),
                 features_dc=((targets[last][y,x]-.5)/.28209479177387814)[:,None,:],
                 features_rest=np.zeros((n,3,3)))
    for key, val in pc.items():
        pc[key] = torch.cat([val, torch.as_tensor(extra[key],device=val.device,dtype=val.dtype)])
    np.savez_compressed(dest/"placement.npz", x=x,y=y,z=final_z,weight=w,moved=move)
    np.savetxt(dest/"depth_scan.csv",sweep,delimiter=",",comments="",
               header="depth,median,prev5,prev4,prev3,prev2,prev1")
    return n, int(move.sum())


def fit(group):
    k,b,d,a,gen,held = paths(N)
    assert group in VARIANTS and k=="8b760ac05c93a6bb" and held==[29,31,35]
    assert gen[-1]==36 and not set(gen).intersection(held)
    validate(b,a,gen)
    seq = plan(N)
    with (d/"Trace/trace.csv").open() as f:
        assert [int(r["frame"]) for r in csv.DictReader(f)]==seq
    dest=d/group
    dest.mkdir(exist_ok=True)
    sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if (dest/"stats.json").exists():
        assert json.loads((dest/"stats.json").read_text())["sha"]==sha
        return
    torch.cuda.empty_cache()
    t=start(group,12000)
    setup=prepare(b,d,a,gen,group==VARIANTS[0])
    pc=torch.load(b/"layers.pt",map_location="cuda",weights_only=True)
    count=len(pc["xyz"])
    added,moved=insert(pc,b,a,gen[-1],setup,group==VARIANTS[2],dest)
    K,T=a["K"],a["T"]
    xyz=pc["xyz"].clone()
    pc["opacity"]=torch.logit(pc["opacity"],eps=1.e-6)
    pc["scaling"]=pc["scaling"].clamp_min(1.e-8).log()
    opt=torch.optim.Adam([dict(params=[val.requires_grad_(True)],lr=settings["lr"][key])
                          for key,val in pc.items()],eps=1.e-8)
    src=image(b/"source.png")
    ys={i:torch.as_tensor(x,dtype=torch.float32,device="cuda").permute(2,0,1)
        for i,x in setup[0].items()}
    ws={i:torch.as_tensor(x,dtype=torch.float32,device="cuda") for i,x in setup[1].items()}
    with torch.no_grad():
        save(ys[gen[-1]],dest/"target.png")
        save(render(decode(pc),K[gen[-1]],T[gen[-1]]),dest/"initial.png")
        np.savez_compressed(dest/"support.npz", **{str(i):v for i,v in setup[1].items()})
    with (dest/"trace.csv").open("w") as fd:
        print("step,frame,source,aux",file=fd)
        for step,i in enumerate(seq,1):
            opt.zero_grad(set_to_none=True)
            model=decode(pc)
            src_loss=residual(render(model,K[0],T[0]),src).mean()
            pred=render(model,K[i],T[i])
            weight=1+12*ws[i]
            aux=(weight*residual(pred,ys[i])).sum()/weight.sum()
            loss=src_loss+.5*aux
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            with torch.no_grad():
                pc["xyz"][:count].lerp_(xyz[:count],.07)
            print(step,i,src_loss.item(),aux.item(),sep=",",file=fd)
    with torch.no_grad():
        model=decode(pc)
        assert all(torch.isfinite(x).all() for x in model.values())
        torch.save({key:x.cpu() for key,x in model.items()},dest/"final.pt")
        for i in gen+held:
            save(render(model,K[i],T[i]),dest/f"{i:02}.png")
    report(t,dest/"stats.json",scene=k,group=group,sha=sha,steps=len(seq),added=added,
           moved=moved,depth=setup[3],seed=123)


if __name__=="__main__":
    for group in VARIANTS:
        fit(group)
