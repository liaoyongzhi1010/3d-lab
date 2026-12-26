"""Rerun the cached kitchen trajectory with only the right disocclusion blacked out."""
import hashlib, json, shutil, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from kitchen20 import p, gen, d as base, key

version = "kitchen20-mask-v1"
out = p.root/"results"/version/key

def condition():
    import cv2
    t = time.monotonic()
    src = base/"source.png"
    inps = [src]+[base/"A"/f"{i:02}.png" for i in gen[1:]]
    meta = json.loads((base/"video/complete.json").read_text())
    assert meta["seed"]==p.cfg["seed"]
    assert hashlib.sha256(b"".join(f.read_bytes() for f in inps)).hexdigest()==meta["sha256_inputs"]
    if (out/"A.json").exists():
        return
    assert not (out/"video").exists()
    for name in ["A","mask"]:
        (out/name).mkdir(exist_ok=True,parents=True)
    for name in ["source.png","poses.npz"]:
        shutil.copyfile(base/name,out/name)
    rows = []
    for i,path in zip(gen[1:],inps[1:]):
        seen = np.load(base/"gates"/path.with_suffix(".npz").name)["seen"]
        _,labels = cv2.connectedComponents((~seen).astype(np.uint8),connectivity=4)
        mask = (~seen) & np.isin(labels,np.unique(labels[:,-1]))
        rgb = np.array(Image.open(path))
        assert mask.shape==rgb.shape[:2] and seen.dtype==bool
        masked = rgb.copy()
        masked[mask] = 0
        Image.fromarray(masked).save(out/"A"/path.name)
        Image.fromarray(mask.astype(np.uint8)*255).save(out/"mask"/path.name)
        stored = np.array(Image.open(out/"A"/path.name))
        assert np.array_equal(stored[~mask],rgb[~mask]) and not stored[mask].any()
        rows.append(dict(frame=i,pixels=int(mask.sum()),fraction=float(mask.mean())))
    assert rows[-1]["pixels"]==49464
    report = dict(base=base.parent.name,scene=key,seed=p.cfg["seed"],base_inputs=meta["sha256_inputs"],
                  rule="4-connected right-border components of ~seen",fill=[0,0,0],frames=rows,
                  seconds=time.monotonic()-t)
    (out/"A.json").write_text(json.dumps(report,indent=2))
    print("Conditioning verified",rows[-1])

def generate():
    import video
    p.cfg["version"] = version
    video.main(key)
    a,b = base/"video",out/"video"
    before,after = [json.loads((v/"complete.json").read_text()) for v in (a,b)]
    for name in ("scene","seed","options"):
        assert before[name]==after[name]
    assert before["sha256_inputs"]!=after["sha256_inputs"]
    assert (a/"model.yaml").read_bytes()==(b/"model.yaml").read_bytes()
    assert (base/"source.png").read_bytes()==(out/"source.png").read_bytes()
    with np.load(a/"cameras.npz") as u, np.load(b/"cameras.npz") as v:
        assert u.files==v.files and all(np.array_equal(u[k],v[k]) for k in u.files)
    print("Verified identical source, cameras, model config, seed and sampler options.")

if __name__=="__main__":
    {"condition":condition,"generate":generate}[sys.argv[1]]()
