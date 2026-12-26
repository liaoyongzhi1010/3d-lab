"""Apply 50% black opacity within the frozen kitchen mask, in 8-bit RGB."""
from kitchen_mask import p, key, gen, base, out as black
import hashlib, json, shutil, sys, time
import numpy as np
from PIL import Image

version = "kitchen20-soft50-v1"
soft = p.root/"results"/version/key

def digest(root):
    inputs = [root/"source.png"]+[root/"A"/f"{i:02}.png" for i in gen[1:]]
    return hashlib.sha256(b"".join(x.read_bytes() for x in inputs)).hexdigest()

def condition():
    t = time.monotonic()
    for root in (base,black):
        meta = json.loads((root/"video/complete.json").read_text())
        assert meta["seed"]==p.cfg["seed"] and digest(root)==meta["sha256_inputs"]
    if (soft/"A.json").exists():
        assert digest(soft)==json.loads((soft/"A.json").read_text())["sha256_inputs"]
        return
    assert not (soft/"video").exists()
    (soft/"A").mkdir(parents=True,exist_ok=True)
    for f in ["source.png","poses.npz"]:
        assert (base/f).read_bytes()==(black/f).read_bytes()
        shutil.copyfile(base/f,soft/f)
    for i in gen[1:]:
        fn = f"{i:02}.png"
        rgb = np.array(Image.open(base/"A"/fn))
        hard = np.array(Image.open(black/"A"/fn))
        mask = np.array(Image.open(black/"mask"/fn))>0
        assert not hard[mask].any() and np.array_equal(rgb[~mask],hard[~mask])
        blend = ((rgb.astype(np.uint16)+hard+1)//2).astype(np.uint8)
        Image.fromarray(blend).save(soft/"A"/fn)
        stored = np.array(Image.open(soft/"A"/fn))
        assert np.array_equal(stored[~mask],rgb[~mask])
        assert np.max(np.abs(stored[mask].astype(float)-rgb[mask]*.5))<=.5
    report = dict(scene=key,base=base.parent.name,mask_source=black.parent.name,
                  alpha_black=.5,rounding="half-up",frames=gen[1:],seed=p.cfg["seed"],
                  sha256_inputs=digest(soft),last_mask_pixels=int(mask.sum()),seconds=time.monotonic()-t)
    (soft/"A.json").write_text(json.dumps(report,indent=2))
    print("Verified all soft conditions",report)

def generate():
    import video
    p.cfg["version"] = version
    video.main(key)
    meta = json.loads((soft/"video/complete.json").read_text())
    assert meta["sha256_inputs"]==digest(soft)
    for root in (base,black):
        old = json.loads((root/"video/complete.json").read_text())
        assert all(old[k]==meta[k] for k in ["scene","seed","options"])
        for f in ("source.png","video/model.yaml"):
            assert (root/f).read_bytes()==(soft/f).read_bytes()
        with np.load(root/"video/cameras.npz") as a, np.load(soft/"video/cameras.npz") as b:
            assert a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a.files)
    print("Three conditions verified")

if __name__=="__main__":
    {"condition":condition,"generate":generate}[sys.argv[1]]()
