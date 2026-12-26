"""One validation scene. No target RGB is read here."""
import gzip, json, pickle, shutil, sys
from pathlib import Path
import numpy as np
import prepare as p

spec = json.loads((Path(__file__).resolve().parents[1]/"configs/kitchen20.json").read_text())
key = spec["scene"]
base = p.root/"results"/p.cfg["version"]/key
gen, held = spec["trajectory"], spec["holdout"]
assert p.scenes[key][0]=="validation" and gen[0]==0 and len(gen)==len(set(gen))==25
assert not set(gen).intersection(held+p.held)
p.cfg.update(spec)
p.gen, p.held = gen, held
p.ids = list(range(max(gen+held)+1))
d = p.root/"results"/spec["version"]/key

def cameras():
    meta = pickle.load(gzip.open(p.data/"test.pickle.gz"))[key]
    _, T, K = p.camera(meta)
    with np.load(base/"poses.npz") as old:
        scale = float(old["scale"])
        T[:,:3,3] *= scale
        assert np.allclose(T[:28],old["T"]) and np.allclose(K[:28],old["K"])
        assert np.allclose(K,K[0]) and np.allclose(p.A,old["crop"])
    angles = np.degrees(np.arccos(np.clip((T[:,:3,:3].trace(axis1=1,axis2=2)-1)/2,-1,1)))
    assert abs(angles[gen[-1]]-20)<.5
    np.savez(d/"poses.npz",K=K,T=T,timestamps=meta["timestamps"][:len(T)],crop=p.A,
             scale=scale,trajectory=gen,holdout=held,rotation_deg=angles)
    return K,T,angles

def render_initial():
    import torch
    from scene import start, render, save, report
    if (d/"A.json").exists(): return
    (d/"A").mkdir(exist_ok=True,parents=True)
    K,T,angles = cameras()
    for file in ["layers.pt","source.png","depth_layers.npy"]:
        shutil.copyfile(base/file,d/file)
    assert (d/"source.png").read_bytes()==(p.data/"prepared"/key/"source.png").read_bytes()
    t = start("A",48000)
    pc = torch.load(d/"layers.pt",map_location="cuda",weights_only=True)
    with torch.no_grad():
        for i in gen+held:
            save(render(pc,K[i],T[i]),d/"A"/f"{i:02}.png")
    from PIL import Image
    diff = np.abs(np.float32(Image.open(d/"A/00.png"))-np.float32(Image.open(base/"A/00.png")))
    assert diff.mean()<.01
    report(t,d/"A.json",scene=key,gaussians=len(pc["xyz"]),source_repeat_mae=float(diff.mean()),
           end_rotation_deg=angles[gen[-1]],held_rotation_deg=angles[held].tolist(),
           end_displacement=float(np.linalg.norm(T[gen[-1],:3,3])),reuse="re10k-pilot-01")

if __name__=="__main__":
    if sys.argv[1]=="render":
        render_initial()
    elif sys.argv[1]=="video":
        import video
        video.main(key)
    else:
        raise ValueError(sys.argv[1])
