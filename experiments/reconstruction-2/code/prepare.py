"""Freeze cameras. Decode source only here; keep reference pixels in a separate evaluation tree."""
from pathlib import Path
import json, io, gzip, pickle, os, tarfile, sys
import numpy as np
from PIL import Image

root = Path(os.environ["R"])
cfg = json.loads((Path(__file__).resolve().parents[1]/"configs/pilot.json").read_text())
data = root/"data"
gen, held = cfg["trajectory"], cfg["holdout"]
assert gen[0] == cfg["source"] == 0 and len(set(gen)) == 25 and not set(gen) & set(held)
ids = gen + held
assert sorted(ids) == list(range(28))
x,y,w,h = cfg["crop_xywh"]
W,H = cfg["output_wh"]
assert W*h == H*w
A = np.array([[W/w,0,-x*W/w],[0,H/h,-y*H/h],[0,0,1]])
scenes = {k:(s,i) for s in ("validation","test") for k,i,_ in cfg[s]}
assert len(scenes)==sum(len(cfg[s]) for s in ("validation","test"))

def frame(e,i):
    f = Image.open(io.BytesIO(e["images"][i].numpy().tobytes()))
    assert list(f.size)==cfg["input_wh"]
    return f.convert("RGB").crop((x,y,x+w,y+h)).resize((W,H), Image.Resampling.LANCZOS)

def camera(p):
    n=len(ids)
    E=np.tile(np.eye(4),(n,1,1))
    E[:,:3]=p["poses"][:n]
    T=E@np.linalg.inv(E[0])
    K=np.tile(np.eye(3),(n,1,1))
    fx,fy,cx,cy = p["intrinsics"][:n,:4].T
    K[:,0,0],K[:,1,1],K[:,0,2],K[:,1,2]=fx,fy,cx,cy
    K=A@np.diag([*cfg["input_wh"],1])@K
    assert np.allclose(T[0],np.eye(4)) and np.allclose(np.linalg.det(T[:,:3,:3]),1,atol=1e-4)
    return E,T,K

def prepare():
    import torch
    meta=pickle.load(gzip.open(data/"test.pickle.gz"))
    urls=set()
    for shard in sorted(set(i for _,i in scenes.values())):
        entries=torch.load(data/f"test{shard}.torch",map_location="cpu",weights_only=True)
        for e in entries:
            k=e["key"]
            if k not in scenes: continue
            split,idx=scenes[k]
            assert idx==shard and e["url"] not in urls
            urls.add(e["url"])
            p=meta[k]
            E,T,K=camera(p)
            assert np.array_equal(e["timestamps"][:28].numpy(),p["timestamps"][:28])
            assert np.allclose(e["cameras"][:28,6:].numpy().reshape(-1,3,4),E[:,:3],atol=1e-5)
            assert np.allclose(e["cameras"][:28,:4].numpy(),p["intrinsics"][:28,:4],atol=1e-5)
            folder=data/"prepared"/k
            folder.mkdir(parents=True,exist_ok=True)
            frame(e,0).save(folder/"source.png")
            np.savez(folder/"camera.npz",E=E,T=T,K=K,timestamps=p["timestamps"][:28],crop=A)
            ref=data/"evaluation"/k
            ref.mkdir(parents=True,exist_ok=True)
            for i in held+(gen[1:] if split=="validation" else []):
                frame(e,i).save(ref/f"{i:02}.png")
            print(k,split,round(K[0,0,0],2),round(np.linalg.norm(T[27,:3,3]),4),flush=True)
    assert len(urls)==len(scenes)
    # Only source-visible calibration landmarks are used to convert the arbitrary pose unit.
    need=set(scenes)
    with tarfile.open(data/"pcl.test.tar","r|") as archive:
        for member in archive:
            k=Path(member.name).name.split('.')[0]
            if k not in need: continue
            p=pickle.loads(gzip.decompress(archive.extractfile(member).read()))
            E,T,K=camera(meta[k])
            index=p["p3D_ids"][0]
            xyz=p["xyz"][index[index>=0]]@E[0,:3,:3].T+E[0,:3,3]
            q=xyz@K[0].T
            u,v,z=q.T
            u,v=u/z,v/z
            ok=(z>0)&(u>=.5)&(v>=.5)&(u<W-.5)&(v<H-.5)
            uvz=np.stack([u,v,z],axis=1)[ok]
            np.save(data/"prepared"/k/"source_calibration.npy",uvz)
            print(k,"source landmarks",len(uvz),flush=True)
            need.remove(k)
            if not need:break
    assert not need, need

if __name__=="__main__":
    prepare()
