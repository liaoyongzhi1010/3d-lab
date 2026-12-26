"""Freeze three extra development tracks by camera and frame zero. No query RGB decoded."""
import prepare as p
import numpy as np, gzip,pickle,tarfile,sys,json
from pathlib import Path
out=p.root/"results/frontpoints-validation"
version="frontpoints-dev15-v1"
pool=[("67a69088a2695987",49,"window shelves"),("9e2a8cc5f32dd46b",46,"island floor"),("29e0bfbad00f0d5e",99,"doorway")]
def define(k,j):
    assert k not in p.scenes
    p.ids=list(range(j+1))
    p.gen=np.rint(np.linspace(0,j,25)).astype(int).tolist()
    p.held=[i for i in range(j-1,0,-1) if i not in p.gen][:3][::-1]
    assert len(set(p.gen))==25 and len(p.held)==3
    return dict(scene=k,trajectory=p.gen,holdout=p.held,version=version,seed=123,shard=2)
def prep():
    import torch
    meta=pickle.load(gzip.open(p.data/"test.pickle.gz"))
    s={e["key"]:e for e in torch.load(p.data/"test2.torch",weights_only=True,map_location="cpu")}
    frozen=[]
    need=set()
    for k,j,note in pool:
        d=define(k,j)
        d["description"]=note
        e=s[k]
        E,T,K=p.camera(meta[k])
        assert np.allclose(e["cameras"][:j+1,6:].numpy().reshape(-1,3,4),E[:,:3],atol=1e-5)
        assert np.allclose(e["cameras"][:j+1,:4].numpy(),meta[k]["intrinsics"][:j+1,:4],atol=1e-5)
        assert np.array_equal(e["timestamps"][:j+1].numpy(),meta[k]["timestamps"][:j+1])
        folder=p.data/version/"prepared"/k
        folder.mkdir(exist_ok=True,parents=True)
        p.frame(e,0).save(folder/"source.png")
        np.savez(folder/"camera.npz",E=E,T=T,K=K,timestamps=meta[k]["timestamps"][:j+1],crop=p.A)
        d["rotation_deg"]=float(np.degrees(np.arccos(np.clip((T[j,:3,:3].trace()-1)/2,-1,1))))
        frozen.append(d)
        need.add(k)
    (out/"dev15.json").write_text(json.dumps(frozen,indent=2))
    with tarfile.open(p.data/"pcl.test.tar","r|") as archive:
        for member in archive:
            k=Path(member.name).name.split('.')[0]
            if k not in need:continue
            folder=p.data/version/"prepared"/k
            m=pickle.loads(gzip.decompress(archive.extractfile(member).read()))
            a=np.load(folder/"camera.npz")
            E,K=a["E"][0],a["K"][0]
            index=m["p3D_ids"][0]
            xyz=m["xyz"][index[index>=0]]@E[:3,:3].T+E[:3,3]
            u,v,z=(xyz@K.T).T
            u,v=u/z,v/z
            uvz=np.stack([u,v,z],axis=1)[(z>0)&(u>=.5)&(v>=.5)&(u<p.W-.5)&(v<p.H-.5)]
            print(k,len(uvz),flush=True)
            np.save(folder/"source_calibration.npy",uvz)
            need.remove(k)
            if not need:break
    assert not need
def launch(stage,n):
    k,j,_=pool[n]
    spec=define(k,j)
    p.cfg.update(spec)
    p.scenes[k]=("validation",2)
    p.data=p.data/version
    if stage=="init":
        import initialize
        initialize.main(k)
    elif stage=="video":
        import video
        video.main(k)
    else:raise ValueError(stage)
if __name__=="__main__":
    if sys.argv[1]=="prep":prep()
    else:launch(sys.argv[1],int(sys.argv[2]))
