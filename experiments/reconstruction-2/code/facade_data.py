"""Freeze development scenes from the source-only, URL-disjoint pool."""
import sys, json, gzip, pickle, tarfile
import numpy as np
from pathlib import Path
import prepare as p
name="facade15"
root=p.root
out=root/"results"/name
reports=out/"reports"
reports.mkdir(exist_ok=True,parents=True)
tracks=[("41bcd011f99bfb66",2,40,"健身房窗格"),("f7c0fa5b81552d35",1,36,"浴室木柜"),("17d9303ee77c3a3d",2,34,"卧室抽屉柜")]
tracks += [("17f552ef56d85c55",5,105,"长窗餐厅"),("8b760ac05c93a6bb",6,36,"吧台厨房"),("531e3acf16289429",9,86,"双窗洗手台"),("ed0c2aca14b99efa",3,30,"拱窗卧室"),("4e0e71a0930d359d",8,83,"落地窗客厅"),("bc143130c1842e4b",5,49,"双窗卧室")]
def active():
    if len(sys.argv)>1 and sys.argv[1]=="prep0":return range(3)
    return range(3,len(tracks))
def spec(n):
    k,sh,j,label=tracks[n]
    gen=np.rint(np.linspace(0,j,25)).astype(int).tolist()
    held=[i for i in range(j-1,0,-1) if i not in gen][:3][::-1]
    assert len(set(gen))==25 and len(held)==3 and not set(gen)&set(held)
    return dict(scene=k,trajectory=gen,holdout=held,version=name,seed=123,shard=sh,label=label)
def entries():
    import torch
    for sh in sorted(set(tracks[n][1] for n in active())):
        data=torch.load(p.data/f"test{sh}.torch",map_location="cpu",weights_only=True)
        for n,(k,h,j,_) in enumerate(tracks):
            if h==sh and n in active():yield n,k,j,next(e for e in data if e["key"]==k)
def prep():
    meta=pickle.load(gzip.open(p.data/"test.pickle.gz"))
    pool=json.loads((root/"results/frontpoints-validation/pool.json").read_text())
    need=set()
    rows=[]
    pool+=json.loads((reports/"pool.json").read_text())
    for n,k,j,e in entries():
        assert k not in p.scenes and any(row[:3]==[k,tracks[n][1],j] for row in pool)
        p.ids=list(range(j+1))
        E,T,K=p.camera(meta[k])
        assert np.allclose(e["cameras"][:j+1,6:].numpy().reshape(-1,3,4),E[:,:3],atol=1e-5)
        assert np.allclose(e["cameras"][:j+1,:4].numpy(),meta[k]["intrinsics"][:j+1,:4],atol=1e-5)
        assert np.array_equal(e["timestamps"][:j+1].numpy(),meta[k]["timestamps"][:j+1])
        folder=p.data/name/"prepared"/k
        folder.mkdir(exist_ok=True,parents=True)
        p.frame(e,0).save(folder/"source.png")
        np.savez(folder/"camera.npz",E=E,T=T,K=K,timestamps=meta[k]["timestamps"][:j+1],crop=p.A)
        rows.append(dict(**spec(n),n=n,rotation_deg=float(np.degrees(np.arccos(np.clip((T[j,:3,:3].trace()-1)/2,-1,1))))))
        need.add(k)
    assert len(need)==len(active())
    manifest=reports/("scenes.json" if 0 in active() else "extra_scenes.json")
    rows.sort(key=lambda r:r["n"])
    if manifest.exists():assert json.loads(manifest.read_text())==rows
    else:manifest.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    with tarfile.open(p.data/"pcl.test.tar","r|") as archive:
        for member in archive:
            k=Path(member.name).name.split('.')[0]
            if k not in need:continue
            folder=p.data/name/"prepared"/k
            m=pickle.loads(gzip.decompress(archive.extractfile(member).read()))
            a=np.load(folder/"camera.npz")
            E,K=a["E"][0],a["K"][0]
            index=m["p3D_ids"][0]
            xyz=m["xyz"][index[index>=0]]@E[:3,:3].T+E[:3,3]
            u,v,z=(xyz@K.T).T
            u,v=u/z,v/z
            uvz=np.stack([u,v,z],axis=1)[(z>0)&(u>=.5)&(v>=.5)&(u<p.W-.5)&(v<p.H-.5)]
            print(k,len(uvz),flush=True)
            assert len(uvz)>=30
            np.save(folder/"source_calibration.npy",uvz)
            need.remove(k)
            if not need:break
    assert not need
def paths(n):
    sp=spec(n)
    k=sp["scene"]
    b=out/k
    a=np.load(b/"poses.npz")
    assert a["trajectory"].tolist()==sp["trajectory"] and a["holdout"].tolist()==sp["holdout"]
    return k,b,b/"fit",a,sp["trajectory"],sp["holdout"]
def launch(n,stage):
    sp=spec(n)
    k=sp["scene"]
    p.cfg.update(sp)
    p.scenes[k]=("validation",sp["shard"])
    p.gen,p.held=sp["trajectory"],sp["holdout"]
    p.data=p.data/name
    if stage=="init":
        if (out/k/"A.json").exists():return
        import initialize
        initialize.main(k)
    elif stage=="video":
        import video
        video.main(k)
    elif stage=="mask":
        import wide15
        wide15.paths=paths
        wide15.prepare(n)
    else:raise ValueError(stage)
if __name__=="__main__":
    if sys.argv[1] in ("prep","prep0"):prep()
    else:launch(int(sys.argv[2]),sys.argv[1])
