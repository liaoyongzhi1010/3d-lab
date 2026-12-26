"""Two development scenes. Only the input photograph and fixed synthetic video are read for fitting."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import prepare as p

version="geo-tta-v1"
out=p.root/"results"/version
cases={
    "open":("9e2a8cc5f32dd46b","frontpoints-dev15-v1","frontpoints-dev15-v1",
            [41,43,45],46,[0,79,111,174],"0a1d250a17df812a8743e00981bdf35e6402cde83e96a062deff8aee09fdf5b1"),
    "sofa":("34b0658a5c200cdf","re10k-pilot-01","re10k-pilot-01-frontpoints-v1",
            [9,18,26],27,[0,83,111,178],"9f40946b9d8feafea1fa0dfbcd017dfb75574283ec587b7f7a776b27900cfb4f")
}
min_area=.01
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def paths(case):
    k,base,vid,held,end,box,expected=cases[case]
    b=p.root/"results"/base/k
    v=p.root/"results"/vid/k
    return k,b,v,out/k
def configure(case):
    k,b,v,d=paths(case)
    held,end,box,expected=cases[case][3:]
    a=np.load(b/"poses.npz")
    gen=a["trajectory"].tolist()
    assert a["holdout"].tolist()==held and gen[0]==0 and gen[-1]==end
    assert len(set(gen))==25 and not set(held).intersection(gen)
    assert digest(b/"source.png")==digest(v/"source.png")
    assert digest(b/"poses.npz")==digest(v/"poses.npz")
    cam=np.load(v/"video/cameras.npz")
    assert cam["indices"].tolist()==gen
    for key in ["K","T","timestamps"]:assert np.array_equal(a[key][gen],cam[key])
    meta=json.loads((v/"video/complete.json").read_text())
    inputs=[v/"source.png"]+[v/"A"/f"{i:02}.png" for i in gen[1:]]
    assert meta["scene"]==k and meta["seed"]==123
    assert meta["sha256_inputs"]==expected==hashlib.sha256(b"".join(f.read_bytes() for f in inputs)).hexdigest()
    p.gen,p.held=gen,held
    p.cfg.update(version=version,trajectory=gen,holdout=held,seed=123)
    p.scenes[k]=("validation",2 if case=="open" else 0)
    if case=="open":p.data=p.root/"data"/b.parent.name
    assert digest(p.data/"prepared"/k/"source.png")==digest(b/"source.png")
    return a
def setup(case):
    t=time.monotonic()
    k,b,v,d=paths(case)
    a=configure(case)
    from gate import read,project
    if (d/"gates/timing.json").exists():return
    (d/"gates").mkdir(exist_ok=True,parents=True)
    for name,path in [("A",b/"A"),("source.png",b/"source.png"),("poses.npz",b/"poses.npz"),
                      ("layers.pt",b/"layers.pt"),("video",v/"video"),("depth_layers.npy",b/"depth_layers.npy")]:
        if not (d/name).exists():(d/name).symlink_to(path)
        assert (d/name).resolve()==path.resolve()
    depth=np.load(b/"depth_layers.npy")[0]
    src=read(b/"source.png")
    rows=[]
    for i in p.gen[1:]+p.held:
        _,seen,edge=project(src,depth,a["K"][0],a["K"][i],a["T"][i])
        new=~seen&~edge
        visible=seen&~edge
        use=bool(i in p.gen and new.mean()>=min_area)
        w=(new&use).astype("f")
        assert not np.any(w[visible|edge]) and np.all(visible|edge|new)
        np.savez_compressed(d/"gates"/f"{i:02}.npz",geo=w,visible=visible,new=new,edge=edge)
        rows.append(dict(frame=i,used=use,new=int(new.sum()),visible=int(visible.sum()),edge=int(edge.sum())))
    hashes={f:digest(d/f) for f in ["source.png","poses.npz","layers.pt","depth_layers.npy"]+[f"video/{i:02}.png" for i in p.gen[1:]]}
    code={f:digest(Path(__file__).with_name(f)) for f in ["geo_tta.py","scene.py","optimize.py","gate.py"]}
    meta=dict(scene=k,case=case,base=b.parent.name,video=v.parent.name,trajectory=p.gen,held=p.held,seed=123,
              min_area=min_area,box=cases[case][5],areas=rows,inputs=hashes,code=code,seconds=time.monotonic()-t)
    (d/"gates/timing.json").write_text(json.dumps(meta,indent=2))
    print(case,"video frames",[r["frame"] for r in rows if r["used"]],"holdouts",rows[-3:],flush=True)
def fit(case):
    k,b,v,d=paths(case)
    configure(case)
    import optimize
    assert optimize.gen==p.gen and optimize.held==p.held
    assert optimize.paths(k)[1]==d
    meta=json.loads((d/"gates/timing.json").read_text())
    for f,h in meta["inputs"].items():assert digest(d/f)==h
    optimize.run(k,"geo",local_only=True,extra_views=p.gen[1:],minimum_free=48000)
    s=json.loads((d/"geo/stats.json").read_text())
    assert s["updates"]==s["settings"]["epochs"]*sum(r["used"] for r in meta["areas"])
    import torch
    before,after=[torch.load(d/f,map_location="cpu",weights_only=True) for f in ("layers.pt","geo/final.pt")]
    assert before.keys()==after.keys() and len(before["xyz"])==len(after["xyz"])==s["gaussians"]
    delta={}
    for key in before:
        diff=(after[key]-before[key]).abs()
        assert torch.isfinite(diff).all()
        delta[key]=dict(mean=float(diff.mean()),changed=int((diff.flatten(1).amax(1)>1.e-7).sum()))
    print("parameter updates",delta,flush=True)
    (d/"geo/check.json").write_text(json.dumps(dict(delta=delta,final_sha256=digest(d/"geo/final.pt")),indent=2))
if __name__=="__main__":{"setup":setup,"fit":fit}[sys.argv[1]](sys.argv[2])
