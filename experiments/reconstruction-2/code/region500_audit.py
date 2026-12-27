"""Audit cached data, camera conventions, sampling and run costs independently of new fits."""
import numpy as np
import json, csv
from region500 import info, ROOT, OUT, TEST, p, digest
from region500_metrics import paired, dump, load, cuts, LEGACY


def audit():
    base = p.root/"results"/p.cfg["version"]
    old = base/"test"
    out = OUT/"audit"
    out.mkdir(parents=True,exist_ok=True)
    cases,cost,cover = [],[],[]
    for c in TEST:
        k,b,v,held,end = info(c)
        a = np.load(b/"poses.npz")
        src = np.load(p.data/"prepared"/k/"camera.npz")
        assert np.array_equal(a["K"],src["K"]) and np.allclose(a["T"][:,:3,:3],src["T"][:,:3,:3])
        assert np.allclose(a["T"][:,:3,3],src["T"][:,:3,3]*a["scale"])
        assert digest(b/"source.png")==digest(p.data/"prepared"/k/"source.png")
        assert len(list((p.data/"evaluation"/k).glob("*.png")))==3
        meta = json.loads((ROOT/c/"inputs.json").read_text())
        init = json.loads((b/"A.json").read_text())
        for group in LEGACY:
            trace = load(b/group/"trace.csv")
            assert [int(x["frame"]) for x in trace]==meta["sequence"][:120] and len(trace)==120
        med = float(np.median(np.load(b/"depth_layers.npy")[0]))
        for i in held+[end]:
            x = next(x for x in meta["areas"] if x["frame"]==i)
            assert x["visible"]+x["edge"]+x["new"]==320*512
            ang = float(np.degrees(np.arccos(np.clip((a["T"][i,:3,:3].trace()-1)*.5,-1,1))))
            cover.append(dict(scene=c,frame=i,split="held" if i in held else "end",angle=ang,
                relative_translation=float(np.linalg.norm(a["T"][i,:3,3])/med),
                **{s:x[s]/(320*512) for s in ["visible","new","edge"]}))
        cases.append(dict(scene=c,landmarks=init["landmarks"],scale=init["scale"],log_depth_med=init["log_depth_med"],
                          source=digest(b/"source.png"),video_input=json.loads((v/"complete.json").read_text())["sha256_inputs"],
                          input_manifest=digest(ROOT/c/"inputs.json")))
    for key,r in cuts(load(old/"cost.csv"),["group"]):
        assert len(r)==len(TEST)
        cost.append(dict(**key,**{s:round(float(np.mean([float(x[s]) for x in r])),4)
                       for s in ["init_s","video_s","maps_s","optim_s","total_s"]},
                       peak_MiB=max(float(x[s]) for s in ["init_MiB","video_MiB","optim_MiB"] for x in r)))
    dump(out/"cost.csv",cost)
    dump(out/"coverage.csv",cover)
    dump(out/"cases.csv",cases)
    original = [dict(case=r["scene"],group=r["group"]+("120" if r["group"]!="A" else ""),
        region="full",view="held" if r["view"]=="holdout" else "source",
        **{s.lower():float(r[s]) for s in ["PSNR","SSIM","LPIPS"]}) for r in load(old/"scenes.csv")]
    paired(original,out)
    for sample,f in [(cases,"scale"),(cases,"log_depth_med")]+[([x for x in cover if x["split"]=="held"],s)
                                             for s in ["angle","relative_translation","visible","new","edge"]]:
        vals = [x[f] for x in sample]
        print(f,"n, mean, min/med/max",len(vals),np.mean(vals),np.percentile(vals,[0,50,100]),flush=True)


if __name__=="__main__":
    audit()
