"""Score fixed checkpoints offline. Whole image LPIPS is scalar, region LPIPS uses spatial maps."""
import sys, json, csv
import numpy as np
import torch, lpips
from skimage.metrics import structural_similarity
from region500 import ROOT, OUT, info, TEST, DEV, PREV, p, digest
from geo_tta_metrics import refdir, read
from rgb_percept_metrics import dump, tensor

LEGACY = ["B","C","D","fixed_source","fixed_neighbor"]
MET = ["psnr","ssim","lpips"]


def load(f):
    with f.open() as fd:
        return list(csv.DictReader(fd))


def folders(c,modes):
    _,b,v,held,end = info(c)
    result = {"A":b/"A"}
    if c in DEV:
        result["B500"] = PREV/c/"B/500"
    else:
        for g in LEGACY:
            result[g+"120"] = b/g
    for g in modes:
        for n in (120,500):
            if g+str(n) in result:
                continue
            result[g+str(n)] = ROOT/c/g/str(n)
    return result


def avg(rows):
    return {f:round(float(np.mean([float(x[f]) for x in rows])),7) for f in MET}


def cuts(rows,keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    for k,subset in groups.items():
        yield dict(zip(keys,k)),subset


@torch.no_grad()
def evaluate(split,modes):
    torch.set_num_threads(3)
    net = lpips.LPIPS(net="alex",version="0.1",verbose=False).cpu().eval()
    spatial = lpips.LPIPS(net="alex",version="0.1",spatial=True,verbose=False).cpu().eval()
    scenes = DEV if split=="dev" else TEST
    out = OUT/split
    out.mkdir(exist_ok=True,parents=True)
    rows,cost = [],[]
    for c in scenes:
        k,b,v,held,end = info(c)
        dirs = folders(c,modes)
        gtbase = refdir(c) if c in DEV else p.data/"evaluation"/k
        cfg = json.loads((ROOT/c/"inputs.json").read_text())
        for g in modes:
            for n in (120,500):
                sub = ROOT/c/g/str(n)
                st = json.loads((sub/"stats.json").read_text())
                trace = load(sub/"trace.csv")
                assert st["step"]==n and st["hash"]==digest(sub/"layers.pt")
                assert [int(r["frame"]) for r in trace]==cfg["sequence"][:n]
                cost.append(dict(**st,mask_s=cfg["seconds"]))
        for i in [0]+held:
            f = f"{i:02}.png"
            target = read(gtbase/f if i else b/"source.png")
            masks = {"full":np.ones(target.shape[:2],dtype=bool)}
            if i:
                a = np.load(ROOT/c/f"{i:02}.npz")
                masks.update(visible=a["seen"]&~a["edge"],new=~a["seen"]&~a["edge"],edge=a["edge"])
            for g,folder in dirs.items():
                im = read(folder/f)
                assert im.shape==target.shape==(320,512,3)
                x,y = tensor(im),tensor(target)
                dist = net(x,y).item()
                mp = spatial(x,y)[0,0].numpy() if i else None
                s,ss = structural_similarity(target,im,channel_axis=-1,data_range=255,
                      gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
                for label,mask in masks.items():
                    if not mask.any():
                        continue
                    mse = ((im[mask].astype(float)-target[mask])**2).mean()
                    rows.append(dict(case=c,scene=k,view="held" if i else "source",frame=i,
                        region=label,group=g,pixels=int(mask.sum()),psnr=round(float(10*np.log10(255**2/mse)),7),
                        ssim=round(float(s if label=="full" else ss[mask].mean()),7),
                        lpips=round(float(dist if label=="full" else mp[mask].mean()),7)))
        if c not in DEV:
            for old in load(b/"views.csv"):
                name = old["group"]+("120" if old["group"]!="A" else "")
                row = next(x for x in rows if x["case"]==c and x["region"]=="full" and x["group"]==name and x["frame"]==int(old["index"]))
                assert all(abs(row[f]-float(old[f.upper()]))<2e-5 for f in MET),(c,name,row,old)
        print(c,"checked",flush=True)
    means = [dict(**key,views=len(rs),**avg(rs)) for key,rs in cuts(rows,["case","view","region","group"])]
    macro = [dict(**key,scenes=len(rs),views=sum(r["views"] for r in rs),**avg(rs)) for key,rs in cuts(means,["view","region","group"])]
    assert all(r["scenes"]==len(scenes) for r in macro if r["region"]=="full")
    dump(out/"views.csv",rows)
    dump(out/"scenes.csv",means)
    dump(out/"macro.csv",macro)
    dump(out/"cost.csv",cost)
    if split=="test":
        paired(means,out)


def paired(means,out):
    rng = np.random.default_rng(123)
    rows = []
    for key,rs in cuts(means,["view","region"]):
        d = {(r["group"],r["case"]):r for r in rs}
        for a,b in [("D120","B120"),("D120","C120"),("D120","A"),("D120","fixed_source120"),
                    ("D120","fixed_neighbor120"),("V500","B500"),("P500","V500"),("P500","B500"),
                    ("P500","A"),("P120","D120"),("P120","A"),("B500","A"),("V500","A")]:
            ids = [c for c in TEST if (a,c) in d and (b,c) in d]
            if not ids:
                continue
            idx = rng.integers(len(ids),size=(10000,len(ids)))
            for f in MET:
                diff = np.array([d[a,c][f]-d[b,c][f] for c in ids])
                lo,hi = np.quantile(diff[idx].mean(1),[.025,.975])
                rows.append(dict(**key,pair=a+"-"+b,metric=f,n=len(ids),delta=round(float(diff.mean()),7),
                         wins=int(np.sum(diff<0 if f=="lpips" else diff>0)),ties=int((diff==0).sum()),
                         low=round(float(lo),7),high=round(float(hi),7)))
    dump(out/"paired.csv",rows)


if __name__=="__main__":
    evaluate(sys.argv[1],sys.argv[2:])
