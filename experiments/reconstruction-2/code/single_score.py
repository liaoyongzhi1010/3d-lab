"""Offline only. The held set is decoded after verification of all checkpoints."""
import sys, json, os, csv, hashlib
import numpy as np
from pathlib import Path
import facade_eval as ev
import single_fit as fit
from region500_metrics import dump, load, avg, cuts
from prepare import root

rep=root/"results/single15/reports"
rep.mkdir(exist_ok=True,parents=True)
def groups(level):
    return [f"{g}_{level}" for g in ("B","C","NoSrc","NoNei","NoBase","Prior","Self","NoFlow","NoColor","D")]

def prepare_eval(test,nums,variants):
    assigned=fit.paths
    if test:
        import final_tracks as ft
        ev.name=ft.name
        ev.ref=root/"data/evaluation"/ev.name
        ev.tracks=ft.test
    ev.paths=lambda n:assigned(n,test)
    ev.indices=nums
    ev.reports=rep
    old=ev.path
    def path(n,g,i):
        if g in ("A","PC","GT","src","depth"):return old(n,g,i)
        return fit.folder(ev.paths(n)[1])/g/f"{i:02}.png"
    ev.path=path
    costs=[]
    for n in nums:
        k,b,d,a,gen,held=ev.paths(n)
        fit.check(b,a,gen,held)
        assert len(held)==3 and not set(gen)&set(held)
        rng=np.random.default_rng(123)
        seq=np.concatenate([rng.permutation(gen[1:]) for _ in range(5)]).tolist()
        out=fit.folder(b)
        inputs=json.loads((out/"maps/info.json").read_text())
        pc=fit.pcdir(b)
        for g,file in [("A",b/"A.json"),("points",pc/"A.json"),("video",pc/"video/complete.json"),("maps",out/"maps/info.json")]+[(g,out/g/"stats.json") for g in variants]:
            stat=json.loads(file.read_text())
            if g in variants:
                assert stat["steps"]==120 and stat["inputs"]==inputs["sha256"]
                assert [int(r["frame"]) for r in load(out/g/"trace.csv")]==seq
                assert stat["sha"]==hashlib.sha256(Path(fit.__file__).read_bytes()).hexdigest()
                assert all(path(n,g,i).exists() for i in held+[0])
            costs.append(dict(scene=k,group=g,seconds=stat["seconds"],peak_MiB=stat.get("peak_alloc_MiB",""),
                shared_setup=stat.get("shared_input_seconds",""),count=stat.get("count",stat.get("gaussians","")),
                sha=stat.get("sha",stat.get("sha256_inputs","")),video_hash=inputs["video_hash"] if g=="video" else ""))
    return costs

def summarize(tag,main):
    rows=load(rep/(tag+"_scenes.csv"))
    stats=[]
    pair_rows=[]
    for (key,rs) in cuts(rows,["view","region"]):
        base={g["group"]:{r["scene"]:r for r in group} for g,group in cuts(rs,["group"])}
        for other in base:
            if other==main:continue
            ids=sorted(base[main])
            assert ids==sorted(base[other])
            draw=np.random.default_rng(123).integers(0,len(ids),(10000,len(ids)))
            for metric in ("psnr","ssim","lpips"):
                delta=np.array([float(base[main][i][metric])-float(base[other][i][metric]) for i in ids])
                for scene,v in zip(ids,delta):
                    pair_rows.append(dict(**key,scene=scene,method=main,reference=other,metric=metric,delta=round(float(v),8)))
                lo,hi=np.percentile(delta[draw].mean(1),[2.5,97.5])
                stats.append(dict(**key,method=main,reference=other,metric=metric,scenes=len(ids),
                    mean=round(delta.mean(),8),low=round(lo,8),high=round(hi,8),
                    wins=int((delta*(1 if metric!="lpips" else -1)>0).sum())))
    dump(rep/(tag+"_paired.csv"),stats)
    dump(rep/(tag+"_deltas.csv"),pair_rows)

if __name__=="__main__":
    test=sys.argv[1]=="test"
    if test:
        nums=list(map(int,(rep/"chosen.txt").read_text().split()))
        assert len(nums)==len(set(nums))==10
        level=(rep/"level.txt").read_text().strip()
        variants=groups(level)
        tag="held_test"
    else:
        nums=list(map(int,sys.argv[2].split(",")))
        tag="held_"+sys.argv[3]
        variants=sys.argv[4:]
    costs=prepare_eval(test,nums,variants)
    if test:ev.references("held")
    dump(rep/(tag+"_cost.csv"),costs)
    ev.score(tag,["A"]+variants)
    if test:summarize(tag,variants[-1])
    for row in load(rep/(tag+"_macro.csv")):
        if row["region"]=="new":print(row,flush=True)
