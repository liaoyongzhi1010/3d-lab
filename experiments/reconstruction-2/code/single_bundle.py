"""Independent numerical checks of all published scene tables. No image inputs."""
import csv,json,math,sys,statistics,hashlib,os
from pathlib import Path
from collections import defaultdict
rep=Path(sys.argv[1]) if len(sys.argv)>1 else Path(os.environ["R"])/"results/single15/reports"
def read(name):return list(csv.DictReader((rep/(name+".csv")).open()))
def write(name,rows):
    with (rep/(name+".csv")).open("w") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader();out.writerows(rows)
def group(rows,keys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    return groups
scenes=json.loads((rep/"scenes.json").read_text())
chosen=[scenes[int(i)] for i in (rep/"chosen.txt").read_text().split()]
ids=[s["scene"] for s in chosen]
assert len(ids)==len(set(ids))==10
dev={r["scene"] for r in read("held_dev_scenes")}
assert len(dev)==7 and not set(ids)&dev
assert len({r["video_hash"] for r in read("input_audit")})==10
assert (rep/"level.txt").read_text().strip()=="60"
assert len(read("cameras"))==30
for name,sha in json.loads((rep/"lock.json").read_text())["sha256"].items():
    if name.endswith(".py"):path=Path(__file__).with_name(name)
    else:path=rep/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha,path
checks=[]
allmetrics={}
metrics=["psnr","ssim","lpips"]
for tag,length in [("held_test",11),("held_capacity",9),("held_key",9),("held_matched",3),("held_target",6)]:
    views=read(tag+"_views")
    assert len(views)==length*130
    assert len({(s["scene"],s["group"],s["frame"],s["region"]) for s in views})==len(views)
    for (k,g,i),rs in group(views,["scene","group","frame"]).items():
        s=chosen[ids.index(k)]
        assert int(i) in [0]+s["holdout"] and not set(s["trajectory"])&set(s["holdout"])
        assert sum(int(r["pixels"]) for r in rs)==(2 if int(i) else 1)*512*320
        assert all(int(r["pixels"])>=.08*512*320 for r in rs if r["region"]=="new")
    keys=["view","region","group"]
    per=group(views,keys+["scene"])
    means=read(tag+"_scenes")
    assert len(means)==len(per)==length*50
    for r in means:
        rs=per[tuple(r[k] for k in keys+["scene"])]
        assert len(rs)==(3 if r["view"]=="held" else 1)
        for m in metrics:
            v=float(r[m])
            assert math.isfinite(v) and abs(statistics.mean(float(x[m]) for x in rs)-v)<1.e-7
            key=tuple(r[k] for k in keys+["scene"])+ (m,)
            assert allmetrics.setdefault(key,v)==v
    macro=read(tag+"_macro")
    assert len(macro)==5*length
    groups=group(means,keys)
    for r in macro:
        rs=groups[tuple(r[k] for k in keys)]
        assert sorted(x["scene"] for x in rs)==sorted(ids)
        for m in metrics:
            assert abs(statistics.mean(float(x[m]) for x in rs)-float(r[m]))<1.e-7
    paired=read(tag+"_paired")
    assert len(paired)==(length-1)*15
    for r in paired:
        def value(k,g):return allmetrics[(r["view"],r["region"],g,k,r["metric"])]
        diff=[value(k,r["method"])-value(k,r["reference"]) for k in ids]
        assert abs(statistics.mean(diff)-float(r["mean"]))<1.e-7
        assert sum((v<0 if r["metric"]=="lpips" else v>0) for v in diff)==int(r["wins"])
    checks.append(dict(run=tag,groups=length,scenes=10,held=30,metric_rows=len(views),paired_rows=len(paired),verified=1))
write("validated",checks)
summary=[]
for j,s in enumerate(chosen,1):
    for groupname in ["A","B","C","D","Prior","KBase","KHalf","KTarget","SameB","SameC","DenseD"]:
        g=groupname+("_60" if groupname!="A" else "")
        for view,reg in [("held","new"),("held","visible"),("held","full"),("held","edge"),("source","full")]:
            row=dict(id=j,scene=s["scene"],label=s["label"],group=groupname,view=view,region=reg)
            for m in metrics:
                val=lambda z:allmetrics[(view,reg,z,s["scene"],m)]
                row[m]=val(g)
                for ref in ("A","B_60","D_60"):
                    row["vs"+ref.split("_")[0]+"_"+m]=round(val(g)-val(ref),7)
            summary.append(row)
write("comparisons",summary)
costs={}
for name in ("held_test_cost","key_cost","capacity_cost","matched_cost","target_cost"):
    for r in read(name):
        key=r["group"]
        if (key,r["scene"]) not in costs:costs[key,r["scene"]]=r
rows=[]
for (g,),rs in group(costs.values(),["group"]).items():
    assert len(rs)==10
    numbers=lambda k:[float(x[k]) for x in rs if x[k]]
    times=numbers("seconds")
    rows.append(dict(group=g,scenes=len(rs),seconds_median=statistics.median(times),seconds_mean=statistics.mean(times),
        seconds_min=min(times),seconds_max=max(times),peak_MiB=max(numbers("peak_MiB"),default=""),
        count_min=min(numbers("count"),default=""),count_max=max(numbers("count"),default="")))
write("cost_summary",rows)
print(checks)
