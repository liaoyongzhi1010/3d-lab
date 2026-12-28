"""Freeze a new scene-disjoint cohort from source RGB, cameras and geometric coverage."""
import json, sys, shutil
import numpy as np
import facade_data as f
from prepare import root

old = f.tracks.copy()
pool = json.loads((f.reports/"pool.json").read_text())
order = [0,6,7,9,14,17,18,20,23,25,28,32,35,38,1,34]
labels = "床头柜卧室 沙发客厅 厨房餐桌 花瓶转角 落地灯客厅 浴缸 蓝墙卧室 皮沙发客厅 长桌餐厅 双画卧室 双窗卧室 黑砖浴室 白柜浴室 书桌沙发 门边卧室 玻璃淋浴房".split()
test = [(*pool[i][:3],label) for i,label in zip(order,labels)]
assert len(test)==16 and not set(t[0] for t in old)&set(t[0] for t in test)
name = "single15"
out=root/"results"/name
reports=out/"reports"
reports.mkdir(exist_ok=True,parents=True)
f.out,f.reports,f.name,f.tracks=out,reports,name,test
f.active=lambda: range(len(test))
paths=f.paths
def freeze(file, text):
    if file.exists():assert file.read_text()==text
    else:file.write_text(text)
def prep():
    import torch
    block=set()
    owners={}
    for sh in range(11):
        for e in torch.load(root/f"data/test{sh}.torch",map_location="cpu",weights_only=True):
            if sh<3 or any(k==e["key"] for k,*_ in old):block.add(e["url"])
            if any(k==e["key"] for k,*_ in test):owners[e["key"]]=e["url"]
    assert len(owners)==len(set(owners.values()))==len(test) and not set(owners.values())&block
    freeze(reports/"pool.json",json.dumps(pool,indent=1)+"\n")
    f.prep()
def select(count):
    rows=[]
    for n in range(count):
        k,b,d,a,gen,held=paths(n)
        area=[int(np.load(d/f"{i:02}.npz")["new"].sum()) for i in held]
        rows.append(dict(n=n,scene=k,new_pixels=area,ok=min(area)>=.08*320*512))
    eligible=[r["n"] for r in rows if r["ok"]]
    print("coverage",rows[-1],eligible,flush=True)
    if len(eligible)==10 or count==len(test):
        freeze(reports/"coverage.json",json.dumps(rows,indent=2)+"\n")
        freeze(reports/"chosen.txt"," ".join(map(str,eligible))+"\n")
        assert len(eligible)>=10, "Need more source candidates"
if __name__=="__main__":
    op=sys.argv[1]
    if op=="prep":prep()
    elif op=="select":select(int(sys.argv[2]))
    elif op=="mask":
        import wide15
        wide15.paths=paths
        wide15.prepare(int(sys.argv[2]))
    else:f.launch(int(sys.argv[2]),op)
