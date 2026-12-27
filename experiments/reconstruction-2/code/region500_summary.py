"""Shareable paired LPIPS results, all scenes in manifest order. No RGB assets."""
from region500 import OUT, TEST
from region500_panels import canvas, INK, TEAL
from region500_metrics import load, dump, cuts
import numpy as np

def summary():
    rows = load(OUT/"test/scenes.csv")
    values = {(r["case"],r["group"]):float(r["lpips"]) for r in rows
              if r["view"]=="held" and r["region"]=="full"}
    orange = "#ba502a"
    page,draw,text = canvas(1420,897)
    text(37,29,"12 个场景的留出视角感知误差变化",38)
    text(38,94,"同一行代表同一场景的三个留出机位均值。条形向左表示 LPIPS 降低，向右表示升高。",24)
    pairs = [("D120","B120","120 步  门控 − 等权"),("P500","B500","500 步  保护 − 等权"),("P500","A","500 步  保护 − 初始")]
    bound = max(abs(values[c,a]-values[c,b]) for c in TEST for a,b,_ in pairs)
    text(38,159,"场景",23)
    for j,(a,b,title) in enumerate(pairs):
        x = 323+j*385
        text(x-143,159,title,24)
        ds = []
        for n,c in enumerate(TEST):
            y = 213+n*46
            if j==0:
                draw.rectangle((19,y-9,1399,y+31),fill="#ffffff" if n%2==0 else "#eaf1f6")
                text(39,y,f"{n+1:02}   {c[:6]}",20)
            diff = values[c,a]-values[c,b]
            ds.append(diff)
            col = TEAL if diff < 0 else orange
            end = x+diff/bound*103
            draw.rectangle((min(x,end),y+3,max(x,end),y+17),fill=col)
            draw.line((x,y-9,x,y+31),fill="#8399a9",width=2)
            text(x+110,y+1,f"{diff:+.4f}",19,col)
        text(x-137,795,f"均值 {np.mean(ds):+.4f}    改善 {sum(v<0 for v in ds)}/12",23)
    text(38,853,"编号沿用冻结名单。各列比例尺相同。500 步复核沿用原测试集。",21,INK)
    page.save(OUT/"paired.png")
    groups = []
    for key,rs in cuts(load(OUT/"test/cost.csv"),["group","step"]):
        assert len(rs)==12
        groups.append(dict(**key,optim_mean_s=np.mean([float(x["seconds"]) for x in rs]),
                           peak_MiB=max(float(x["alloc_MiB"]) for x in rs),
                           mean_mask_s=np.mean([float(x["mask_s"]) for x in rs])))
    dump(OUT/"test/timing.csv",groups)


if __name__=="__main__":
    summary()
