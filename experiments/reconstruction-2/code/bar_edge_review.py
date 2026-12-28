"""Offline diagnostics only. Fit all arms before opening reference images."""
import json
import cv2
import numpy as np
from PIL import Image
from facade_eval import paths, path, reports, regions, box, image, canvas, RED, TEAL, dump
from bar_edge import N, VARIANTS

out=reports/"bar_edge_v1"
out.mkdir(exist_ok=True)
scene,b,d,a,gen,held=paths(N)
native,warp,narrow=VARIANTS
methods=["A","B","Trace","Anchor",native,warp,narrow]
labels={"A":"Flash3D","B":"视频等权","PC":"点云条件视频","Trace":"原方案 Trace","Anchor":"末帧约束",
        native:"逐帧监督",warp:"跨视角对齐",narrow:"对齐＋收窄高斯","GT":"同机位实拍",
        "target":"对齐监督目标","initial":"优化前渲染"}

def frame(g,i):
    if g in ("initial","target"):
        assert i==gen[-1]
        return image(d/narrow/(g+".png"))
    assert g!="PC" or i in gen
    return image(path(N,g,i))

def panel(name, ids, groups, title):
    step=304
    page,pen,text=canvas(16+step*len(groups),108+len(ids)*465)
    text(14,12,title,25,TEAL)
    for c,g in enumerate(groups):
        text(14+c*step,59,labels[g],21,TEAL if g in VARIANTS else "#173550")
    for r,i in enumerate(ids):
        mask=regions(d,i)["new"]
        x,y=box(mask)
        deg=np.degrees(np.arccos(np.clip((a["T"][i,:3,:3].trace()-1)/2,-1,1)))
        top=100+465*r
        text(14,top,f"第 {i} 帧    转角 {deg:.1f}°    新显露区 {mask.mean():.1%}",18,TEAL)
        for c,g in enumerate(groups):
            im=frame(g,i)
            assert im.size==(512,320)
            l,t=14+c*step,top+33
            page.paste(im.resize((292,183),Image.Resampling.LANCZOS),(l,t))
            pen.rectangle((l+x*292/512,t+y*183/320,l+(x+159)*292/512,t+(y+119)*183/320),outline=RED,width=2)
            crop=im.crop((x,y,x+160,y+120))
            t+=199
            page.paste(crop.resize((292,219),Image.Resampling.LANCZOS),(l,t))
            pen.rectangle((l,t,l+291,t+218),outline=RED,width=2)
    page.save(out/(name+".png"))

def compare():
    # Edge agreement is measured only in the common new region at native scale.
    # Penalize extra edges as well as missing ones. No registration against GT.
    rows=[]
    for i in [gen[-1]]+held:
        mask=regions(d,i)["new"]
        inside=cv2.erode(mask.astype("uint8"),np.ones((5,5),np.uint8)).astype(bool)
        x,y=box(mask)
        region=np.zeros_like(inside)
        region[y:y+120,x:x+160]=True
        roi=inside & region
        def signals(g):
            im=np.asarray(frame(g,i).convert("L"))
            edges=cv2.Canny(im,40,90,L2gradient=True).astype(bool)&inside
            grad=np.abs(np.diff(im.astype(float),axis=1))
            return edges,grad[roi[:,:-1]&roi[:,1:]]
        def near(edges):
            return cv2.distanceTransform((~edges).astype("uint8"),cv2.DIST_L2,5)<=2
        truth,_=signals("GT")
        extra=["PC","target","initial"] if i==gen[-1] else []
        for g in methods+extra+["GT"]:
            e,dx=signals(g)
            p=np.count_nonzero(e & near(truth))/max(1,e.sum())
            r=np.count_nonzero(truth & near(e))/max(1,truth.sum())
            rows.append(dict(scene=scene,frame=i,view="held" if i in held else "endpoint",group=g,
                             precision_2px=float(p),recall_2px=float(r),f1_2px=float(2*p*r/max(p+r,1.e-12)),
                             edge_pixels=int(e.sum()),gt_pixels=int(truth.sum()),x=x,y=y,
                             crop_mean_abs_dx=float(dx.mean()),crop_p99_abs_dx=float(np.percentile(dx,99))))
    dump(out/"edges.csv",rows)

if __name__=="__main__":
    costs=[json.loads((d/g/"stats.json").read_text()) for g in VARIANTS]
    assert len({(c["added"],c["sha"]) for c in costs})==1
    for method in (native,narrow):
        for file in ("placement.npz","support.npz"):
            with np.load(d/warp/file) as left, np.load(d/method/file) as right:
                assert left.files==right.files
                for field in left.files:
                    assert np.array_equal(left[field],right[field])
        assert (d/warp/"target.png").read_bytes()==(d/method/"target.png").read_bytes()
    dump(out/"costs.csv",costs)
    compare()
    panel("endpoint",[gen[-1]],["PC","Trace","Anchor",warp,narrow,"GT"],"吧台厨房    生成轨迹终点与同机位实拍")
    panel("stages",[gen[-1]],["PC","target","initial",narrow,"GT"],"吧台厨房    同一条边从生成视频到三维渲染的变化")
    panel("held",held,["A","B","Trace",warp,narrow,"GT"],"吧台厨房    三个真实留出机位    红框为原图同一位置")
    panel("detail",[held[-1]],["A","Trace","Anchor",warp,narrow,"GT"],"吧台厨房    大转角下的边缘对比")
    panel("ablation",held,["Trace",native,warp,narrow,"GT"],"吧台厨房    同样的高斯数量、支持区域与优化步数（后三种优化）")
