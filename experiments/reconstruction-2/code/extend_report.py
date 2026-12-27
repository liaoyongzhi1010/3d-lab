"""Review fixed held-out renders. Crops match wide15-v1, using geometry only."""
from structure_eval import paths, image, canvas, LABELS, TEAL, RED, regions, dump, load
from extend_eval import R, OUT, where as folder
from extend_inputs import pcdir
from wide15 import root
from PIL import Image
import numpy as np
import json,sys,hashlib


def box(m):
    yy,xx=np.mgrid[:201:8,:353:8]
    z=np.pad(m.astype(float).cumsum(0).cumsum(1),((1,0),(1,0)))
    count=z[yy+120,xx+160]-z[yy,xx+160]-z[yy+120,xx]+z[yy,xx]
    pick=int(count.argmax())
    return int(xx.ravel()[pick]),int(yy.ravel()[pick])


def render_grid(name,groups,labels,held=True):
    w,h=512,320
    width=40+(w+16)*len(groups)-16
    page,draw,text=canvas(width,2390)
    text(20,25,"真实留出视角" if held else "视频生成轨迹终点",45)
    text(20,95,"同一场景的红框位置固定，局部按相同比例放大。所有优化组各更新 120 步。",28)
    for j,title in enumerate(labels):
        text(20+(w+16)*j,162,title,36,TEAL if j==len(labels)-2 else "#15304a")
    crops=[]
    for n in range(3):
        k,b,d,a,gen,hold=paths(n)
        i=hold[-1] if held else gen[-1]
        m=regions(d,i)["new"]
        x,y=box(m)
        top=230+n*715
        rot=np.degrees(np.arccos(np.clip((a["T"][i,:3,:3].trace()-1)/2,-1,1)))
        text(20,top,LABELS[n]+f"    第 {i} 帧    相对首帧旋转 {rot:.2f}°    新显露区占比 {m.mean():.1%}",29,TEAL)
        for j,g in enumerate(groups):
            left=20+(w+16)*j
            im=image(folder(n,g)/f"{i:02}.png")
            assert im.size==(w,h)
            page.paste(im,(left,top+51))
            draw.rectangle((left+x,top+51+y,left+x+159,top+51+y+119),outline=RED,width=3)
            cut=im.crop((x,y,x+160,y+120))
            crops.append(cut)
            l=left+56
            page.paste(cut.resize((400,300),Image.Resampling.LANCZOS),(l,top+384))
            draw.rectangle((l,top+384,l+399,top+683),outline=RED,width=2)
    page.save(OUT/(name+".jpg"),quality=94,subsampling=0)
    page.resize((width//2,1195),Image.Resampling.LANCZOS).save(OUT/(name+"_preview.jpg"),quality=88)
    mini,draw,text=canvas(20+len(groups)*288,844)
    for j,title in enumerate(labels):
        text(16+j*288,14,title,23,TEAL if j==len(groups)-2 else "#15304a")
    for n in range(3):
        top=52+n*263
        text(16,top,LABELS[n]+("    真实留出" if held else "    生成末帧"),20,TEAL)
        for j in range(len(groups)):
            l=16+j*288
            mini.paste(crops[n*len(groups)+j].resize((272,204),Image.Resampling.LANCZOS),(l,top+34))
            draw.rectangle((l,top+34,l+271,top+237),outline=RED,width=2)
    mini.save(OUT/(name+"_detail.jpg"),quality=91)


def summarize(g):
    rows=load(OUT/"held_views.csv")
    m=load(OUT/"held_scenes.csv")
    pairs=[]
    for ref in ["A","B","PC","Pair","T2"]:
        for area in ["full","visible","new","edge"]:
            for metric in ["psnr","ssim","lpips"]:
                rs={(r["scene"],r["group"]):float(r[metric]) for r in m if r["region"]==area and r["view"]=="held"}
                a=np.array([rs[paths(n)[0],g]-rs[paths(n)[0],ref] for n in range(3)])
                pairs.append(dict(pair=g+"-"+ref,region=area,metric=metric,delta=np.mean(a),
                          improved=int(np.sum(a<0 if metric=="lpips" else a>0)),scenes=len(a)))
    dump(OUT/"paired.csv",pairs)
    detail=[]
    for n in range(3):
        k,b,d,a,gen,held=paths(n)
        for j in held:
            mask=regions(d,j)["new"]
            x,y=box(mask)
            def crop(label):
                return np.asarray(image(folder(n,label)/f"{j:02}.png"),dtype=float)[y:y+120,x:x+160]
            gt=crop("GT")
            for method in ["A","B","T2","PC","Pair",g]:
                im=crop(method)
                detail.append(dict(scene=k,frame=j,x=x,y=y,width=160,height=120,group=method,
                                   psnr=10*np.log10(255**2/np.mean((gt-im)**2)),mae=np.mean(abs(gt-im))))
        assert len([r for r in rows if r["group"]==g and r["scene"]==k and r["view"]=="held" and r["region"]=="full"])==3
    dump(OUT/"crop.csv",detail)
    cost=[]
    for n in range(3):
        k,b,d,a,gen,held=paths(n)
        for f in [root/"results/structure15"/k/"depth.json",d/"B/stats.json",*sorted((R/k).glob("*/stats.json"))]:
            t=json.loads(f.read_text())
            cost.append(dict(scene=k,group=t.get("group","depth"),seconds=t["seconds"],peak=t["peak_alloc_MiB"],
                       steps=t.get("steps",t.get("updates",0)),added=t.get("added",0),moved=t.get("moved",0),
                       script=t.get("program",""),variant=t.get("variant","")))
        for name,file in [("points",pcdir(b)/"A.json"),("pc_video",pcdir(b)/"video/complete.json"),("video",b/"video/complete.json")]:
            t=json.loads(file.read_text())
            cost.append(dict(scene=k,group=name,seconds=t["seconds"],peak=t["peak_alloc_MiB"],
                       steps=0,added=0,moved=0,script="",variant=""))
    dump(OUT/"cost.csv",cost)
    for f in OUT.glob("*.csv"):
        assert len(load(f))>0


if __name__=="__main__":
    g=sys.argv[1]
    render_grid("holdout",["A","B",g,"GT"],["Flash3D","视频等权优化","本轮优化","同机位实拍"])
    render_grid("generated",["A","V","P","B",g,"GT"],["Flash3D","原条件视频","点云条件视频","视频等权优化","本轮优化","同机位实拍"],False)
    render_grid("controls",["B","PC","Pair","T2",g,"GT"],["原视频等权","点云视频等权","双视频等权","上轮 T2","本轮优化","同机位实拍"])
    summarize(g)
