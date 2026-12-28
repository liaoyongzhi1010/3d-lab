"""Compare the exact same frame, then check approximate edge positions offline."""
import numpy as np
from PIL import Image
from bar_edge_review import (d, gen, held, out, native, warp, narrow, methods,
                             labels, frame, canvas, RED, TEAL, dump)

def sheet():
    last=gen[-1]
    page,pen,text=canvas(1272,1305)
    text(20,16,"吧台厨房    右侧玻璃门框",30,TEAL)
    text(724,24,"第 36 帧    14.9°    生成轨迹终点    同机位对照",20)
    for j,(g,label) in enumerate([("A","Flash3D  初始渲染"),("PC","ViewCrafter  点云条件帧"),
            ("GT","同机位实拍"),(native,"①  逐帧监督"),(warp,"②  跨视角对齐"),(narrow,"③  对齐＋收窄高斯")]):
        l=20+(j%3)*416
        t=70+(j//3)*620
        text(l,t,label,22,TEAL if j>=3 else "#173550")
        im=frame(g,last)
        t+=35
        page.paste(im.resize((400,250),Image.Resampling.LANCZOS),(l,t))
        pen.rectangle((l+275,t+56,l+399,t+149),outline=RED,width=3)
        t+=260
        page.paste(im.crop((352,72,512,192)).resize((400,300),Image.Resampling.LANCZOS),(l,t))
        pen.rectangle((l,t,l+399,t+299),outline=RED,width=2)
    page.save(out/"comparison.png")

def position():
    # A diagnostic of the dominant dark-to-light transition, not a landmark annotation.
    rows=[]
    for i in [gen[-1]]+held:
        for g in methods+(["PC"] if i==gen[-1] else [])+["GT"]:
            im=np.asarray(frame(g,i).convert("L"),dtype=np.float32)
            y=np.arange(96,176)
            step=im[y,442:511]-im[y,438:507]
            x=step.argmax(1)+440
            rise=step.max(1)
            ok=rise>=15
            rows.append(dict(frame=i,group=g,rows=len(y),supported=int(ok.sum()),
                             median_x=float(np.median(x[ok])) if ok.sum()>=40 else "",
                             median_rise=float(np.median(rise))))
    dump(out/"stripe.csv",rows)

def before_after():
    page,pen,text=canvas(1256,1000)
    text(16,12,"吧台厨房    第 36 帧    增密前后与优化结果",26,TEAL)
    for j,h in enumerate(["Flash3D","增密后 · 第 0 步","第 120 步","同机位实拍"]):
        text(14+j*312,61,h,22)
    for r,g in enumerate([native,warp,narrow]):
        t=105+r*293
        text(14,t,labels[g],21,TEAL)
        for j,im in enumerate([frame("A",36),Image.open(d/g/"initial.png").convert("RGB"),
                               frame(g,36),frame("GT",36)]):
            x=14+j*312
            page.paste(im.crop((352,72,512,192)).resize((296,222),Image.Resampling.LANCZOS),(x,t+35))
            pen.rectangle((x,t+35,x+295,t+256),outline=RED,width=2)
    page.save(out/"steps.png")

if __name__=="__main__":
    sheet()
    position()
    before_after()
