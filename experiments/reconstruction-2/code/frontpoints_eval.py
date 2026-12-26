"""Offline matched-camera validation only. Never used as a conditioning module."""
from frontpoints import cases,setup
import numpy as np, json, csv, sys, os
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import prepare as p
from gate import project,read
out=p.root/"results/frontpoints-validation"
out.mkdir(exist_ok=True)
titles={"hard":"厨房大转角","kitchen":"厨房小转角","sofa":"沙发与置物架","hall":"走廊与木栏"}
def label(draw,x,y,s,sz=20):
    f=ImageFont.truetype(str(p.root/"cache/priqa/sc.ttf"),sz)
    f.set_variation_by_axes([570])
    draw.text((x,y),s,font=f,anchor="lt",fill="#18314c")
def load(f):
    return np.asarray(Image.open(f).convert("RGB"))
def evalcase(case):
    k,base,d=setup(case)
    assert (d/"video/complete.json").exists()
    a=np.load(base/"poses.npz")
    r=a["T"][:,:3,:3]
    deg=np.degrees(np.arccos(np.clip((r.trace(axis1=1,axis2=2)-1)/2,-1,1)))
    depth=np.load(base/"depth_layers.npy")[0]
    src=read(base/"source.png")
    rows=[]
    # All previously available generated-camera RGB pairs. No held-out cameras here.
    gen=list(a["trajectory"])
    ref=p.root/"data/evaluation"
    if case=="hard":ref=ref/base.parent.name
    ref=ref/k
    for i in (gen[-1:] if case=="hard" else gen[1:]):
        name=f"{i:02}.png"
        _,seen,edge=project(src,depth,a["K"][0],a["K"][i],a["T"][i])
        masks=dict(new=(~seen)&(~edge),visible=seen&(~edge),boundary=edge,all=np.ones_like(edge))
        A,B,P,C=[load(folder/name) for folder in (base/"A",base/"video",d/"video",d/"A")]
        gt=load(ref/name)
        imgs=dict(flash=A,original=B,points=P)
        if case=="hard":
            for label1,ver in [("black","kitchen20-mask-v1"),("soft","kitchen20-soft50-v1")]:
                imgs[label1]=load(p.root/"results"/ver/k/"video"/name)
            for j,(left,top,right,bottom) in enumerate([(369,91,508,210),(320,237,462,317)]):
                rect=np.zeros_like(edge)
                rect[top:bottom+1,left:right+1]=True
                masks["box"+str(j+1)]=rect
        for region,m in masks.items():
            if not m.any():continue
            row=dict(case=case,scene=k,frame=int(i),rotation=round(float(deg[i]),4),region=region,pixels=int(m.sum()),fraction=round(float(m.mean()),6))
            for key,img in imgs.items():
                row[key]=round(float(np.abs(img[m].astype(float)-gt[m]).mean()),4)
            rows.append(row)
        if i==gen[-1]:
            # Largest concentration of unsupported pixels at a fixed window size, no RGB comparison.
            if case=="hard":boxes=[(369,91,508,210),(320,237,462,317)]
            else:
                import cv2
                acc=cv2.boxFilter(masks["new"].astype(np.float32),-1,(112,96),normalize=False,borderType=cv2.BORDER_CONSTANT)
                y,x=np.unravel_index(acc.argmax(),acc.shape)
                x,y=np.clip(x,56,456),np.clip(y,48,272)
                boxes=[(int(x-56),int(y-48),int(x+55),int(y+47))]
            page=Image.new("RGB",(1596,821),"#f6f8fc")
            draw=ImageDraw.Draw(page)
            label(draw,20,14,f"{titles[case]}    /    {deg[i]:.2f}°      第 {i} 帧     ·     新显露候选区内部占 {masks['new'].mean():.2%}",27)
            for j,(txt,img) in enumerate([("真实首帧",load(base/"source.png")),("Flash3D 渲染条件",A),("首图点云渲染条件",C),("同机位实拍",gt),("原条件生成",B),("点云条件生成",P)]):
                x,y=20+522*(j%3),62+375*(j//3)
                label(draw,x,y,txt,21)
                panel=Image.fromarray(img.copy())
                if j:
                    pen=ImageDraw.Draw(panel)
                    for box in boxes:pen.rectangle(box,outline="#ff273b",width=3)
                page.paste(panel,(x,y+31))
            page.save(out/(case+".png"))
            summary=[r for r in rows if r["frame"]==i]
            print(case,summary[0],summary[1],flush=True)
            meta={key:json.loads(path.read_text()) for key,path in [("condition",d/"A.json"),("baseline",base/"video/complete.json"),("points",d/"video/complete.json")]}
            meta.update(boxes=boxes,endpoint=summary)
            (out/(case+".json")).write_text(json.dumps(meta,indent=2))
    with (out/(case+".csv")).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
if __name__=="__main__": evalcase(sys.argv[1])
