"""Offline fixed-crop comparison sheets, without RGB enhancement."""
from pathlib import Path
import json,sys,math
import numpy as np
from PIL import Image, ImageDraw
from region500_panels import image,canvas,RED,TEAL
from region500_metrics import dump,load
from wide15_eval import regions
from extend_report import box
from final_tracks import test as names,paths,reports as rep,root
from extend_inputs import pcdir

idx=list(map(int,(rep/"chosen.txt").read_text().split()))
folder=rep/"img"
folder.mkdir(exist_ok=True)
def save(page,name):
    page.save(folder/(name+".jpg"),quality=94,subsampling=0)

def shots(n,i,g):
    k,b,d,a,gen,held=paths(n)
    fn=f"{i:02}.png"
    if g=="src":return image(b/"source.png")
    if g=="depth":return image(b/"front.png")
    if g=="A":return image(b/"A"/fn)
    if g=="GT":
        assert i in held
        return image(root/"data/evaluation/single15"/k/fn)
    if g in ("PC","points"):
        assert i in gen
        return image(pcdir(b)/("video" if g=="PC" else "A")/fn)
    if g=="mask":
        masks=regions(d,i)
        dat=np.zeros((320,512,3),np.uint8)
        for x,c in [("visible",[41,105,139]),("new",[248,176,66]),("edge",[233,240,242])]:dat[masks[x]]=c
        return Image.fromarray(dat)
    if g=="weights":
        masks=regions(d,i)
        with np.load(b/"single/maps"/f"{i:02}.npz") as maps:
            s=np.where(masks["visible"],maps["src"],maps["nei"])
            s[masks["edge"]]=0.
            import cv2
            return Image.fromarray(cv2.applyColorMap(np.uint8(255*s),cv2.COLORMAP_VIRIDIS)[:,:,::-1])
    return image(b/"single"/(g+"_"+level)/fn)

def cam(n,i):
    k,b,d,a,gen,held=paths(n)
    angle=np.degrees(np.arccos(np.clip((np.trace(a["T"][i,:3,:3])-1)/2,-1,1)))
    mask=regions(d,i)["new"]
    return angle,mask.mean(),box(mask)

def audit():
    rows=[]
    sheet,draw,text=canvas(1432,85+len(idx)*185)
    for j,v in enumerate(["输入首帧","首层深度","Flash3D","几何分区"]):text(225+j*300,20,v,24,TEAL)
    for j,n in enumerate(idx):
        k,b,d,a,gen,held=paths(n)
        info=json.loads((b/"A.json").read_text())
        for i in held:
            angle,pct,(x,y)=cam(n,i)
            rows.append(dict(id=j+1,scene=k,label=names[n][3],frame=i,angle=angle,coverage=pct,crop_x=x,crop_y=y,
                landmarks=info["landmarks"],scale=info["scale"],log_depth_med=info["log_depth_med"],gaussians=info["gaussians"]))
        top=69+j*185
        text(14,top+25,f"{j+1:02}  {names[n][3]}",22)
        text(14,top+75,f"{angle:.1f}°",20,TEAL)
        text(14,top+110,f"新显露 {pct:.1%}",18)
        for col,g in enumerate(["src","depth","A","mask"]):
            sheet.paste(shots(n,i,g).resize((280,175),Image.Resampling.LANCZOS),(225+300*col,top))
    dump(rep/"cameras.csv",rows)
    save(sheet,"cohort")

def pair(n,j):
    k,b,d,a,gen,held=paths(n)
    columns=["A","B","C","D","GT"]
    titles=["Flash3D","视频等权","固定分区","区域门控","同机位实拍"]
    first,pen,text=canvas(1540,111+3*430)
    text(16,14,f"{j:02}   {names[n][3]}    三个留出机位",27,TEAL)
    for col,title in enumerate(titles):text(15+304*col,65,title,23)
    for r,i in enumerate(held):
        angle,pct,(x,y)=cam(n,i)
        top=107+r*430
        text(17,top,f"第 {i} 帧      转角 {angle:.1f}°      新显露内部 {pct:.1%}",19,TEAL)
        for col,g in enumerate(columns):
            im=shots(n,i,g)
            l=15+304*col
            t=top+30
            first.paste(im.resize((288,180),Image.Resampling.LANCZOS),(l,t))
            pen.rectangle((l+x*.5625,t+y*.5625,l+(x+159)*.5625,t+(y+119)*.5625),outline=RED,width=2)
            crop=im.crop((x,y,x+160,y+120))
            first.paste(crop.resize((264,198),Image.Resampling.LANCZOS),(l+12,t+189))
            pen.rectangle((l+12,t+189,l+275,t+386),outline=RED,width=2)
    save(first,f"all{j:02}")
    i=held[-1]
    angle,pct,(x,y)=cam(n,i)
    page,pen,text=canvas(1548,750)
    for col,(g,title) in enumerate(zip(["A","B","D","GT"],["初始场景","视频等权","区域门控","同机位实拍"])):
        l=14+384*col
        text(l,16,title,30,TEAL if g=="D" else "#173550")
        im=shots(n,i,g)
        page.paste(im.resize((368,230),Image.Resampling.LANCZOS),(l,74))
        pen.rectangle((l+x*368/512,74+y*230/320,l+(x+159)*368/512,74+(y+119)*230/320),outline=RED,width=4)
        page.paste(im.crop((x,y,x+160,y+120)).resize((368,276),Image.Resampling.LANCZOS),(l,322))
        pen.rectangle((l,322,l+367,597),outline=RED,width=3)
    text(16,626,f"{j:02}   {names[n][3]}     第 {i} 帧     转角 {angle:.1f}°     新显露内部 {pct:.1%}",29)
    text(16,692,"所有列采用相同的红框位置与放大比例。",25,TEAL)
    save(page,f"case{j:02}")
    i=gen[-1]
    tri,pen,text=canvas(1548,610)
    for m,g in enumerate(["src","points","PC","D","A","mask","weights","Prior"]):
        label=["真实首帧","点云条件","生成视频末帧","门控优化渲染","初始渲染","可见性分区","区域内可信度","无视频对照"][m]
        l=14+384*(m%4)
        t=15+300*(m//4)
        text(l,t,label,28,TEAL if m in [2,3] else "#173550")
        tri.paste(shots(n,i,g).resize((368,230),Image.Resampling.LANCZOS),(l,t+48))
    save(tri,f"process{j:02}")

def overview():
    rs=load(rep/"held_test_scenes.csv")
    main=[r for r in rs if r["region"]=="new" and r["view"]=="held"]
    table=[]
    for j,n in enumerate(idx,1):
        data={r["group"].split("_")[0]:r for r in main if r["scene"]==names[n][0]}
        vals=dict(id=j,scene=names[n][0],label=names[n][3])
        for g in ("A","B","C","D","Prior"):
            for m in ("psnr","ssim","lpips"):vals[g+"_"+m]=float(data[g][m])
        for g in ("A","B","C","Prior"):
            for m in ("psnr","ssim","lpips"):
                vals["vs"+g+"_"+m]=round(vals["D_"+m]-vals[g+"_"+m],7)
        table.append(vals)
    dump(rep/"per_scene.csv",table)
    for page_id in range(2):
        page,pen,text=canvas(1480,74+5*257)
        for col,label in enumerate(["Flash3D","视频等权","区域门控","同机位实拍"]):
            text(220+312*col,18,label,24,TEAL if col==2 else "#173550")
        for r in range(5):
            j=page_id*5+r
            n=idx[j]
            i=paths(n)[5][-1]
            angle,pct,(x,y)=cam(n,i)
            t=70+r*257
            text(12,t+24,f"{j+1:02}  {names[n][3]}",21)
            text(12,t+76,f"{angle:.1f}°",21,TEAL)
            text(12,t+117,f"新显露 {pct:.1%}",18)
            for col,g in enumerate(["A","B","D","GT"]):
                l=220+312*col
                im=shots(n,i,g).crop((x,y,x+160,y+120))
                page.paste(im.resize((300,225),Image.Resampling.LANCZOS),(l,t))
                pen.rectangle((l,t,l+299,t+224),outline=RED,width=2)
        save(page,f"overview{page_id+1}")

if __name__=="__main__":
    if sys.argv[1]=="audit":audit()
    else:
        level=(rep/"level.txt").read_text().strip()
        for j,n in enumerate(idx,1):pair(n,j)
        overview()
