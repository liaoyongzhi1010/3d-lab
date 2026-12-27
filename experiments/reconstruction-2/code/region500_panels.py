"""Review-only RGB panels. No evaluation photos are read by the training pipeline."""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from region500 import ROOT, OUT, info, TEST, DEV, PREV, p
from geo_tta_metrics import refdir

OUT.mkdir(parents=True,exist_ok=True)
INK = "#15304a"
TEAL = "#006a66"
RED = "#ec2741"


def canvas(w,h):
    page = Image.new("RGB",(w,h),"#f8fafc")
    pen = ImageDraw.Draw(page)
    def text(x,y,s,size=25,color=INK):
        font = ImageFont.truetype(str(p.root/"cache/priqa/sc.ttf"),size)
        font.set_variation_by_axes([590])
        pen.text((x,y),s,font=font,anchor="lt",fill=color)
    return page,pen,text


def image(f):
    return Image.open(f).convert("RGB")


def comparison(mode):
    dev = mode in ["dev","end"]
    endpoint = mode=="end"
    cols = ["Flash3D","整帧等权","可见区降权","降权＋初始约束","实拍"]
    if endpoint:
        cols.insert(1,"生成帧")
    if mode=="pilot":
        cols = ["Flash3D","整帧等权","固定分区","可信度门控","实拍"]
    w = 304
    page,draw,text = canvas(len(cols)*(w+12)+26,1054)
    title = "开发场景" if dev else "固定测试场景"
    text(18,17,title+"    "+("生成轨迹终点" if endpoint else "真实留出视角"),31)
    text(940,23,("120" if mode=="pilot" else "500")+" 步    红框下方为局部放大",23)
    for j,col in enumerate(cols):
        text(18+(w+12)*j,75,col,24)
    for row,c in enumerate(["sofa","open"] if dev else (TEST[7:9] if mode=="cases" else [TEST[0],TEST[-1]])):
        k,b,v,held,end = info(c)
        i = end if endpoint else held[-1]
        folder = ROOT/c
        gt = refdir(c) if dev else p.data/"evaluation"/k
        dirs = [b/"A",PREV/c/"B/500" if dev else folder/"B/500",folder/"V/500",folder/"P/500",gt]
        if endpoint:
            dirs.insert(1,v)
        if mode=="pilot":
            dirs = [b/"A",b/"B",b/"C",b/"D",gt]
        if dev:
            box = (0,58,160,178) if c=="sofa" else (0,62,160,182)
            label = "沙发左墙" if c=="sofa" else "厨房窗框"
        else:
            m = np.load(folder/f"{i:02}.npz")
            region = (~m["seen"]&~m["edge"]).astype(float)
            # The same geometry-only criterion, fixed before scoring.
            y,x = max(((y,x) for y in range(0,201,10) for x in range(0,353,8)),
                      key=lambda v:region[v[0]:v[0]+120,v[1]:v[1]+160].sum())
            box = (x,y,x+160,y+120)
            label = f"测试序号 {TEST.index(c)+1:02}" + "    "+k
        y = 118+row*465
        text(18,y,label+f"    第 {i} 帧",22,TEAL)
        for j,d in enumerate(dirs):
            im = image(d/f"{i:02}.png")
            x = 18+j*(w+12)
            patch = im.crop(box).resize((w,228),Image.Resampling.BICUBIC)
            l,t,r,bm = box
            ImageDraw.Draw(im).rectangle((l,t,r-1,bm-1),outline=RED,width=4)
            page.paste(im.resize((w,190),Image.Resampling.LANCZOS),(x,y+32))
            page.paste(patch,(x,y+230))
            draw.rectangle((x,y+230,x+w-1,y+457),outline=RED,width=2)
    page.save(OUT/(mode+".jpg"),quality=92,subsampling=0)


def maps():
    page,draw,text = canvas(1600,616)
    for j,s in enumerate(["真实首帧","前表面深度","Flash3D 粗渲染","视频生成","可见性分区"]):
        text(15+316*j,16,s,26)
    for row,c in enumerate(["sofa","open"]):
        k,b,v,held,end = info(c)
        a = np.load(ROOT/c/f"{end:02}.npz")
        rgb = np.full((320,512,3),[14,124,129],dtype=np.uint8)
        rgb[~a["seen"]] = [238,154,48]
        rgb[a["edge"]] = [63,61,92]
        ims = [image(b/"source.png"),image(b/"front.png"),image(b/"A"/f"{end:02}.png"),
               image(v/f"{end:02}.png"),Image.fromarray(rgb)]
        y = 67+row*243
        text(15,y,("沙发" if row==0 else "厨房")+f"    轨迹终点第 {end} 帧",22,TEAL)
        for j,im in enumerate(ims):
            page.paste(im.resize((304,190),Image.Resampling.LANCZOS),(15+316*j,y+33))
    for j,(s,color) in enumerate([("可见内部","#0e7c81"),("新显露候选内部","#ee9a30"),("边界","#3f3d5c")]):
        x = 16+300*j
        draw.rectangle((x,567,x+23,590),fill=color)
        text(x+36,566,s,23)
    text(992,568,"前表面深度由近至远从亮变暗",21)
    page.save(OUT/"maps.jpg",quality=90,subsampling=0)


if __name__=="__main__":
    for mode in sys.argv[1:]:
        if mode=="maps":
            maps()
        else:
            comparison(mode)
