"""Fixed crop review. Generate on the remote CPU only. Do not publish RGB."""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from geo_tta_metrics import refdir, cases, paths, p
from rgb_percept import ROOT, CHECKPOINTS

NAMES = {"open":"开放式厨房", "sofa":"沙发与置物架"}
LABELS = {"A":"Flash3D", "V":"ViewCrafter 生成帧", "B":"L1 + SSIM",
          "C":"LPIPS", "D":"L1 + LPIPS", "GT":"同机位实拍"}


def panels(step, endpoint=False, index=-1):
    columns = ["A", "B", "C", "D", "GT"]
    if endpoint:
        columns.insert(1, "V")
    w = 320
    dx = w + 14
    page = Image.new("RGB",(len(columns)*dx+26,1194),"#f5f8fc")
    draw = ImageDraw.Draw(page)

    def label(x,y,s,size=20,color="#13324d"):
        font = ImageFont.truetype(str(p.root/"cache/priqa/sc.ttf"),size)
        font.set_variation_by_axes([610])
        draw.text((x,y),s,font=font,anchor="lt",fill=color)

    title = "生成轨迹终点" if endpoint else "真实留出视角"
    label(20,18,f"{title}    /    整帧视频监督    ·    {step} 步",30)
    note = "终点生成帧参与优化，实拍只用于核验。" if endpoint else "这些机位未进入视频或优化，实拍只用于核验。"
    label(863,28,note,20)
    for j,m in enumerate(columns):
        label(20+dx*j,78,LABELS[m],23)
    for row,c in enumerate(cases):
        _,base,variant,_ = paths(c)
        held,end,box = cases[c][3:6]
        i = end if endpoint else held[index]
        if not endpoint:
            box = (0,40,179,179)
        T = np.load(base/"poses.npz")["T"]
        angle = np.degrees(np.arccos(np.clip((T[i,:3,:3].trace()-1)/2,-1,1)))
        y = 124+row*519
        label(20,y,f"{NAMES[c]}    /    第 {i} 帧    ·    相对旋转 {angle:.2f}°",20,"#00766c")
        folders = {"A":base/"A","V":variant/"video","GT":refdir(c)}
        for j,m in enumerate(columns):
            folder = folders.get(m, ROOT/c/m/str(step))
            x = 20+dx*j
            im = Image.open(folder/f"{i:02}.png").convert("RGB")
            l,t,r,b = box
            crop = im.crop((l,t,r+1,b+1))
            ImageDraw.Draw(im).rectangle(box,outline="#ff2734",width=3)
            page.paste(im.resize((w,200),Image.Resampling.LANCZOS),(x,y+32))
            h = round((b-t+1)*w/(r-l+1))
            page.paste(crop.resize((w,h),Image.Resampling.BICUBIC),(x,y+240))
            draw.rectangle((x,y+240,x+w-1,y+239+h),outline="#ef2f42",width=2)
    name = "endpoint" if endpoint else f"held-{index+1}"
    page.save(ROOT/"reports"/str(step)/(name+".jpg"),quality=95,subsampling=0)


if __name__=="__main__":
    n = int(sys.argv[1])
    assert n in CHECKPOINTS
    panels(n,endpoint=True)
    for j in range(3):
        panels(n,index=j)
