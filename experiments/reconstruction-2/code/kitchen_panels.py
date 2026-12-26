"""Compose aligned panels from saved RGBs without warping or color correction."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import sys

root = Path(sys.argv[1])
font = "/System/Library/Fonts/STHeiti Medium.ttc"
boxes = [(369,91,508,210),(320,237,462,317)]
names = ["Flash3D 初始渲染","ViewCrafter 视频末帧","局部补全后重新渲染","同机位实拍"]
groups = ["A","video","local","GT"]
ink,gray,red = "#122e43","#425c70","#ff2536"

def new(w,h):
    global panel,draw
    panel = Image.new("RGB",(w,h),"#f5f7fa")
    draw = ImageDraw.Draw(panel)

def label(x,y,text,size,color=ink):
    draw.text((x,y),text,fill=color,font=ImageFont.truetype(font,size))

def marked(img,x,y):
    panel.paste(img,(x,y))
    for n,(a,b,c,d) in enumerate(boxes,1):
        draw.rectangle((x+a,y+b,x+c,y+d),outline=red,width=2)
        draw.rectangle((x+a-19,y+b,x+a,y+b+19),fill=red)
        label(x+a-14,y+b+1,str(n),15,"white")

ims = [Image.open(root/g/"70.png").convert("RGB") for g in groups]
assert all(i.size==(512,320) for i in ims)
new(1084,832)
label(20,14,"厨房   /   19.87° 大视角对比",27)
label(706,21,"第 70 帧机位    ·    512 × 320    ·    单图输入",17,gray)
for n,im in enumerate(ims):
    x,y=20+(n%2)*532,90+(n//2)*366
    label(x,y-32,names[n],21)
    marked(im,x,y)
label(20,792,"①  右墙、挂钟与窗户                     ②  桌沿与椅背                     红框位置相同，实拍只用于评估。",18,gray)
panel.save(root/"厨房-四图红框.png")

new(1212,571)
label(20,15,"厨房   /   红框细节放大  2×",26)
for n,im in enumerate(ims):
    x=20+296*n
    label(x,74,names[n],19)
    for j,(a,b,c,d) in enumerate(boxes):
        part=im.crop((a+2,b+2,c-1,d-1))
        panel.paste(part.resize((part.width*2,part.height*2),Image.Resampling.LANCZOS),(x,110 if not j else 390))
label(20,48,"①  右墙与窗户",17,gray)
label(20,358,"②  桌沿与椅背",17,gray)
panel.save(root/"厨房-红框放大.png")

new(1616,1160)
label(20,14,"厨房   /   未参与生成与优化的三个机位",26)
for j,i in enumerate([62,68,69]):
    angle=np.load(root/"poses.npz")["rotation_deg"][i]
    for n in [0,2,3]:
        x,y=20+[0,2,3].index(n)*532,88+364*j
        label(x,y-31,f"{names[n]}    /    {i} 帧    ·    {angle:.2f}°",20)
        marked(Image.open(root/groups[n]/f"{i:02}.png"),x,y)
panel.save(root/"厨房-邻近留出机位.png")

if len(sys.argv)>2:
    new(1616,478)
    label(20,14,"厨房   /   19.87°   与实拍的逐像素 RGB 平均绝对误差",26)
    for n,im in enumerate(ims[:3]):
        x=20+532*n
        label(x,60,names[n],20)
        err=np.abs(np.float32(im)-np.float32(ims[-1])).mean(-1)
        u=np.clip(err/96,0,1)[...,None]
        rgb=np.array([14,41,67])*(1-u)+np.array([255,219,126])*u
        marked(Image.fromarray(rgb.astype("uint8")),x,94)
    label(20,435,"深蓝表示误差为 0，亮黄表示误差 ≥ 96（像素值范围 0–255）。三图使用同一色标。",18,gray)
    panel.save(sys.argv[2])
