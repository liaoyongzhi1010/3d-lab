"""Fixed kitchen ROI coordinates. Compose output, crops, conditions and public errors."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import sys

base,black,soft,public = map(Path,sys.argv[1:5])
roots = [base,black,soft]
names = ["不遮挡","黑色遮挡","软遮挡  50%","同机位实拍"]
boxes = [(369,91,508,210),(320,237,462,317)]
ink,gray,red = "#132e43","#415c70","#ff2034"
def new(w,h):
    global panel,draw
    panel = Image.new("RGB",(w,h),"#f5f7fa")
    draw = ImageDraw.Draw(panel)
def text(x,y,label,size,color=ink):
    font=ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc",size)
    draw.text((x,y),label,font=font,fill=color)
def marked(rgb,x,y):
    panel.paste(rgb,(x,y))
    for n,(a,b,c,d) in enumerate(boxes,1):
        draw.rectangle((x+a,y+b,x+c,y+d),outline=red,width=2)
        draw.rectangle((x+a-20,y+b,x+a,y+b+20),fill=red)
        text(x+a-15,y+b+1,str(n),16,"white")
def read(path):
    rgb=Image.open(path).convert("RGB")
    assert rgb.size==(512,320)
    return rgb

preds=[read(r/"video/70.png") for r in roots]
gt=read(base/"GT/70.png")
new(1084,840)
text(20,14,"厨房   /   19.87° 大视角生成对比",27)
text(620,22,"ViewCrafter    ·    第 70 帧机位    ·    同轨迹、同种子",17,gray)
for n,rgb in enumerate(preds+[gt]):
    x,y=20+(n%2)*532,94+(n//2)*368
    text(x,y-33,names[n],22)
    marked(rgb,x,y)
text(20,800,"①  右墙、挂钟与窗户              ②  桌沿与椅背              三种生成条件仅改变遮罩内的像素强度。",18,gray)
panel.save(soft/"厨房-三种遮挡条件与实拍.png")

new(1212,572)
text(20,14,"厨房   /   两处红框细节放大  2×",25)
text(20,51,"①  右墙与窗户",17,gray)
text(20,358,"②  桌沿与椅背",17,gray)
for n,rgb in enumerate(preds+[gt]):
    x=20+296*n
    text(x,77,names[n],19)
    for j,(a,b,c,d) in enumerate(boxes):
        patch=rgb.crop((a+2,b+2,c-1,d-1))
        panel.paste(patch.resize((patch.width*2,patch.height*2),Image.Resampling.LANCZOS),(x,110 if j==0 else 390))
panel.save(soft/"厨房-三种条件红框放大.png")

for errors in [False,True]:
    new(1616,478)
    text(20,14,"厨房   /   19.87°   "+("生成末帧与实拍的逐像素误差" if errors else "送入 ViewCrafter 的粗渲染条件"),26)
    for n,rgb in enumerate(preds):
        x=20+532*n
        text(x,60,names[n],20)
        if errors:
            u=np.clip(np.abs(np.float32(rgb)-np.float32(gt)).mean(-1)/96,0,1)[...,None]
            color=np.array([14,41,67])*(1-u)+np.array([255,219,126])*u
            marked(Image.fromarray(color.astype("uint8")),x,94)
        else:
            panel.paste(read(roots[n]/"A/70.png"),(x,94))
    text(20,435,"RGB 平均绝对误差（0–255）  ·  深蓝为 0，亮黄为 96 及以上。三图使用同一色标。" if errors else
         "右侧遮罩占画面 30.19%。从左到右，遮罩内分别保留 100%、0%、50% 的粗渲染 RGB 强度。",18,gray)
    panel.save(public if errors else soft/"厨房-三种粗渲染条件.png")
