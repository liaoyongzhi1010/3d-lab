"""Three aligned panels and paired crops, using exactly the first kitchen run's boxes."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import numpy as np
import sys

old,new = map(Path,sys.argv[1:3])
font = "/System/Library/Fonts/STHeiti Medium.ttc"
boxes = [(369,91,508,210),(320,237,462,317)]
names = ["遮挡前生成","遮挡后生成","同机位实拍"]
red,ink,gray = "#ff2338","#122d46","#3e5a74"

def panel(w,h):
    global im,draw
    im = Image.new("RGB",(w,h),"#f5f7fa")
    draw = ImageDraw.Draw(im)

def text(x,y,s,size,color=ink):
    draw.text((x,y),s,fill=color,font=ImageFont.truetype(font,size))

def marked(rgb,x,y):
    im.paste(rgb,(x,y))
    for n,(a,b,c,d) in enumerate(boxes,1):
        draw.rectangle((x+a,y+b,x+c,y+d),outline=red,width=2)
        draw.rectangle((x+a-20,y+b,x+a,y+b+20),fill=red)
        text(x+a-15,y+b+1,str(n),16,"white")

def load(path):
    pic=Image.open(path).convert("RGB")
    assert pic.size==(512,320)
    return pic

images = [load(f/"video/70.png") for f in (old,new)]+[load(old/"GT/70.png")]
panel(1616,735)
text(20,13,"厨房   /   19.87°  ·  遮挡拉伸区域前后的生成结果",29)
text(1090,20,"ViewCrafter   /   第 70 帧机位   /   同轨迹、同种子",20,gray)
for j,rgb in enumerate(images):
    x=20+532*j
    text(x,64,names[j],24)
    marked(rgb,x,106)
    for n,(a,b,c,d) in enumerate(boxes):
        crop=rgb.crop((a+2,b+2,c-1,d-1))
        w=250
        h=round(crop.height*w/crop.width)
        xx=x+n*262
        text(xx,449,("①  右墙与窗户","②  桌沿与椅背")[n],19,gray)
        im.paste(crop.resize((w,h),Image.Resampling.LANCZOS),(xx,490))
im.save(new/"厨房-遮挡前后与实拍.png")
panel(1084,483)
for j,f in enumerate((old,new)):
    x=20+532*j
    text(x,19,["原始 Flash3D 粗渲染","遮挡后送入 ViewCrafter 的粗渲染"][j],22)
    im.paste(load(f/"A/70.png"),(x,66))
text(20,405,"黑色为与右边界连通的原图未覆盖区，占末帧 30.19%。遮罩外像素和真实首帧不变。",19,gray)
text(20,441,"仅展示生成模型的输入条件。",17,gray)
im.save(new/"厨房-粗渲染输入对照.png")
if len(sys.argv)>3:
    panel(1084,482)
    text(20,15,"厨房   /   19.87°  ·  生成帧与实拍的像素误差",25)
    for j,rgb in enumerate(images[:2]):
        x=20+532*j
        text(x,62,names[j],21)
        err=np.abs(np.float32(rgb)-np.float32(images[2])).mean(-1)
        u=np.clip(err/96,0,1)[...,None]
        colors=np.array([14,41,67])*(1-u)+np.array([255,219,126])*u
        marked(Image.fromarray(colors.astype("uint8")),x,99)
    text(20,438,"RGB 平均绝对误差（0–255）　深蓝为 0，亮黄为 96 及以上。两图使用同一色标。",18,gray)
    im.save(sys.argv[3])
