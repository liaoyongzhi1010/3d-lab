"""Publish derived errors only. Use one scale for all RGB MAEs, without aligning to GT."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import cv2,sys
from pathlib import Path
p,out=map(Path,sys.argv[1:3])
def read(path):
    return np.asarray(Image.open(p/path).convert('RGB'),dtype="f")/255
def mae(a,b):
    e=np.abs(read(a)-read(b)).mean(2)
    return Image.fromarray(cv2.applyColorMap(np.uint8(np.minimum(e/.3,1)*255),cv2.COLORMAP_INFERNO)[:,:,::-1])
def text(x,y,s,size=19):
    draw.text((x,y),s,fill="#142539",font=ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc",size))
canvas=Image.new("RGB",(1084,1216),"#f6f7f9")
draw=ImageDraw.Draw(canvas)
text(20,12,"走廊   /   生成监督诊断与真实留出误差",26)
items=[("原始视频模型输出误差  ·  机位 27",mae("video/27.png","27.png")),
       ("D 可信度  ·  机位 27  ·  紫低黄高",Image.open(p/"gates/27.png"))]
items+=[(f"{g}  {title}  ·  留出 26",mae(f"{g}/26.png","26.png")) for g,title in zip("ABCD",["初始","等权","固定分区","门控"])]
for idx,(title,im) in enumerate(items):
    y=90+366*(idx//2);x=20+532*(idx%2)
    text(x,y-32,title)
    for b in [(40,172,142,316),(384,6,508,316)]:
        ImageDraw.Draw(im).rectangle(b,outline="#ff2938",width=3)
    canvas.paste(im,(x,y))
text(20,1168,"误差图使用相同色标，黑色为 0，亮黄色为 RGB 平均绝对误差 ≥ 0.30。红框标出栏杆和右门。",17)
canvas.save(out/"errors.png")
