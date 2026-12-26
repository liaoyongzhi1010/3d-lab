"""Show the real inputs and the frozen supervision map, without target photographs."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
base, soft, save = map(Path,sys.argv[1:4])
a=np.load(base/"gates/70.npz")
seen=a["seen"] & ~a["edge"]
new=(~a["seen"]) & ~a["edge"]
edge=a["edge"]
assert np.array_equal(new,a["local"]>0) and (seen|new|edge).all()
print("visible, uncovered, boundary:",*[round(100*x.mean(),3) for x in (seen,new,edge)])
s=Image.new("RGB",(1296,793),"#f4f7fa")
draw=ImageDraw.Draw(s)
ink="#122d44"
def label(x,y,t,size,c=ink):
    draw.text((x,y),t,font=ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc",size),fill=c)
def rgb(p):return Image.open(p).convert("RGB")
def pic(x,y,i,w):s.paste(i.resize((w,w*5//8),Image.Resampling.LANCZOS),(x,y))
label(24,16,"厨房   /   测试时优化一套 3D 高斯",30)
label(940,24,"第 70 帧机位   ·   19.87°   ·   512 × 320",18)
for n,(t,f) in enumerate([("1   唯一真实输入  ·  0°",base/"source.png"),("2   Flash3D 粗渲染",base/"A/70.png"),("3   50% 软遮挡后生成的视频帧",soft/"video/70.png")]):
    x=24+424*n
    label(x,79,t,21)
    pic(x,114,rgb(f),400)
label(24,393,"4   按原图的深度投影划分监督区域",23)
src=np.float32(rgb(base/"A/70.png"))
for mask,c in [(seen,[37,128,167]),(new,[240,141,35]),(edge,[173,175,185])]:
    src[mask]=.45*src[mask]+.55*np.array(c)
pic(24,435,Image.fromarray(np.uint8(src)),512)
for j,(name,m,c,note) in enumerate([("原图可见区",seen,"#176b96","不使用生成像素，保留原图全图监督。"),("新显露候选区",new,"#ad5400","只在这里用生成帧计算视频损失。"),("边界与深度突变区",edge,"#5e6879","不使用视频监督，单独排除。")]):
    y=432+j*78
    label(571,y,f"{name}   {100*m.mean():.2f}%",21,c)
    label(571,y+31,note,18)
draw.line((570,675,1260,675),fill="#c8d3df",width=2)
label(571,695,"5   更新整套高斯参数，固定相机、网络与高斯数量",22)
label(571,731,"在真实留出机位分区比较优化前后误差，实拍仅用于评估。",18)
s.save(save)
