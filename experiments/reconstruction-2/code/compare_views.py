"""Diagnostic panels at a preselected generated camera, validation only."""
import sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
base=Path(sys.argv[1])
scenes=[("34b0658a5c200cdf","客厅",(4,115,152,310)),("20d86cff490c0c42","走廊",(387,11,508,301)),("21e794f71e31becb","厨房",(407,80,509,311))]
font=lambda n: ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc",n)
paper=Image.new("RGB",(1600,1196),"#F3F5F6")
draw=ImageDraw.Draw(paper)
draw.text((16,12),"视角变化后，视频补出了什么？    /    验证集第 27 帧",fill="#132943",font=font(27))
for r,(scene,name,box) in enumerate(scenes):
    for c,(fn,txt) in enumerate([("A/27.png","Flash3D"),("video/27.png","ViewCrafter"),("27.png","同机位实拍 · 仅供核对")]):
        im=Image.open(base/scene/fn).convert("RGB")
        ImageDraw.Draw(im).rectangle(box,outline="#ff2137",width=3)
        x=16+528*c;y=90+366*r
        draw.text((x,y-32),name+"   /   "+txt,fill="#1c405f",font=font(20))
        paper.paste(im,(x,y))
paper.save(sys.argv[2])
