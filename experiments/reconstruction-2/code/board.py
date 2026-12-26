"""Evaluation-only figure for the hall. No registration or image correction."""
import sys,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image, ImageDraw, ImageFont
p=Path(sys.argv[1])
font="/System/Library/Fonts/STHeiti Medium.ttc"
def label(size):
    return ImageFont.truetype(font,size)
panels=[["真实输入  ·  00","前表面深度  ·  亮近暗远","原位渲染  ·  A"],["粗渲染  ·  09","粗渲染  ·  18","粗渲染  ·  26"],["真实留出  ·  09","真实留出  ·  18","真实留出  ·  26"]]
paths=[["source.png","front.png","A/00.png"],["A/09.png","A/18.png","A/26.png"],["09.png","18.png","26.png"]]
boxes=[[(78,167,165,312),(358,10,429,298)],[(64,169,157,314),(363,12,458,300)],[(45,173,145,315),(381,12,508,302)]]
canvas=Image.new("RGB",(1600,1196),"#f5f6f7")
draw=ImageDraw.Draw(canvas)
draw.text((16,10),"RealEstate10K   /   20d86cff490c0c42     ·     Flash3D 单图初始化",font=label(25),fill="#142539")
for r,row in enumerate(paths):
    for c,path in enumerate(row):
        im=Image.open(p/path).convert("RGB")
        x=16+c*528
        y=86+r*366
        if r:
            for b in boxes[c]:ImageDraw.Draw(im).rectangle(b,outline="#f82232",width=3)
        canvas.paste(im,(x,y))
        draw.text((x,y-32),panels[r][c],font=label(20),fill="#12334f")
canvas.save(p/"A_compare.png")
for i in ["00","09","18","26"]:
    a=cv2.imread(str(p/"A"/(i+".png")),0)
    b=cv2.imread(str(p/("source.png" if i=="00" else i+".png")),0)
    mask=np.zeros_like(a);mask[30:290,168:340]=255
    u=cv2.goodFeaturesToTrack(a,120,.005,5,mask=mask)
    v,s,_=cv2.calcOpticalFlowPyrLK(a,b,u,None,winSize=(15,15),maxLevel=2)
    w,t,_=cv2.calcOpticalFlowPyrLK(b,a,v,None,winSize=(15,15),maxLevel=2)
    keep=(s*t>0).ravel()&(np.linalg.norm(w-u,axis=2).ravel()<1)
    motion=(v-u)[keep,0]
    print(i,len(motion),np.median(motion,0),np.percentile(np.linalg.norm(motion,axis=1),[50,90]))
