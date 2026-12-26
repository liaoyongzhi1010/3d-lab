"""Render a standalone research diagram and chart from aggregate measurements only."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import csv,os
out=Path(__file__).resolve().parents[1]/"results/supervision-audit"
font=os.environ.get("CH4_FONT","/System/Library/Fonts/STHeiti Medium.ttc")
ink,sub,teal,amber,blue="#142e47","#445e74","#00756c","#ac4b14","#235493"
def canvas(w,h):
    global image,d
    image=Image.new("RGB",(w*2,h*2),"#f6f9fc")
    d=ImageDraw.Draw(image)
def label(x,y,msg,size,color=ink,center=False):
    d.text((2*x,2*y),msg,font=ImageFont.truetype(font,2*size),fill=color,anchor="mm" if center else "lm")
def box(x,y,w,h,title,desc,border=blue,fill="#ffffff"):
    d.rounded_rectangle((2*x,2*y,2*(x+w),2*(y+h)),radius=21,outline=border,fill=fill,width=3)
    label(x+w/2,y+h/2-15,title,22,border,True)
    label(x+w/2,y+h/2+17,desc,17,sub,True)
def arrow(pts,clr=sub):
    (x0,y0),(x,y)=pts[-2:]
    dx,dy=(x-x0)/max(abs(x-x0),abs(y-y0)),(y-y0)/max(abs(x-x0),abs(y-y0))
    d.line([(2*a,2*b) for a,b in pts],fill=clr,width=4)
    d.polygon([(x*2,y*2),((x-11*dx-6*dy)*2,(y-11*dy+6*dx)*2),((x-11*dx+6*dy)*2,(y-11*dy-6*dx)*2)],fill=clr)
def save(name):
    image.resize((image.width//2,image.height//2),Image.Resampling.LANCZOS).save(out/name)
canvas(1200,666)
label(38,44,"第四章   /   如何选择生成视频中的监督像素？",30)
label(1160-259,44,"候选方案   ·   待验证",20,amber)
box(38,108,207,90,"单张实拍","唯一真实输入")
box(298,108,226,90,"Flash3D","初始化场景高斯")
box(579,108,256,90,"固定轨迹渲染","保留原始粗渲染 A")
box(890,108,270,90,"ViewCrafter","生成一次，缓存视频 V")
for x,x2 in [(245,298),(524,579),(835,890)]:arrow([(x,153),(x2,153)])
box(298,258,537,100,"评估同机位的粗渲染 A","以输入图为参考，估计已有细节的可靠程度",teal,"#eaf7f4")
box(890,258,270,100,"评估视频 V","使用同一参考图和评分器",teal,"#eaf7f4")
arrow([(709,198),(709,258)]);arrow([(1025,198),(1025,258)])
arrow([(142,198),(142,308),(298,308)],teal)
arrow([(566,358),(566,389),(705,389),(705,414)],teal)
arrow([(1025,358),(1025,389),(754,389),(754,414)],teal)
box(298,414,862,97,"筛选视频监督   ·   只有视频质量可信且相对占优时才采用","分数不可比或证据不足时跳过。禁止使用目标实拍计算权重。",teal,"#eaf7f4")
box(298,553,419,90,"测试时优化整套 3DGS","原图全图损失 + 筛选后的视频损失")
box(777,553,383,90,"独立留出机位评估","整图、可见区与新显露区分别报告")
arrow([(507,511),(507,553)])
arrow([(142,308),(142,598),(298,598)],blue)
label(22,517,"保留原图监督",17,blue)
arrow([(717,598),(777,598)])
save("pipeline.png")
canvas(1190,592)
label(38,42,"高分像素是否能改善 Flash3D？",29)
label(38,88,"三个短轨迹验证场景，共 72 个生成机位。每种筛选方法都在同一批选中像素上对照实拍。",19,sub)
data={r["ranking"]:r for r in csv.DictReader((out/"averages.csv").open()) if r["area"]=="all" and r["scene"]=="macro"}
label(38,150,"每帧的选取方式",18,sub)
label(292,150,"平均绝对误差（0–255），越低越好",18,sub)
label(717,150,"●  Flash3D",17,blue)
label(853,150,"●  视频",17,amber)
label(980,150,"视频更准的占比",18,sub)
for i,(k,n) in enumerate([("all","所有像素"),("temporal","邻帧一致性最高 20%"),("existing_D","原方案 D 评分最高 20%"),("relative_flow","邻帧一致性优势最大 20%"),("disagreement","两者差异最大 20%")]):
    row=data[k]
    y=200+i*70
    label(38,y,n,18)
    for j,(f,c) in enumerate([("flash_MAE",blue),("video_MAE",amber)]):
        yy=y-11+22*j
        x=292+float(row[f])*13.2
        d.rounded_rectangle((584,yy*2-11,x*2,yy*2+11),radius=5,fill=c)
        label(x+10,yy,format(float(row[f]),".2f"),16,c)
    label(1045,y,format(float(row["video_better"]),".1%"),22,ink,True)
label(38,557,"同一画面里的低误差像素，往往也是初始渲染已经做得好的位置。这是二维诊断，三维效果仍需独立评估。",18,sub)
save("validation.png")
