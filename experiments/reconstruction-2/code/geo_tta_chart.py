"""Aggregate-only public results; a private inset for the two latest held-out cameras."""
import geo_tta_panels as q
from geo_tta_metrics import *
from PIL import ImageDraw
t=q.text
q.new(1510,739)
t(28,20,"全场景测试时优化   /   真实留出机位的分区结果",32,True)
t(28,80,"每个场景固定 3 个留出机位，逐机位计算后等权平均。首帧对照与视频监督使用相同初值、步数和学习率。",21)
data=list(csv.DictReader((reports/"holdout.csv").open()))
for i,s in enumerate(["场景与区域","监督方式","PSNR ↑","SSIM ↑","空间 LPIPS ↓","MAE ↓"]):
    t([28,346,672,888,1084,1350][i],137,s,22,True)
for j,(c,r) in enumerate([("open","new"),("sofa","new"),("open","visible"),("sofa","visible")]):
    y=181+128*j
    q.draw.rectangle((20,y-7,1489,y+110),fill="white" if j%2==0 else "#eaf0f8")
    t(28,y+16,q.names[c],22,True)
    t(28,y+58,("新显露区" if r=="new" else "可见区"),21,True,"#ad5a17" if r=="new" else "#007973")
    for a,(m,txt) in enumerate([("A","Flash3D 初值"),("source_only","只用真实首帧"),("geo","真实首帧 + 分区视频")]):
        row=next(v for v in data if v["case"]==c and v["region"]==r and v["model"]==m)
        for x,s in zip([346,672,888,1084,1350],[txt]+[format(float(row[u]),fmt) for u,fmt in [("psnr",".3f"),("ssim",".4f"),("spatial_lpips",".4f"),("mae",".2f")]]):
            t(x,y+2+36*a,s,21,a==2,"#006763" if a==2 else "#243954")
t(28,702,"两场景均为开发样本。区域由首图重投影定义，排除边界。空间 LPIPS 在全图提取特征，区域外邻近像素也会影响分数。",18)
q.page.save(reports/"summary.png")
q.new(1510,774)
t(24,22,"留出视角局部放大   /   只用首帧与加入视频监督的区别",30,True)
for i,s in enumerate(["Flash3D 初值","只用真实首帧","真实首帧 + 分区视频","同机位实拍"]):
    t(24+371*i,83,s,22,True)
for j,c in enumerate(cases):
    k,b,v,d=paths(c)
    i=cases[c][3][-1]
    y=127+323*j
    t(24,y,f"{q.names[c]}    /    第 {i} 帧（未参与优化）",20,True,"#006763")
    for n,folder in enumerate([b/"A",d/"source_only",d/"geo",refdir(c)]):
        x=24+371*n
        im=Image.open(folder/f"{i:02}.png").convert("RGB").crop((0,40,180,180))
        q.page.paste(im.resize((350,272),Image.Resampling.BICUBIC),(x,y+29))
        q.draw.rectangle((x,y+29,x+349,y+300),outline="#f12f42",width=2)
q.page.save(reports/"control.png")
