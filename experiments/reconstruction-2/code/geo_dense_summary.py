from geo_dense_panels import *
import geo_dense_panels as board
def summary():
    page(1520,1090)
    label(24,20,"真实留出视角    /    增密和视频监督方式对照",32)
    label(24,77,"每场景取 3 个未参与优化的机位等权平均。蓝色行使用全部 24 张生成图，其他优化行复用同一批帧和顺序。",21,False)
    data=list(csv.DictReader((reports/"holdout.csv").open()))
    for x,s in zip([28,345,725,919,1100,1360],["场景及区域","优化方法","PSNR ↑","SSIM ↑","空间 LPIPS ↓","MAE ↓"]):label(x,139,s,22)
    methods=[("A","Flash3D 初值"),("geo","分区监督 · 固定"),("dense","分区监督 · 增密"),("direct","整帧监督 · 固定"),("direct_dense","整帧监督 · 增密"),("all24","全部 24 帧 · 固定")]
    for j,(c,r) in enumerate([("open","new"),("sofa","new"),("open","visible"),("sofa","visible")]):
        y=185+210*j
        board.g.rectangle((19,y-6,1499,y+192),fill="white" if j%2==0 else "#eaf0f8")
        label(30,y+48,names[c],23)
        label(30,y+90,"新显露区" if r=="new" else "可见区",22,True,"#aa531d" if r=="new" else "#007469")
        for n,(u,txt) in enumerate(methods):
            row=next(v for v in data if v["case"]==c and v["region"]==r and v["model"]==u)
            for x,s in zip([345,725,919,1100,1360],[txt]+[format(float(row[w]),fmt) for w,fmt in [("psnr",".3f"),("ssim",".4f"),("spatial_lpips",".4f"),("mae",".2f")]]):
                label(x,y+32*n,s,20,u=="all24","#1266ac" if u=="all24" else "#1f354d")
    label(25,1040,"可见与新显露区域均排除边界。空间 LPIPS 在全图提取特征，分区均值可能受邻近区域影响。",19,False)
    board.z.save(reports/"summary.png")
def simple():
    page(1600,1115)
    label(22,20,"直接用全部生成帧监督   /   未参与优化的真实机位",30)
    for j,s in enumerate(["Flash3D","固定高斯 · 分区监督","固定高斯 · 全部 24 帧","同机位实拍"]):
        label(22+393*j,77,s,22)
    for n,c in enumerate(cases):
        k,d,r=folders(c)
        i=cases[c][3][-1]
        y=125+n*494
        label(22,y,names[c]+f"   /   第 {i} 帧",19,True,"#00766c")
        for j,folder in enumerate([d/"A",d/"geo",r/"all24/geo",refdir(c)]):
            x=22+393*j
            im=Image.open(folder/f"{i:02}.png").convert("RGB")
            box=(0,40,179,179)
            crop=im.crop((0,40,180,180))
            ImageDraw.Draw(im).rectangle(box,outline="#ff2339",width=3)
            board.z.paste(im.resize((379,237),Image.Resampling.LANCZOS),(x,y+30))
            board.z.paste(crop.resize((270,210),Image.Resampling.BICUBIC),(x+54,y+274))
            board.g.rectangle((x+54,y+274,x+323,y+483),outline="#f22a3d",width=2)
    board.z.save(reports/"simple.jpg",quality=96)
if __name__=="__main__":
    summary()
    simple()
