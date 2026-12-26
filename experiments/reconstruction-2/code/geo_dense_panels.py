"""RGB figures only for local review. Fixed red boxes. No synthetic holdout video."""
from geo_dense_metrics import *
from PIL import Image,ImageDraw,ImageFont
names=dict(open="开放式厨房",sofa="沙发与置物架")
def page(w,h):
    global z,g
    z=Image.new("RGB",(w,h),"#f5f8fc")
    g=ImageDraw.Draw(z)
def label(x,y,s,size=21,bold=True,color="#153452"):
    font=ImageFont.truetype(str(p.root/"cache/priqa/sc.ttf"),size)
    font.set_variation_by_axes([640 if bold else 450])
    g.text((x,y),s,font=font,anchor="lt",fill=color)
def panels(mode):
    main=mode!="holdout"
    full=mode=="direct"
    page(1820,1220 if main else 1160)
    heading={"geo":"新显露区增密   /   视频只监督新显露区","direct":"新显露区增密   /   视频直接监督整帧","holdout":"真实留出视角   /   分区监督和整帧监督"}[mode]
    label(20,17,heading,31)
    label(1050,25,"此机位使用了生成帧监督，实拍仅作核验。" if main else "这些机位没有进入生成视频或优化，实拍仅作核验。",20,False)
    heads=["Flash3D","ViewCrafter 视频帧","固定高斯优化","增密后优化","同机位实拍"] if main else ["Flash3D","分区监督 · 固定高斯","分区监督 · 增密","整帧监督 · 增密","同机位实拍"]
    for j,s in enumerate(heads):label(20+j*358,78,s,23)
    for n,c in enumerate(cases):
        k,d,r=folders(c)
        held,end,box=cases[c][3:6]
        i=end if main else held[-1]
        cams=np.load(d/"poses.npz")
        angle=np.degrees(np.arccos(np.clip((cams["T"][i,:3,:3].trace()-1)/2,-1,1)))
        f=f"{i:02}.png"
        stat=json.loads((r/"seed.json").read_text())
        y=129+n*(542 if main else 514)
        label(20,y,names[c]+f"   /   第 {i} 帧    ·    {angle:.2f}°    ·    442,368 → {stat['total']:,} 个高斯    ·    新增 {stat['new']:,} 个",20,True,"#00766c")
        folders1=[d/"A",d/"video",r/"direct/geo" if full else d/"geo",r/("direct_dense" if full else "dense")/"geo",refdir(c)] if main else [d/"A",d/"geo",r/"dense/geo",r/"direct_dense/geo",refdir(c)]
        for j,folder in enumerate(folders1):
            x=20+358*j
            im=Image.open(folder/f).convert("RGB")
            l,t,rr,bb=box if main else (0,40,179,179)
            rect=im.crop((l,t,rr+1,bb+1))
            ImageDraw.Draw(im).rectangle((l,t,rr,bb),outline="#ff2734",width=3)
            z.paste(im.resize((346,216),Image.Resampling.LANCZOS),(x,y+33))
            h=276 if main else 250
            x+=12
            z.paste(rect.resize((322,h),Image.Resampling.BICUBIC),(x,y+259))
            g.rectangle((x,y+259,x+321,y+258+h),outline="#ed3548",width=2)
    z.save(reports/(mode+".png"))
def grid():
    page(1588,6*312+118)
    label(20,17,"6 个真实留出机位   /   同一场景，固定高斯与增密对照",30)
    for i,s in enumerate(["Flash3D","分区 · 固定","分区 · 增密","整帧 · 固定","整帧 · 增密","同机位实拍"]):label(18+i*261,73,s,20)
    for n,c in enumerate(cases):
        k,d,r=folders(c)
        for j,i in enumerate(cases[c][3]):
            y=110+(n*3+j)*312
            label(18,y,names[c]+f"  /  第 {i} 帧",17,True,"#00766c")
            for col,folder in enumerate([d/"A",d/"geo",r/"dense/geo",r/"direct/geo",r/"direct_dense/geo",refdir(c)]):
                im=Image.open(folder/f"{i:02}.png").convert("RGB").crop((0,26,192,236))
                x=18+col*261
                z.paste(im.resize((248,271),Image.Resampling.BICUBIC),(x,y+27))
                g.rectangle((x,y+27,x+247,y+297),outline="#ee3b48",width=2)
    z.save(reports/"all_holdouts.jpg",quality=95)
if __name__=="__main__":
    for name in ("geo","direct","holdout"):panels(name)
    grid()
