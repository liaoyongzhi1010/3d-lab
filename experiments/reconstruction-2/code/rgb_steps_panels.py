"""Create fixed red-box comparisons on the server, for local review only."""
from PIL import Image, ImageDraw, ImageFont
from rgb_percept import ROOT, CHECKPOINTS, p, cases, paths
from geo_tta_metrics import refdir

OUT = ROOT / "reports" / "steps"
TITLES = {"open":"开放式厨房   /   左侧窗框","sofa":"沙发与置物架   /   左墙挂画"}
RED = "#e5233c"


def canvas(w,h):
    page = Image.new("RGB",(w,h),"#f6f8fb")
    draw = ImageDraw.Draw(page)
    def label(x,y,text,size=19,color="#152f46",weight=620):
        font = ImageFont.truetype(str(p.root/"cache/priqa/sc.ttf"),size)
        font.set_variation_by_axes([weight])
        draw.text((x,y),text,font=font,anchor="lt",fill=color)
    return page,draw,label


def folders(c):
    k,b,v,d = paths(c)
    return {"Flash3D":b/"A", **{f"{step} 步":ROOT/c/"B"/str(step) for step in CHECKPOINTS},
            "同机位实拍":refdir(c),"ViewCrafter":v/"video"}


def tile(page,draw,x,y,folder,i,box,w,overview=True):
    im = Image.open(folder/f"{i:02}.png").convert("RGB")
    assert im.size == (512,320)
    l,t,r,b = box
    patch = im.crop((l,t,r+1,b+1))
    if overview:
        ImageDraw.Draw(im).rectangle(box,outline=RED,width=4)
        page.paste(im.resize((w,round(w*5/8)),Image.Resampling.LANCZOS),(x,y))
        y += round(w*5/8)+10
    h = round(w*patch.height/patch.width)
    page.paste(patch.resize((w,h),Image.Resampling.BICUBIC),(x,y))
    draw.rectangle((x,y,x+w-1,y+h-1),outline=RED,width=2)


def panel(index):
    end = index == 3
    keys = list(folders("open"))[:6]
    if end:
        keys.insert(1,"ViewCrafter")
    w = 288
    dx = w+12
    page,draw,label = canvas(dx*len(keys)+28,1090 if end else 1050)
    label(20,20,"L1 + SSIM    /    "+("生成轨迹终点" if end else "真实留出视角"),30)
    label(792,27,"终点生成图参与了优化，实拍仅用于核验。" if end else
          "这些机位未用于视频生成和优化。每列下方为同一区域放大图。",19,weight=460)
    for j,name in enumerate(keys):
        label(20+dx*j,81,name,22)
    for row,c in enumerate(["sofa","open"]):
        y = 125+row*(481 if end else 455)
        i = cases[c][4] if end else cases[c][3][index]
        label(20,y,TITLES[c]+f"    ·    第 {i} 帧",20,"#00736c")
        box = cases[c][5] if end else (0,40,179,179)
        for j,name in enumerate(keys):
            tile(page,draw,20+dx*j,y+32,folders(c)[name],i,box,w)
    filename = "endpoint" if end else f"held-{index+1}"
    page.save(OUT/f"{filename}.jpg",quality=92,subsampling=0)


def detail(c):
    dirs = folders(c)
    page,draw,label = canvas(1592,1028)
    label(20,19,TITLES[c]+"    ·    L1 + SSIM",28)
    label(862,24,"上下两排为相邻机位，实拍仅用于核验。",19,weight=460)
    box = cases[c][5]
    held,end = cases[c][3][-1], cases[c][4]
    for row,i in enumerate([end,held]):
        y = 79+row*478
        label(20,y,f"第 {i} 帧    /    "+("生成轨迹终点" if not row else "未参与优化的留出机位"),20,"#00736c")
        keys = list(dirs)[:6]
        if not row:
            keys[0] = "ViewCrafter"
        for j,key in enumerate(keys):
            x = 20+j*260
            label(x,y+38,key,20)
            tile(page,draw,x,y+70,dirs[key],i,box,248)
    page.save(OUT/f"{c}-detail.jpg",quality=94,subsampling=0)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    for c in cases:
        detail(c)
    for i in range(4):
        panel(i)
