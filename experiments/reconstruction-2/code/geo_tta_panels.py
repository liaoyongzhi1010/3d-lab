"""Draw the exact fixed endpoint red boxes from the conditioning comparison."""
from geo_tta_metrics import *
from PIL import ImageFont,ImageDraw
def text(x,y,s,size=22,bold=False,color="#183651"):
    font=ImageFont.truetype(str(p.root/"cache/priqa/sc.ttf"),size)
    font.set_variation_by_axes([650 if bold else 450])
    draw.text((x,y),s,font=font,fill=color,anchor="lt")
def new(w,h):
    global page,draw
    page=Image.new("RGB",(w,h),"#f5f8fc")
    draw=ImageDraw.Draw(page)
names={"open":"开放式厨房","sofa":"沙发与置物架"}
def boxed(f,box):
    im=Image.open(f).convert("RGB")
    ImageDraw.Draw(im).rectangle(tuple(box),outline="#ff243a",width=3)
    return im
def crop(f,box):
    l,t,r,b=box
    return Image.open(f).convert("RGB").crop((l,t,r+1,b+1))
def main():
    new(1632,1362)
    text(22,18,"几何分区监督   /   全场景 3DGS 测试时优化",33,True)
    text(960,27,"同一行均为同机位。视频参与优化，实拍仅用于核验。",20)
    for j,title in enumerate(["Flash3D 初始渲染","ViewCrafter 生成帧","优化后的三维渲染","同机位实拍"]):
        text(22+400*j,86,title,24,True)
    for n,c in enumerate(cases):
        k,b,v,d=paths(c)
        i,box=cases[c][4:6]
        y=136+n*600
        txt="开放式厨房   /   第 46 帧，15.08°    ·    粗渲染条件视频    ·    75 步" if c=="open" else "沙发与置物架   /   第 27 帧，1.89°，以平移为主    ·    点云条件视频    ·    80 步"
        text(22,y,txt,21,True,"#006d6c")
        f=f"{i:02}.png"
        for j,folder in enumerate([b/"A",v/"video",d/"geo",refdir(c)]):
            x=22+400*j
            im=boxed(folder/f,box)
            page.paste(im.resize((388,243),Image.Resampling.LANCZOS),(x,y+37))
            z=crop(folder/f,box).resize((350,300),Image.Resampling.BICUBIC)
            page.paste(z,(x+19,y+290))
            draw.rectangle((x+19,y+290,x+368,y+589),outline="#e13146",width=2)
    page.save(reports/"compare.png")
    new(1600,6*352+126)
    text(20,16,"真实留出视角   /   6 个机位均未参与视频生成和优化",30,True)
    for j,txt in enumerate(["Flash3D 初始渲染","优化后的三维渲染","同机位实拍"]):
        text(20+524*j,69,txt,23,True)
    for n,c in enumerate(cases):
        k,b,v,d=paths(c)
        for r,i in enumerate(cases[c][3]):
            y=107+(n*3+r)*352
            f=f"{i:02}.png"
            m=np.load(d/"gates"/f"{i:02}.npz")["new"]
            import cv2
            acc=cv2.boxFilter(m.astype(np.float32),-1,(112,96),normalize=False,borderType=cv2.BORDER_CONSTANT)
            yy,xx=np.unravel_index(acc.argmax(),acc.shape)
            x,t=int(np.clip(xx-56,0,400)),int(np.clip(yy-48,0,224))
            box=(x,t,x+111,t+95)
            text(20,y,f"{names[c]}    /    第 {i} 帧    ·    新显露候选区内部占 {m.mean():.2%}",18,True,"#006d6c")
            for j,folder in enumerate([b/"A",d/"geo",refdir(c)]):
                page.paste(boxed(folder/f,box),(20+524*j,y+25))
    page.save(reports/"holdout.jpg",quality=96)
    new(1588,498)
    text(22,20,"监督分区   /   新显露区使用生成视频，真实首图全图监督",30,True)
    text(22,73,"青色为原图可见区，橙色为新显露候选区，灰色为排除的边界和深度突变。",20)
    for n,c in enumerate(cases):
        k,b,v,d=paths(c)
        i=cases[c][4]
        ma=np.load(d/"gates"/f"{i:02}.npz")
        rgb=read(b/"A"/f"{i:02}.png")
        colors=np.full_like(rgb,[154,164,183])
        colors[ma["visible"]]=[12,178,175]
        colors[ma["new"]]=[255,137,26]
        page.paste(Image.fromarray(np.uint8(.5*rgb+.5*colors)),(22+n*788,122))
        text(548+n*788,165,names[c],24,True)
        for z,(r,s) in enumerate([("visible","可见"),("new","新显露"),("edge","边界")]):
            text(548+n*788,225+z*46,f"{s}   {ma[r].mean():.2%}",20)
    page.save(reports/"partition.jpg",quality=94)
if __name__=="__main__":main()
