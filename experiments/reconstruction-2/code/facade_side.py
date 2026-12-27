"""Supplementary crops centred on the middle of the largest newly exposed side."""
from facade_eval import *
from PIL import ImageDraw
def show(tag,groups):
    rows=len(indices)
    w=295
    board,draw,text=canvas(w*len(groups)+10,50+rows*260)
    for col,g in enumerate(groups):
        labels={"A":"Flash3D","B":"视频等权","GT":"同机位实拍","video":"粗渲染条件","PC":"点云条件"}
        if tag.startswith("held"):labels[groups[-2]]="本轮优化"
        text(12+col*w,13,labels.get(g,g),20,TEAL)
    for row,n in enumerate(indices):
        k,b,d,a,gen,held=paths(n)
        i=held[-1] if tag.startswith("held") else gen[-1]
        r=regions(d,i)["new"]
        x=352 if r[:,256:].sum()>r[:,:256].sum() else 0
        y=100
        top=50+row*260
        text(12,top,tracks[n][-1]+("    真实留出机位 " if i in held else "    视频轨迹终点 ")+str(i)+"    水平边缘中央",18)
        for col,g in enumerate(groups):
            im=image(path(n,g,i))
            l=12+w*col
            board.paste(im.crop((x,y,x+160,y+120)).resize((280,210),Image.Resampling.LANCZOS),(l,top+33))
            draw.rectangle((l,top+33,l+279,top+242),outline=RED,width=2)
    board.save(reports/(tag+".jpg"),quality=92)
if __name__=="__main__":show(sys.argv[1],sys.argv[2:])
