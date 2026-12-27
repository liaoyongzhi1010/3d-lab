"""The same three real hold-outs for all methods. Generator frames never stand in for real cameras."""
from facade_review import *
def draw_group(n,variant):
    k,b,d,a,gen,held=paths(n)
    columns=[("A","Flash3D"),("B","原视频等权"),("Ponly","点云视频等权"),(variant,variant+" 优化"),("GT","同机位实拍")]
    step=304
    page,pen,text=canvas(5*step+16,110+3*271+205)
    text(14,12,tracks[n][-1]+"    同一场景的三个真实留出机位",26,TEAL)
    for j,(_,label) in enumerate(columns):text(14+j*step,59,label,21,TEAL if j==3 else "#173550")
    for r,i in enumerate(held):
        m=regions(d,i)["new"]
        x,y=box(m)
        deg=np.degrees(np.arccos(np.clip((a["T"][i,:3,:3].trace()-1)/2,-1,1)))
        top=100+271*r+(205 if r else 0)
        text(14,top,f"第 {i} 帧    转角 {deg:.1f}°    新显露区 {m.mean():.1%}",19,TEAL)
        for j,(g,_) in enumerate(columns):
            im=image(path(n,g,i))
            l=14+j*step
            t=top+35
            if r==0:
                w=292/512
                page.paste(im.resize((292,183),Image.Resampling.LANCZOS),(l,t))
                pen.rectangle((l+x*w,t+y*w,l+(x+159)*w,t+(y+119)*w),outline=RED,width=2)
                t+=205
            crop=im.crop((x,y,x+160,y+120))
            page.paste(crop.resize((292,219),Image.Resampling.LANCZOS),(l,t))
            pen.rectangle((l,t,l+291,t+218),outline=RED,width=2)
    page.save(reports/(variant+str(n)+".jpg"),quality=90,subsampling=0)
if __name__=="__main__":
    for group in ["Anchor","Trace"]:draw_group(4,group)
