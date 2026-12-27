"""Diagnostic crops chosen from long generated lines before opening comparison images."""
from facade_eval import *
import cv2
from PIL import ImageDraw

def pick(n,i):
    k,b,d,a,gen,held=paths(n)
    m=regions(d,i)["new"].astype("f")
    j=min(gen,key=lambda j:abs(j-i))
    # Crop on nearest generated camera only. Same rectangle for all methods.
    maps=[]
    for g in ["video","PC"]:
        im=np.array(image(path(n,g,j)).convert("L"))
        lines=cv2.createLineSegmentDetector().detect(im)[0]
        support=np.zeros_like(m)
        if lines is not None:
            for x,y,X,Y in lines.reshape(-1,4):
                if abs(y-Y)<34 or abs(x-X)>.28*abs(y-Y):continue
                cv2.line(support,(round(x),round(y)),(round(X),round(Y)),1.,4)
        maps.append(cv2.GaussianBlur(support,(0,0),3))
    z=m*(.035+maps[0]+maps[1])
    return box(z)

def run(chosen,mode):
    page,draw,text=canvas(1440,95+len(indices)*495)
    text(18,15,"新显露区域    真实留出视角与局部放大",27,TEAL)
    for j,g in enumerate(["Flash3D","原视频等权","本轮优化","同机位实拍"]):
        text(13+j*358,59,g,23,TEAL if j==2 else "#15304a")
    rows=[]
    metrics=load(reports/("held_controls_scenes.csv" if mode=="detail" else "reserve_check_scenes.csv"))
    for row,n in enumerate(indices):
        k,b,d,a,gen,held=paths(n)
        i=held[-1]
        rot=np.degrees(np.arccos(np.clip((a["T"][i,:3,:3].trace()-1)/2,-1,1)))
        x,y=pick(n,i)
        top=95+row*495
        text(13,top,tracks[n][-1]+f"    第 {i} 帧    相对首帧 {rot:.1f}°    下方为红框局部",19,TEAL)
        for col,g in enumerate(["A","B",chosen,"GT"]):
            im=image(path(n,g,i))
            crop=im.crop((x,y,x+160,y+120))
            ImageDraw.Draw(im).rectangle((x,y,x+159,y+119),outline=RED,width=4)
            l=13+358*col
            page.paste(im.resize((342,214),Image.Resampling.LANCZOS),(l,top+30))
            page.paste(crop.resize((296,222),Image.Resampling.LANCZOS),(l+23,top+253))
            draw.rectangle((l+23,top+253,l+318,top+474),outline=RED,width=2)
        rows.append(dict(scene=k,index=i,x=x,y=y,width=160,height=120))
    dump(reports/(mode+"_boxes.csv"),rows)
    page.save(reports/(mode+"_lines.jpg"),quality=92,subsampling=0)

if __name__=="__main__":run(sys.argv[1],sys.argv[2])
