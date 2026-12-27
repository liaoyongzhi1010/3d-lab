"""Validation crop review, fixed 160x120 crops projected from first-view geometry."""
from extend_report import paths,OUT,folder,box,regions,image,canvas,RED,TEAL,LABELS
import sys
def show(tag,groups):
    w=192
    page,draw,text=canvas(len(groups)*200+14,594)
    labels={'P':'点云条件视频','V':'粗渲染条件视频','A':'Flash3D','B':'单段等权','GT':'同机位实拍'}
    for j,g in enumerate(groups):text(10+j*200,10,labels.get(g,g),18,TEAL)
    for n in range(3):
        k,b,d,a,gen,held=paths(n)
        i=gen[-1]
        x,y=box(regions(d,i)["new"])
        top=45+182*n
        text(10,top,LABELS[n]+f"   视频终点 {i}",16)
        for j,g in enumerate(groups):
            l=10+j*200
            im=image(folder(n,g)/f"{i:02}.png")
            page.paste(im.crop((x,y,x+160,y+120)).resize((192,144)),(l,top+24))
            draw.rectangle((l,top+24,l+191,top+167),outline=RED,width=1)
    page.save(OUT/(tag+"_compare.jpg"),quality=89)
if __name__=="__main__":show(sys.argv[1],sys.argv[2:]+["GT"])
