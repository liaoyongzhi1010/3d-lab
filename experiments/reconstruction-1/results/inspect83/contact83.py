"""Show the four accepted groups and two known missed groups using paired crops."""
from geomosaic83 import *
from assess83 import grid
import numpy as np
def main():
    reg=read(HERE/'regions.json');s=read(HERE/'csource83.json')
    keys=['H05-123','H01-42','H19-123','H19-2026','H19-42','H15-123']
    assert sorted(keys[:4])==sorted(k[:-2] for k,v in s.items() if v.endswith('-S'))
    width=1712
    canvas=Image.new('RGB',(width,1338),'white')
    d=ImageDraw.Draw(canvas)
    label(d,26,43,'同一物体的两个背面视角',39,INK,True,'lm')
    label(d,width-26,44,'4 组采用校正    /    2 组仍有错误',27,GREEN,True,'rm')
    label(d,26,102,'输入与种子',23,SLATE,True,'lm')
    label(d,302,102,'机位',23,SLATE,True)
    for j,title in enumerate(['A    无引导','F    固定深度引导','C    保守校正','GT    真值']):
        label(d,524+j*333,102,title,25,[SLATE,BLUE,GREEN,SLATE][j],True)
    for idx,k in enumerate(keys):
        oid,seed=k.split('-');p=HERE/'compare'/k
        top=129+idx*182
        d.line((22,top,width-22,top),fill=LINE,width=2)
        if idx==4:d.line((22,top,width-22,top),fill='#C57935',width=4)
        inp=Image.open(p/'input.png').convert('RGBA');inp.thumbnail((125,145))
        canvas.paste(inp,(22,top+int((181-inp.height)/2)),inp)
        label(d,150,top+52,oid,27,INK,True,'lm')
        label(d,150,top+91,seed,23,SLATE,False,'lm')
        label(d,150,top+130,'已改动' if idx<4 else '未改动',21,GREEN if idx<4 else '#A65020',True,'lm')
        for j,(vs,(x,y,w,h)) in enumerate(reg[oid]['query'].items()):
            vi=int(vs)-1;left=max(0,int(x+w/2)-55);up=max(0,int(y+h/2)-55)
            label(d,302,top+57+j*63,'V'+vs,24,SLATE,True)
            for c,loc in enumerate((p/'A.png',p/'F.png',HERE/'runs'/(k+'-C')/'rgb.png',p/'GT.png')):
                im=rgb(loc);X=(vi%2)*320+left;Y=(vi//2)*320+up
                view=im.crop((X,Y,X+110,Y+110)).resize((161,161),Image.Resampling.LANCZOS)
                dstx=360+c*333+j*163;dsty=top+11
                canvas.paste(view,(dstx,dsty))
                if c in (1,2):
                    rc=[round(x0*161/110) for x0 in [x-left,y-up,x+w-left,y+h-up]]
                    for a,b in [(0,1),(2,1),(0,3),(2,3)]:
                        x0=dstx+rc[a];y0=dsty+rc[b];fx=1 if a==0 else -1;fy=1 if b==1 else -1
                        d.line((x0+fx*13,y0,x0,y0,x0,y0+fy*13),fill='#D91322',width=3)
    label(d,25,1260,'每对图均按左、右顺序对应所列两个机位。红角标为预先划定的背面观察区，只用于评估。',23,SLATE,False,'lm')
    label(d,25,1303,'下两行保留了 F 的背面异常。A 的背面可能更干净，其他部位仍需检查。全部 78 组见离线图册。',23,SLATE,False,'lm')
    canvas.save(HERE/'cases83.png')
if __name__=='__main__':main()
