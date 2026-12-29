"""Juxtapose an F failure at generation and reconstruction, with matched GT by stage."""
from gallery82 import ROOT,BASE,GEO,INK,SUB,GREEN,LINE,label,digest,read,Image,ImageDraw,os,Path,csv
arch=Path(os.environ.get('CH3_ARCHIVE',ROOT.parent/'inspect69'/'archive'))
key='H05-123'
row=next(x for x in read(BASE/'plan.json') if x['id']=='H05' and x['seed']==123)
p=arch/row['F'][0];g=arch/'inspect65/bases/H05/GT.png'
assert digest(p)==row['F'][1] and digest(g)==read(BASE/'gt/H05/meta.json')['gt']
def tile(path,v,n):
    x=((v-1)%n)*320;y=((v-1)//n)*320
    with Image.open(path) as im:
        assert im.size==(320*n,320*(6//n))
        return im.convert('RGB').crop((x,y,x+320,y+320))
def boxed(im,xy):
    a,b,c,d=xy
    z=ImageDraw.Draw(im)
    for color,width in [('white',5),('#e11c2e',3)]:
        for x in range(a,c,13):
            for y in [b,d]:z.line((x,y,min(x+8,c),y),color,width)
        for y in range(b,d,13):
            for x in [a,c]:z.line((x,y,x,min(y+8,d)),color,width)
    return im
def title(y,text):
    z.line((26,y-30,1348,y-30),fill=LINE,width=2)
    label(z,(28,y),text,28,GREEN,True,"lm")
def plate(i,y,name,im,box=None):
    x=28+i*333
    label(z,(x+160,y-25),name,23,INK,True)
    canvas.paste(boxed(im,box) if box else im,(x,y))
canvas=Image.new('RGB',(1375,1058),'white');z=ImageDraw.Draw(canvas)
label(z,(28,45),'举手玩偶的背面为什么也有眼睛？',38,INK,True,'lm')
label(z,(1346,46),'H05   /   种子 123',26,SUB,True,'rm')
title(116,'01    固定引导的六视图中，正面和背面都出现了眼睛')
for i,(src,v,n) in enumerate([(p,2,'F  正面 V2'),(p,5,'F  背面 V5'),(g,2,'GT  正面 V2'),(g,5,'GT  背面 V5')]):
    plate(i,191,n,tile(src,v,2),(106,68,211,156) if v==2 else (99,71,214,167))
title(565,'02    观察背面新机位 N2，重新配准后仍能看到眼睛')
imgs=[tile(base/'fields'/key/'F-field.png',2,6) for base in [BASE,ROOT]]
imgs+=[Image.open(GEO/'geo'/key/'N2.png').convert('RGB'),tile(BASE/'gt/H05/novel.png',2,6)]
for i,(name,im) in enumerate(zip(['FreeSplatter-O 原配准','FreeSplatter-O 新配准','GeoLRM','GT  背面 N2'],imgs)):
    plate(i,640,name,im,(94,106,202,193) if i==0 else (94,58,202,153))
label(z,(28,992),'V2 与 V5 的方位角相差 180°。N2 与 V5 方位相同，仰角从 30° 变为 0°。红框仅标示观察区域。',22,SUB,False,'lm')
label(z,(28,1030),'同一份高斯经过新配准，六个新机位的平均轮廓 IoU 从 0.348 升到 0.720。背面重复的五官仍然存在。',22,INK,False,'lm')
canvas.save(ROOT/'trace.png')
