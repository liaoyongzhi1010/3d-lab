"""Scientific comparison panels. Use one identical crop per row on the original RGB arrays."""
from gallery80 import ROOT,BASE,ARCHIVE,subjects,open_rgb,font,NAMES,INK,TEAL,SUB
from PIL import Image,ImageDraw
import json
SELECTION=[
 ('X210-42',4,240),('N04-42',5,260),('X212-42',4,320),('X216-42',4,224),
 ('H05-42',4,244),('X174-2718',6,240)
]
def source(tag,n):
    i=tag.split('-')[0]
    def strip(p):return Image.open(p).convert('RGB').crop(((n-1)*320,0,n*320,320))
    col=[strip(BASE/'fields'/tag/'F-field.png')]
    col.extend(Image.open(ROOT/m/tag/f'N{n}.png').convert('RGB') for m in ('geo','splat'))
    col.append(strip(BASE/'gt'/i/'novel.png'))
    return col
def draw(rows,filename,annotate=True):
    data=subjects(); b=ROOT/'boxes.json'
    boxes=json.loads(b.read_text()) if annotate and b.exists() else {}
    cw=328; step=284; tw=1708
    f=Image.new('RGB',(tw,187+len(rows)*step+68),'white'); d=ImageDraw.Draw(f)
    def label(x,y,t,z,ink=INK,bold=False,anc='lm'):
        d.text((x,y),t,font=font(z,bold),fill=ink,anchor=anc)
    label(28,44,'同一组六视图，三种 3DGS 重建结果',40,INK,True)
    label(28,99,'每行三种重建结果与最右侧真值采用相同的新机位。红框标出同一观察区域。' if boxes else '每行三种重建与最右侧真值采用相同的新机位。',25,SUB)
    for j,t in enumerate(['单张输入图',*NAMES[:-1],'新机位真值']):
        label(34+cw*j+164,157,t,28,TEAL if j in (2,3) else INK,True,'mm')
    for i,(tag,n,size) in enumerate(rows):
        obj,seed=tag.split('-');y=189+step*i
        d.line((32,y,tw-32,y),fill='#aabfce',width=2)
        ref=Image.open(ARCHIVE/'inspect65/bases'/obj/'input.png').convert('RGBA')
        base=Image.new('RGB',ref.size,'#edf3f5');base.paste(ref,(0,0),ref.getchannel('A'))
        base.thumbnail((184,184),Image.Resampling.LANCZOS)
        f.paste(base,(198-base.width//2,y+11))
        label(198,y+220,f'{data[tag][1]}   N{n}',24,INK,True,'mm')
        label(198,y+256,f'{obj}   /   种子 {seed}',20,SUB,False,'mm')
        for j,im in enumerate(source(tag,n)):
            x=34+cw*(j+1)+164; yl=y+11
            a=(320-size)//2
            chip=im.crop((a,a,320-a,320-a)).resize((264,264),Image.Resampling.LANCZOS)
            f.paste(chip,(x-132,yl))
            for rect in boxes.get(tag,{}).get(f'N{n}',[]):
                xy=[round((v-a)*264/size)+([x-132,yl][k%2]) for k,v in enumerate(rect)]
                d.rectangle(xy,outline='#e92d32',width=3)
    label(34,f.height-31,'同一行三种结果使用相同裁切和放大比例。FreeSplatter-O 自估相机，另两种使用生成器预设相机。',23,SUB)
    f.save(ROOT/filename)
if __name__=='__main__':
    draw(SELECTION[:3],'comparison.png')
    draw(SELECTION[3:],'limitations.png')
    draw([('N12-42',1,238),('X211-123',2,236),('H04-2026',6,256)],'detail.png')
