"""Same-view detail plates. Red rectangles are manual reading aids, applied after scoring."""
from PIL import Image, ImageDraw
from plate78 import ROOT, BASE, ARCHIVE, tiles, font, INK, SLATE, BLUE, TEAL, LINE
CASES=[
 ('.','X214-123',1,'玩具马','腿部与腹部',(72,144,236,248)),
 ('.','H14-42',1,'伸手玩偶','头部与右侧手臂',(97,45,269,163)),
 ('side','Q06-42',4,'橡胶锤','锤头与锤柄',(62,74,266,242)),
 ('transfer','Q04-42',1,'玩具快艇','人偶与船身之间',(66,99,151,220))]
def mark(d,x,y,box):
    x0,y0,x1,y1=box
    for i in range(x0,x1,14):
        for v in (y0,y1):
            d.line([x+i,y+v,x+min(i+9,x1),y+v],fill='#e62124',width=3)
    for j in range(y0,y1,14):
        for u in (x0,x1):
            d.line([x+u,y+j,x+u,y+min(j+9,y1)],fill='#e62124',width=3)
EXTRA=[
 ('.','X216-2026',3,'剪刀','手柄与孔洞',(54,127,181,211)),
 ('.','X210-123',3,'玩具桌','画面左侧与桌腿',(7,61,131,281)),
 ('transfer','Q03-42',2,'咖啡杯','杯把是否保留',(12,75,111,248)),
 ('side','Q01-42',4,'狮子','头部与鬃毛',(18,69,121,176))]
def chart(cases=CASES,output='comparison.png'):
    p=Image.new('RGB',(1720,1640),'white')
    d=ImageDraw.Draw(p)
    def label(x,y,s,n=23,color=SLATE,bold=False):
        d.text((x,y),s,font=font(n,bold),fill=color)
    label(28,15,'相同六视图重建后，换一个角度看',42,INK,True)
    label(28,83,'固定深度引导 0.75    /    红框标注同一画面位置    /    每行展示一个新机位，原图与其视角不同',25)
    for j,h in enumerate(('单张输入','FreeSplatter-O','DA3 自估机位','DA3 提供机位条件','新机位真值')):
        label(27+335*j,145,h,27,BLUE if j==1 else TEAL if j in (2,3) else INK,True)
    for i,(part,tag,num,name,title,box) in enumerate(cases):
        row=196+352*i
        oid=tag.split('-')[0]
        ref=(ARCHIVE/'inspect65' if part=='.' else BASE/part)/'bases'/oid/'input.png'
        with Image.open(ref) as img:
            u=img.convert('RGBA')
            bg=Image.new('RGBA',img.size,'#e6eff4')
            bg.alpha_composite(u)
            bg.thumbnail((166,166),Image.Resampling.LANCZOS)
            p.paste(bg,(30,row),bg)
        label(30,row+171,name+'   N'+str(num),26,INK,True)
        label(30,row+214,tag,21)
        label(30,row+260,title,23,TEAL,True)
        paths=[root/part/'fields'/tag/'F-field.png' for root in [BASE,ROOT,ROOT/'conditioned']]
        paths.append(BASE/part/'gt'/oid/'novel.png')
        for j,path in enumerate(paths,1):
            im=list(tiles(path,True))[num-1]
            x=27+335*j
            p.paste(im,(x,row))
            mark(d,x,row,box)
        d.line([27,row+334,1687,row+334],fill=LINE,width=1)
    label(28,1598,'机位条件取自生成器的相机设定。真值只供评分。示例为人工选择，保留原始渲染位置及尺寸。',21)
    p.save(ROOT/output)
if __name__=='__main__':
    chart()
    chart(EXTRA,'limits.png')
