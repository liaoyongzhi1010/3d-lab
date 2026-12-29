"""Curated 3DGS results. Only annotate a copy of the scored render; never edit the model outputs."""
from plate78 import ROOT,BASE,ARCHIVE,subjects,tiles,font,read,INK,SLATE,BLUE,TEAL,LINE,GEN,NOVEL
from compare78 import mark
from overview78 import read as table, export
from PIL import Image,ImageDraw
SET=[
 ('H14-2026',3,'伸手玩偶','侧脸多出一只眼睛','引导后可见两只眼睛。',(106,59,224,136)),
 ('H04-42',2,'方头机器人','从背面看举起的手','引导后能看到手臂。',(75,60,146,173)),
 ('X174-2718',5,'乌龟玩具车','车头前方的黄色碎块','引导后碎块连成一片。',(55,119,160,218)),
 ('X211-42',4,'红色玩具飞机','机头和机翼的轮廓','引导后机身更紧凑。',(168,110,314,218))]
def reference(path,n):
    im=Image.open(path).convert('RGBA')
    bg=Image.new('RGBA',im.size,'#ECF2F4')
    bg.alpha_composite(im)
    return bg.convert('RGB').resize((n,n),Image.Resampling.LANCZOS)
def label(d,x,y,s,size=24,color=SLATE,b=False):
    d.text((x,y),s,font=font(size,b),fill=color)
def full(tag,num,name,line,sub,box,entry,b,r):
    page=Image.new('RGB',(2376,2374),'white')
    d=ImageDraw.Draw(page)
    label(d,31,21,name+'    /    '+tag,43,INK,True)
    label(d,1120,32,'同一输入与随机种子    ·    两种生成方式均使用 FreeSplatter-O 重建',30)
    rows=[ARCHIVE/entry['A'][0],ARCHIVE/entry['F'][0],b/'GT.png',
          BASE/'fields'/tag/'A-field.png',BASE/'fields'/tag/'F-field.png',BASE/'gt'/entry['id']/'novel.png']
    for block,angles in enumerate([GEN,NOVEL]):
        h=101+block*1080
        label(d,30,h,'生成六视图' if not block else '3DGS 新机位',33,INK,True)
        for j,(az,el) in enumerate(angles):
            label(d,414+328*j,h+2,('N' if block else 'V')+str(j+1)+f'    {az}° / {el}°',25,SLATE,True)
        for row in range(3):
            y=h+59+row*328
            idx=3*block+row
            label(d,31,y+24,['A  无深度引导','F  固定深度引导','GT  真值'][row],28,[SLATE,TEAL,INK][row],True)
            if idx==0:
                page.paste(reference(b/'input.png',169),(32,y+91))
                label(d,220,y+145,'输入原图',23)
            elif idx==1:
                label(d,32,y+93,'TGS 六视角深度',24)
                label(d,32,y+141,'Depth ControlNet',24)
                label(d,32,y+190,'固定权重 0.75',24)
            elif row==2:
                label(d,31,y+99,'仅用于评估',24)
                if block:
                    label(d,31,y+160,'N'+str(num)+'  '+line,22,INK)
                    label(d,31,y+204,sub,22,TEAL)
            else:
                k=['base_','test_'][row]
                label(d,31,y+100,'IoU      %.4f'%float(r[k+'iou']),26)
                label(d,31,y+152,'LPIPS   %.4f'%float(r[k+'lpips']),26)
                label(d,31,y+209,'六个新机位均值',22)
            for j,im in enumerate(tiles(rows[idx],bool(block))):
                x=382+328*j
                page.paste(im,(x,y))
                if block and j==num-1:mark(d,x,y,box)
                if not block and tag=='H14-2026' and j==2:mark(d,x,y,(105,57,220,144))
                if not block and tag=='H04-42' and j==4:mark(d,x,y,(57,40,145,154))
    label(d,31,2260,'同一行连续展示六个机位。上下两组采用不同的相机角度，每组内按列查看，红框在相同机位标注相同区域。',24)
    label(d,31,2310,'按最终重建清晰度和两个指标的改善选取展示样本。物体姿态也会影响可见性，完整评估保留所有种子和失败结果。',23)
    page.save(ROOT/'selected'/(tag+'.jpg'),quality=96,subsampling=0,optimize=True)
def run():
    (ROOT/'selected').mkdir(exist_ok=True)
    page=Image.new('RGB',(1470,1650),'white')
    d=ImageDraw.Draw(page)
    label(d,32,19,'同一重建器下，深度引导对最终 3DGS 的影响',42,INK,True)
    label(d,33,89,'每行展示一个新视角    /    同一物体、同一种子、同一机位    /    FreeSplatter-O 重建',25)
    for x,s,c in zip((32,447,780,1113),('输入原图','A   无引导','F   固定深度引导','GT   新机位真值'),(INK,SLATE,TEAL,INK)):
        label(d,x,149,s,28,c,True)
    cases={q[1]:q for q in subjects('main')}
    score={r['id']+'-'+r['seed']:r for r in table(ROOT/'backend-pairs.csv') if r['contrast']=='guidance_FS' and r['split']=='main'}
    saved=[]
    for i,(tag,num,name,line,sub,box) in enumerate(SET):
        e,_,_,_,_,b=cases[tag]
        r=score[tag]
        assert r['both_better']=='1'
        y=204+i*340
        page.paste(reference(b/'input.png',168),(32,y+8))
        label(d,216,y+26,name,24,INK,True)
        label(d,216,y+80,tag,20)
        label(d,216,y+120,'机位 N'+str(num),22,BLUE)
        label(d,32,y+192,line,25,INK,True)
        label(d,32,y+241,sub,25,TEAL)
        d.line((32,y+329,1432,y+329),fill=LINE,width=1)
        for j,f in enumerate([BASE/'fields'/tag/'A-field.png',BASE/'fields'/tag/'F-field.png',BASE/'gt'/e['id']/'novel.png']):
            x=447+333*j
            page.paste(list(tiles(f,True))[num-1],(x,y))
            mark(d,x,y,box)
        full(tag,num,name,line,sub,box,e,b,r)
        saved.append(dict(tag=tag,name=name,view=num,box=str(box),**{k:r[k] for k in ('base_iou','test_iou','base_lpips','test_lpips')}))
    label(d,32,1578,'人工选择的定性示例。各列保留原始渲染尺度，红框标出同一位置。全部六个新机位见分图。',23)
    page.save(ROOT/'selected.png')
    export(ROOT/'selection.csv',saved)
if __name__=='__main__':run()
