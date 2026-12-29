from gallery82 import ROOT,BASE,GEO,INK,SUB,GREEN,LINE,label,Image,ImageDraw,csv
from analyze82 import dump, np
from pathlib import Path
def rows(p):return list(csv.DictReader((ROOT/p).open(encoding='utf-8-sig')))
all_pairs=rows('pairs.csv')
p={(t['key'],t['method']):t for t in all_pairs}
v={(t['key'],t['method'],int(t['view'])):t for t in rows('views.csv')}
out=[]
for obj in sorted({t['object'] for t in all_pairs}):
    ids=[t['key'] for t in all_pairs if t['method']=='FS-full' and t['object']!=obj]
    def avg(col):return float(np.mean([float(p[k,'FS-full'][col])-float(p[k,'FS-center'][col]) for k in ids]))
    out.append(dict(omitted=obj,remaining=len(ids),iou_delta=avg('iou'),lpips_delta=avg('lpips')))
dump('leave-one-out',out)
im=Image.new('RGB',(1696,1035),'white')
d=ImageDraw.Draw(im)
label(d,(28,45),'相机配准的两步对照',38,INK,True,'lm')
label(d,(1666,46),'同一份 FreeSplatter-O 高斯   /   单机位轮廓 IoU ↑',24,SUB,True,'rm')
for i,name in enumerate(['原始配准','只改中心和尺度','再处理异常朝向','真值 GT']):
    label(d,(494+339*i,123),name,27,INK,True)
for j,(key,idx,title,why) in enumerate([('X212-42',6,'双头龙玩具','调整中心后，尾巴入画'),('X210-123',6,'玩具小桌','调整朝向后，桌面变平')]):
    top=160+j*404
    d.line((28,top-12,1668,top-12),fill=LINE,width=2)
    for off,s,size,color in [(103,title,33,INK),(162,key.split('-')[0]+'   /   种子 '+key.split('-')[1]+'   /   N'+str(idx),22,SUB),(218,why,23,GREEN)]:
        label(d,(32,top+off),s,size,color,True,'lm',282)
    for i,(b,m) in enumerate([(BASE,'FS-old'),(ROOT/'center','FS-center'),(ROOT,'FS-full'),(None,None)]):
        f=b/'fields'/key/'F-field.png' if b else BASE/'gt'/key.split('-')[0]/'novel.png'
        x=(idx-1)*320
        im.paste(Image.open(f).crop((x,0,x+320,320)),(334+i*339,top))
        s=f"{float(v[key,m,idx]['iou']):.3f}" if b else '仅用于评估'
        label(d,(494+i*339,top+353),s,26,GREEN if i==2 else SUB,True)
label(d,(28,995),'每格保留完整的 320 × 320 渲染。所示为两个配准变化明显的个例，完整统计覆盖 26 件物体和 78 组输入。',23,SUB,False,'lm')
im.save(ROOT/'ablation.png')
