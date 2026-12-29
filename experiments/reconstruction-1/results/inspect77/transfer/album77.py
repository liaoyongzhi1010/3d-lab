"""Compile printable paired grids from the six new scans. No model uses these labels."""
import csv,json,sys,hashlib
from pathlib import Path
from html import escape
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from plate77 import plate, six, label, INK, SLATE, BLUE, TEAL, dash,read,digest
def records(path):
    if not path.exists():return {}
    with path.open(encoding='utf-8-sig') as f:return {i['id']:i for i in csv.DictReader(f)}
items=read(ROOT/'selection.json')['cases']
side=ROOT.name=='side'
labels=['狮子','双肩背包','咖啡杯','快艇','消防车','橡胶锤']
focus=['四肢连接、尾巴与头部朝向','背带、后背与前袋','侧把与杯口','船首与船尾朝向','驾驶室、车尾与附属件','锤头与手柄的连接']
def overview():
    canvas=Image.new('RGB',(1800,850),'white');d=ImageDraw.Draw(canvas)
    label(d,37,46,'跨类别检查    /    六件新增扫描物体' + ('　·　输入转 90°' if side else '　·　原始输入'),46,INK,True,'lm')
    label(d,37,107,'先按结构选定物体。第一行是单张输入，下两行展示侧面和后方的真值，仅供核对。',29,SLATE,False,'lm')
    for j,item in enumerate(items):
        i=item['id'];b=ROOT/'bases'/i;x=41+j*290
        src=Image.open(b/'input.png').convert('RGBA')
        gt=list(six(b/'GT.png'))
        label(d,x+122,176,i+'   '+labels[j],31,TEAL,True)
        label(d,x+122,217,focus[j],19,SLATE)
        for k,im in enumerate([src,gt[1],gt[3]]):
            tile=im.resize((199,199),Image.Resampling.LANCZOS)
            y=244+k*200
            d.rectangle((x,y,x+246,y+197),fill='#eeeeee' if k==0 else '#7f7f7f')
            canvas.paste(tile,(x+25,y),tile.getchannel('A') if k==0 else None)
            label(d,x+5,y+14,['输入','V2','V4'][k],17,INK if k==0 else '#ffffff',True,'lm')
    canvas.save(ROOT/'inputs.jpg',quality=96,subsampling=0)
def board(i,files,boxes,out):
    canvas=Image.new('RGB',(2160,1390),'white');d=ImageDraw.Draw(canvas)
    label(d,35,52,i+'   /   '+labels[int(i[1:])-1]+'     '+focus[int(i[1:])-1],37,INK,True,'lm')
    label(d,2110,52,'生成视图  ·  种子 42',26,SLATE,False,'rm')
    for j,key in enumerate(['depth_F','sha_A','sha_F','gt']):
        y=110+j*316
        label(d,120,y+100,['TGS 深度','A 无引导','F 固定引导','GT 真值'][j],27,INK,True)
        if not j:
            src=Image.open(files['input']).convert('RGBA').resize((190,190))
            canvas.paste(src,(25,y+115),src)
        for u,img in enumerate(six(files[key])):
            x=243+u*317
            canvas.paste(img.resize((313,313)),(x,y))
            if j and str(u+1) in boxes:
                left,top,w,h=boxes[str(u+1)];dash(d,x+int(left*.978),y+int(top*.978),int(w*.978),int(h*.978))
    canvas.save(out,quality=95,subsampling=0)
overview()
if '--inputs' in sys.argv:sys.exit()
front=records(ROOT/'front/pairs.csv')
final=records(ROOT/'novel-pairs.csv')
notes=read(ROOT/'review.json') if (ROOT/'review.json').is_file() else {}
cards=[];nav=[]
(ROOT/'plates').mkdir(exist_ok=True)
for j,item in enumerate(items):
    i=item['id'];tag=i+'-42'
    b=ROOT/'bases'/i;r=ROOT/'runs'/tag;d=ROOT/'fields'/tag
    files=dict(input=b/'input.png',depth_F=b/'raw.png',gt=b/'GT.png',sha_A=r/'A.png',sha_F=r/'F.png')
    if not all(p.exists() for p in files.values()):continue
    t=notes.get(i,{})
    boxes=t.get('boxes',{})
    for a in 'AF':assert digest(files['sha_'+a])==read(r/(a+'.json'))['rgb']
    board(i,files,boxes,ROOT/(i+'-rgb.jpg'))
    if i not in final:continue
    files['novel_gt']=ROOT/'gt'/i/'novel.png'
    row=dict(id=i,seed=42,label=labels[j]+('　·　转 90°' if side else '　·　原机位'))
    for a in 'AF':
        files[a]=d/(a+'-field.png');files[a+'-field']=d/(a+'-field.json')
        for m in ['lpips','met3r']:row[m+'_'+a]=front[i][a+'_'+m]
    plate(row,files,boxes).save(ROOT/'plates'/(tag+'.jpg'),quality=94,subsampling=0)
    nums=''.join('<div><small>'+title+'</small><br>'+format(float(final[i]['A_'+m]),'.4f')+' → <b>'+format(float(final[i]['F_'+m]),'.4f')+'</b></div>' for title,m in [('生成 MEt3R ↓','met3r'),('生成 LPIPS ↓','gen_lpips'),('新机位 IoU ↑','iou'),('新机位 LPIPS ↓','lpips')])
    nav.append(f'<a href="#{i}">{labels[j]}</a>')
    cards.append(f'<section id="{i}"><h2>{i}　{labels[j]}　<small>{focus[j]}</small></h2><p>{escape(t.get("note",""))}</p><aside>{nums}</aside><a href="plates/{tag}.jpg"><img src="plates/{tag}.jpg" alt="{labels[j]}完整配对图"></a><small>GSO　{item["object_id"]}　·　<a href="{i}-rgb.jpg">仅看生成视图</a>　·　<a href="#">回到顶部</a></small></section>')
if '--strict' in sys.argv:assert len(cards)==len(notes)==6
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>新增实物扫描 · 结构核查</title>
<style>body{font:17px/1.65 system-ui;color:#173249;background:#eef3f6;max-width:1180px;margin:auto;padding:24px}section,nav{background:white;padding:18px 22px;border-radius:14px;margin-top:20px}nav{display:flex;gap:24px;flex-wrap:wrap}h1{font-size:clamp(24px,4vw,37px)}small{overflow-wrap:anywhere;font-weight:400;color:#526779}aside{display:flex;gap:15px;flex-wrap:wrap;justify-content:space-evenly;background:#edf8f6;padding:12px;font-variant-numeric:tabular-nums}a,b{color:#016b60}img{width:100%;height:auto;margin:12px 0}h2{margin:0}</style>
<a href="../index.html">← 26 件开发样本</a><h1>六件新增物体能保住哪些结构？</h1><p>输入由真实扫描模型渲染，预先按结构挑选，每件只用种子 42。按 A 无引导 → F 固定深度引导阅读。红框仅提示观察位置。请先看同一行各个视角，再与 GT 和新机位对照。点击图像可放大。</p>
<a href="inputs.jpg">输入与目标</a>　<a href="selection.json">选择记录</a>　<a href="novel-pairs.csv">逐物体数据</a>　<a href="novel-summary.csv">独立汇总</a>"""
html=html.replace('<h1>',('　<a href="../transfer/index.html">原机位</a><h1>输入转 90°　' if side else '　<a href="../side/index.html">输入转 90°</a><h1>原机位　'))
(ROOT/'index.html').write_text(html+'<nav>'+''.join(nav)+'</nav>'+''.join(cards)+'</html>')
print('Compiled',len(cards),'complete transfer plates')
