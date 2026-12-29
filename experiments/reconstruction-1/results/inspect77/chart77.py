"""Plot recorded data without further selection. A and F are matched on object and seed."""
from plate77 import ROOT,INK,SLATE,TEAL,BLUE,LINE,label
from PIL import Image,ImageDraw
import csv
def load(key):
    with (ROOT/key).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(key,rows):
    with (ROOT/key).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
scores=load('novel-pairs.csv')
assert len(scores)==78
seg={(i['id'],i['seed']):i for i in load('stage-pairs.csv')}
rows=[]
for r in scores:
    f=seg[r['id'],r['seed']]
    t=dict(id=r['id'],seed=r['seed'],group=r['group'],front_both=r['front_both'],final_both=r['final_both'])
    for key in ['A_pose_deg','F_pose_deg','delta_met3r','delta_gen_lpips','delta_gen_iou','delta_lpips','delta_iou']:t[key]=r[key]
    t['delta_mask_iou']=f['delta_mask_iou']
    t['large_pose']=int(max(float(t[k]) for k in ['A_pose_deg','F_pose_deg'])>15)
    rows.append(t)
save('trace.csv',rows)
data=load('novel-summary.csv')
img=Image.new('RGB',(1880,1520),'white');d=ImageDraw.Draw(img)
def tx(x,y,txt,size=26,c=INK,bold=False,a='lm'):
    label(d,x,y,txt,size,c,bold,a)
tx(50,63,'共享深度引导在哪个阶段有帮助？',51,INK,True)
tx(51,129,'同一物体、同一随机种子配对。A 无引导，F 固定引导。正值代表 F 更好，横线为按物体重采样的 95% 区间。',28,SLATE)
tx(53,210,'阶段与指标',27,BLUE,True);tx(411,210,'物体组',27,BLUE,True)
tx(780,210,'A  →  F',27,BLUE,True,'mm');tx(1425,210,'改善量',27,BLUE,True,'mm')
cx=1265;scale=1750
d.line((50,249,1820,249),LINE,2)
for x in [-.1,0,.1,.2,.3]:
    xx=cx+scale*x
    d.line((xx,250,xx,1000),SLATE if x==0 else '#dce4ed',3 if x==0 else 1)
    tx(xx,1024,'0' if x==0 else f'{x:+.1f}',22,SLATE,False,'mm')
for j,(metric,title,sign) in enumerate([('met3r','六视图  MEt3R ↓',-1),('gen_lpips','六视图  LPIPS ↓',-1),('iou','新机位  IoU ↑',1),('lpips','新机位  LPIPS ↓',-1)]):
    y=251+j*187
    tx(55,y+92,title,30,INK,True)
    for l,(group,title) in enumerate([('all','全体 26 件'),('synthetic','合成 17 件'),('GSO','扫描 9 件')]):
        p=next(k for k in data if k['group']==group and k['metric']==metric)
        yy=y+37+l*56
        val=sign*float(p['delta']);lo,hi=sorted([sign*float(p[u]) for u in ['lo','hi']])
        c=TEAL if lo>0 else '#a95120'
        tx(411,yy,title,25,INK,l==0);tx(780,yy,"%.4f  →  %.4f"%(float(p['A']),float(p['F'])),26,INK,l==0,'mm')
        left=cx+scale*lo;right=cx+scale*hi
        d.line((left,yy,right,yy),c,4)
        for xx in [left,right]:d.line((xx,yy-7,xx,yy+7),c,3)
        xx=cx+scale*val;d.ellipse((xx-8,yy-8,xx+8,yy+8),fill=c)
    d.line((50,y+186,1820,y+186),LINE,2)
tx(54,1097,'生成指标同时改善，重建也会跟着改善吗？',37,INK,True)
for j,(v,title) in enumerate([(('1','1'),'两阶段都改善'),(('1','0'),'仅生成达标'),(('0','1'),'仅重建达标'),(('0','0'),'两阶段均未达标')]):
    x=53+j*452;t=[r for r in rows if (r['front_both'],r['final_both'])==v]
    d.rounded_rectangle((x,1158,x+423,1367),20,fill=['#e7f5f2','#fff1e6','#edf4fd','#f1f3f6'][j])
    tx(x+26,1205,title,27,INK,True);tx(x+26,1274,f'{len(t)} / 78',47,TEAL if j==0 else INK,True)
    tx(x+26,1335,f"其中扫描物体 {sum(r['group']=='GSO' for r in t)} 组",24,SLATE)
tx(53,1424,'生成达标要求 MEt3R 与 LPIPS 均下降。重建达标要求同一组新机位的 IoU 提高且 LPIPS 下降。',27,SLATE)
tx(53,1478,'每件物体 3 个种子，共 78 组。多次使用过的开发样本单独统计。分数无法保证每个局部都正确。',27,SLATE)
img.save(ROOT/'results.png')
