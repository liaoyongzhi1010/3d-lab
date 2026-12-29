"""Display paired changes for all six objects. Read scores verified by review.py."""
import csv

import numpy as np
from PIL import Image, ImageDraw
from show import ROOT, NAVY, GRAY, TEAL, label
from compare_rgb import PILOT

rows = list(csv.DictReader((ROOT/'views.csv').open(encoding='utf-8-sig')))
def delta(i, k):
    def values(a):
        records = [float(r[k]) for r in rows if r['id']==i and r['arm']==a]
        assert len(records)==6
        return np.mean(records)
    return values('P')-values('F')

def signed(v):
    return f'{v:+.5f}' if v else '0.00000'

im = Image.new('RGB', (1830, 936), 'white')
d = ImageDraw.Draw(im)
label(d,42,61,'完整校正相对固定引导的逐件变化',46,NAVY,True)
label(d,1786,63,'6 件开发物体　 /　 每件 1 个种子　 /　 六视图均值',26,GRAY,anchor='rm')
label(d,42,130,'P 减 F　｜　绿色向左表示误差降低，橙色向右表示误差升高。两列使用不同刻度。',29,GRAY)
d.line((42,178,1786,178), '#B6CADA', 2)
label(d,46,229,'物体',31,NAVY,True)
for j,i in enumerate([*PILOT,None]):
    y=319+j*77
    if i:
        name=next(r['label'] for r in rows if r['id']==i)
        label(d,46,y,i,24,GRAY)
        label(d,142,y,name,29,NAVY,True)
    else:
        d.rounded_rectangle((39,y-37,1788,y+37),radius=8,fill='#EBF3F8')
        label(d,54,y,'六件均值',30,NAVY,True)
    if j<5:d.line((42,y+38,1786,y+38),'#EAF0F4',2)
for k,title,x,limit in [('met3r','MEt3R',607,.045),('lpips','LPIPS',1327,.0018)]:
    label(d,x,221,title,33,NAVY,True,'mm')
    for a in [-1,0,1]:
        px=x+245*a
        label(d,px,267,('0' if a==0 else f'{limit*a:+g}'),22,GRAY,anchor='mm')
        d.line((px,292,px,807),'#A6BECB' if not a else '#DBE6ED',2)
    values=[delta(i,k) for i in PILOT]
    for j,v in enumerate([*values,np.mean(values)]):
        assert abs(v)<limit
        y=319+j*77
        c=TEAL if v<0 else '#BB4D0D' if v>0 else GRAY
        ex=x+int(round(v/limit*245))
        if v:
            d.rounded_rectangle((min(x,ex),y-13,max(x,ex),y+13),radius=4,fill=c)
        else:
            d.ellipse((x-6,y-6,x+6,y+6),fill=c)
        label(d,x+427,y,signed(v),29,c,True,'rm')
label(d,42,878,'仅恐龙的两项指标同时下降。五灯支架的 MEt3R 降幅最大，图中灯头粘连仍然存在。',30,NAVY,True)
assert [i for i in PILOT if delta(i,'met3r')<0 and delta(i,'lpips')<0]==['X162']
assert min(PILOT,key=lambda i:delta(i,'met3r'))=='N10'
im.save(ROOT/'comparison/paired-effects.png')
