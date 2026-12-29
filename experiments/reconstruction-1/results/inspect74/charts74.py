"""Two-metric view of repeated trials. No compound score, seed selection or weighting."""
import csv
from stats74 import HERE,PILOT
from compare74 import Image,ImageDraw,label,NAVY,GRAY

rows=list(csv.DictReader((HERE/'observations.csv').open(encoding='utf-8-sig')))
seeds=['42','123','2026']
im=Image.new('RGB',(2000,1135),'white')
d=ImageDraw.Draw(im)
label(d,44,64,'高斯校正在不同种子下是否稳定？',46,NAVY,True)
label(d,1952,62,'6 件物体　/　18 个配对　/　同一位置对照 F',28,GRAY,False,'rm')
label(d,46,133,'上行是 MEt3R 变化，下行是 LPIPS 变化。负值为误差降低。不同种子独立配对。',29,GRAY)
d.line((44,187,1955,187),'#C5D9E1',3)
label(d,46,249,'物体',28,NAVY,True)
label(d,46,302,'随机种子',24,GRAY)
for j,(a,method) in enumerate([('G','基础高斯校正'),('U','加入视角自适应')]):
    start=312+837*j
    label(d,start+395,235,a+'　'+method+'  相对 F',32,NAVY,True,'mm')
    wins=0
    for k,s in enumerate(seeds):
        left=start+266*k
        label(d,left+128,301,s,26,GRAY,True,'mm')
        for l,i in enumerate(PILOT):
            r=next(r for r in rows if r['id']==i and r['seed']==s)
            yy=337+107*l
            if not k and not j:
                label(d,44,yy+50,i,23,GRAY)
                label(d,134,yy+50,r['label'],27,NAVY,True)
            vals=[float(r[a+'_'+m])-float(r['F_'+m]) for m in ('met3r','lpips')]
            win=all(x<0 for x in vals)
            wins+=win
            fill='#DAF1EB' if win else '#FBEDE3' if min(vals)>0 else '#F0F3F6'
            d.rounded_rectangle((left,yy,left+254,yy+97),9,fill)
            for u,v in enumerate(vals):
                label(d,left+127,yy+28+40*u,f'{v:+.5f}',27,'#00685B' if v<0 else '#A24418' if v>0 else GRAY,False,'mm')
    label(d,start+395,1020,f'两项同时降低　{wins} / 18',29,NAVY,True,'mm')
label(d,44,1090,'绿色底表示两项误差都降低，橙色底表示两项都升高。灰色底表示两项变化方向不同或有持平。',25,GRAY)
im.save(HERE/'seeds.png')
