"""Three-seed averages; these are matched views, not unpaired catalog scores."""
from analyze80 import *
from PIL import Image, ImageDraw
from gallery80 import INK,SUB,font
def main():
    obj=list(csv.DictReader((ROOT/'objects.csv').open(encoding='utf-8-sig')))
    tools=list(names.values());labels={r['id']:l for r,l in subjects().values()}
    colors=['#647990','#007d73','#ac4b18']
    table={(r['object'],r['model']):r for r in obj}
    keys=sorted(labels,key=lambda i:(table[i,tools[0]]['group']=='GSO',i))
    assert len(keys)==26
    im=Image.new('RGB',(1534,1500),'white');d=ImageDraw.Draw(im)
    def text(x,y,s,z=22,c=INK,b=False,a='lm'):
        d.text((x,y),s,font=font(z,b),anchor=a,fill=c)
    text(36,46,'三种重建方法在 26 个物体上的表现',39,INK,True)
    text(36,101,'每个物体的三个种子等权，每个种子评估六个新机位。底色标出该行的最佳值。',24,SUB)
    for x,t in [(595,'轮廓 IoU ↑'),(1190,'感知距离 LPIPS ↓')]:text(x,164,t,28,INK,True,'mm')
    text(35,214,'物体',23,INK,True)
    for x in [405,1000]:
        for j,t in enumerate(tools):text(x+j*190,214,t,22,colors[j],True,'mm')
    y=254
    groups=[('合成物体  ·  17 件','synthetic'),('扫描物体  ·  9 件','GSO')]
    for title,group in groups:
        d.rectangle((25,y-12,1508,y+25),fill='#eff4f9');text(35,y+6,title,22,INK,True)
        y+=50
        for k in keys:
            if table[k,tools[0]]['group']!=group: continue
            text(34,y,k,20,SUB);text(108,y,labels[k],21)
            for x,metric,opt in [(405,'iou',max),(1000,'lpips',min)]:
                v=[float(table[k,t][metric]) for t in tools]
                for j,u in enumerate(v):
                    t=x+j*190
                    if opt(v)==u:d.rounded_rectangle((t-80,y-17,t+80,y+17),6,fill=['#e5ecf4','#d7f4ec','#fff0df'][j])
                    text(t,y,f'{u:.4f}',22,colors[j] if opt(v)==u else INK,opt(v)==u,'mm')
            y+=41
    text(36,1464,'FreeSplatter-O 自估机位。GeoLRM 和 SplatAnything 使用生成器的名义相机。真值仅用于评分。',22,SUB)
    im.save(ROOT/'by-object.png')
    with (ROOT/'camera-check.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['subset','model','pairs','iou','lpips','psnr','union_psnr'])
        for group in ('lower_half','upper_half'):
            rows=sorted(plan(),key=lambda r:read(BASE/'fields'/key(r)/'F-field.json')['poses_mean_error_deg'])
            rows=rows[:39] if group=='lower_half' else rows[39:]
            for m in methods:
                dat=np.stack([load(m,r)[0] for r in rows]).mean((0,1))
                w.writerow([group,names[m],len(rows),*dat[:4]])
if __name__=='__main__':main()
