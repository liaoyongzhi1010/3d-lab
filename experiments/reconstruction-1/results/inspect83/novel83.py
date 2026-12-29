"""Generate an offline GeoLRM gallery from the scored 6-view reconstructions."""
from geomosaic83 import *
import html
from collections import defaultdict
import numpy as np
def build():
    dest=HERE/'novel';dest.mkdir(exist_ok=True)
    outcome=read(HERE/'csource83.json')
    with open(HERE/'geo-pairs.csv',encoding='utf-8-sig') as fd:rows={(r['key'],r['arm']):r for r in csv.DictReader(fd) if r['arm'] in 'AFC'}
    controls=[]
    for k in sorted(set(k for k,a in rows),key=lambda k:(k!='H05-123',outcome[k+'-C'].endswith('-F'),k)):
        item=rows[k,'F']
        name=item['label'];seed=item['seed'];i=item['id']
        corrected=outcome[k+'-C'].endswith('-S')
        dirs=[HERE/'geo'/(k+'-A'),GEO/'geo'/k,HERE/'geo'/(k+'-S') if corrected else GEO/'geo'/k]
        sets=[[rgb(d/f'N{j}.png') for j in range(1,7)] for d in dirs]
        gt=rgb(BASE/'gt'/i/'novel.png')
        sets.append([gt.crop((320*j,0,320*(j+1),320)) for j in range(6)])
        w,h=COLS[-1]+344,ROWS[0]+327*4+73
        out=Image.new('RGB',(w,h),'white');draw=ImageDraw.Draw(out)
        label(draw,24,45,f'{name}   /   {i}    ·    种子 {seed}',37,INK,True,'lm',970)
        label(draw,w-25,45,'GeoLRM    /    3DGS 新机位    ·    '+('C 采用校正' if corrected else 'C 沿用 F'),30,GREEN,True,'rm')
        draw.line((24,89,w-24,89),fill=LINE,width=2)
        for j,(az,el) in enumerate(ANGLES):label(draw,COLS[j]+160,122,f'N{j+1}     {az}°  /  {el}°',25,SLATE,True)
        for row,(a,text,fg,bg) in enumerate([('A','无引导',SLATE,'#EEF2F5'),STYLES[0],('C','保守校正',GREEN,'#E8F6F3'),STYLES[-1]]):
            y=ROWS[0]+327*row
            draw.rounded_rectangle((24,y,COLS[0]-8,y+319),radius=15,fill=bg)
            label(draw,175,y+65,a,44,fg,True);label(draw,175,y+125,text,31,fg,True)
            if a!='GT':
                q=rows[k,a]
                for hgt,m,t in [(211,'IoU    ↑','iou'),(256,'LPIPS ↓','lpips')]:
                    label(draw,60,y+hgt,m,24,SLATE,False,'lm')
                    label(draw,290,y+hgt,f"{float(q[t]):.4f}",26,INK,True,'rm')
            else:label(draw,175,y+229,'只用于评分与对照',24,SLATE)
            for j,frame in enumerate(sets[row]):out.paste(frame,(COLS[j],y))
        label(draw,24,h-39,'同列为同一机位，单格保留全部 320 × 320 像素。左侧为六个新机位的平均值。',24,SLATE,False,'lm')
        save(out,dest/(k+'.png'),{'key':k,'source':outcome[k+'-C']})
        controls.append('<option value="'+k+'">'+html.escape(name+'  ·  '+k+('  校正' if corrected else ''))+'</option>')
        if k=='H05-123':
            from geomosaic83 import STYLES as labels
            original=labels[1];labels[1]=('C','保护后校正',GREEN,'#E5F5F1')
            detail(sets[1:]).save(HERE/'compare-GeoLRM.png');labels[1]=original
            for a,folder in zip('AFC',dirs):
                ply=HERE/'examples'/('H05-123-'+a+'.ply')
                if ply.exists():assert digest(ply)==read(folder/'record.json')['ply']
    assert len(controls)==78
    page="""<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>重建后的新视角 · GeoLRM</title>
<style>body{font:16px system-ui;margin:1.2em auto;padding:0 2%;color:#132F48;max-width:1500px}select,button{font:inherit;padding:.55em;border:1px solid #acc1d1;border-radius:7px;color:#183c58;background:white}button{cursor:pointer}a{color:#067160}img{width:100%}nav{display:flex;gap:9px;flex-wrap:wrap;align-items:center}h1{font-size:1.5em}</style>
<h1>重建后的六个新视角</h1><p>26 件物体，共 78 组。前四组通过了保护检查，其他 74 组沿用固定引导。点击图片查看原尺寸。</p>
<nav><button id="prev">上一组</button><select id="sel">"""+''.join(controls)+"""</select><button id="next">下一组</button><span id="idx"></span> · <a href="../report.html">生成六视图</a></nav>
<a id="full" href="H05-123.png"><img id="plate" alt="无引导、固定深度引导、保守校正及真值的六视角对照" src="H05-123.png"></a>
<script>const s=document.getElementById('sel');function draw(i){s.selectedIndex=(i+s.length)%s.length;document.getElementById('idx').textContent=(s.selectedIndex+1)+' / '+s.length;document.getElementById('plate').src=document.getElementById('full').href=s.value+'.png'}s.onchange=()=>draw(s.selectedIndex);document.getElementById('prev').onclick=()=>draw(s.selectedIndex-1);document.getElementById('next').onclick=()=>draw(s.selectedIndex+1);draw(0)</script></html>"""
    (dest/'index.html').write_text(page)
    print('GeoLRM',len(controls),'sets')
if __name__=='__main__':build()
