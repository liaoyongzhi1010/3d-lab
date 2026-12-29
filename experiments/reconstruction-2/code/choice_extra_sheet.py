"""CPU-only locked scene and ROI overview, no targets or generative outputs."""
from choice_extra_lock import d, out, bucket, sha, json, csv
from choice_panel import font, INK, SUB, RED
from PIL import Image,ImageDraw
import numpy as np
panels=json.loads((out/'choices.json').read_text())
sel={int(x['name']):x for x in csv.DictReader((out/'selection.csv').open())}
assert len(panels)==len(sel)==6
canvas=Image.new('RGB',(1512,1184),'white')
draw=ImageDraw.Draw(canvas)
def label(x,y,value,size=22,color=INK):
    draw.text((x,y),value,font=font(size),fill=color,anchor="lm")
label(30,39,'新增六景   /   首帧与 Flash3D 大视角渲染',30)
label(794,40,'锁定红框   200 × 124 像素     ·     未使用生成结果及目标实拍',21,SUB)
for j,r in enumerate(panels):
    n,k=r['n'],r['scene']
    x0,y0=30+j%2*740,78+j//2*362
    src=d/bucket(n)/k/'source.png'
    flash=d/k/'W.png'
    assert sha(src)==sel[n]['source_sha'] and sha(flash)==sel[n]['coarse_sha']
    label(x0,y0+17,f"{n:03d}   {r['title']}     /     {r['angle']:.2f}°",23)
    label(x0+364,y0+17,r['focus'],20,SUB)
    for i,q in enumerate([src,flash]):
        x=x0+364*i
        p=Image.open(q).convert('RGB')
        assert p.size==(512,320)
        canvas.paste(p.resize((352,220),Image.Resampling.LANCZOS),(x,y0+46))
        if i:
            a,b=r['x'],r['y']
            s=352/512
            draw.rectangle((x+round(s*a),y0+46+round(s*b),x+round(s*(a+200))-1,y0+46+round(s*(b+124))-1),outline=RED,width=3)
        label(x,y0+294, 'Flash3D   /   目标机位' if i else '实拍首帧   /   唯一输入',19,SUB)
    draw.line((x0,y0+332,x0+716,y0+332),fill='#DFE5E9',width=1)
canvas.save(out/'selection.jpg',quality=95,subsampling=0)
print(sha(out/'selection.jpg'))
