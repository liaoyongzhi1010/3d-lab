"""Paired input-pose check. No model output is used in making either input."""
from pathlib import Path
import json,csv,sys
from PIL import Image,ImageDraw
from plate77 import ROOT, INK,SLATE,TEAL,BLUE, read, label, six, digest
import numpy as np

arms=['transfer','side']
def readrows(p):
    with p.open(encoding='utf-8-sig') as f:return {r['id']:r for r in csv.DictReader(f)}
def check():
    result=[]
    for n,a in enumerate(arms):
        p=ROOT/a
        src=read(p/'selection.json')
        if n:assert src['parent_selection']==digest(ROOT/'transfer/selection.json')
        pairs=readrows(p/'novel-pairs.csv')
        assert len(pairs)==6
        for t in src['cases']:
            i=t['id'];r=pairs[i]
            b=p/'bases'/i
            m=read(b/'source.json')
            assert m['object_id']==t['object_id']
            assert m['selection']==digest(p/'selection.json')
            for f,k in [('input.png','input'),('reference.png','reference'),('GT.png','gt'),('gt-mask.png','gt_mask')]:
                assert m[k]==digest(b/f),(f,i)
            assert m['novel_meta']==digest(p/'gt'/i/'meta.json')
            for key in 'AF':
                d=p/'front/scored'/f'{i}-42-{key}'
                assert read(d/'metadata.json')['metrics']==digest(d/'metrics.json')
                score=read(d/'metrics.json')
                assert score['sha']==digest(p/'runs'/(i+'-42')/(key+'.png'))
                assert score['gt']==m['gt'] and score['gt_mask']==m['gt_mask']
                for metric in ['lpips','met3r','iou']:
                    assert abs(np.mean([v[metric] for v in score['views']])-float(r[key+'_'+('gen_' if metric!='met3r' else '')+metric]))<1e-7
            out=dict(id=i,asset=m['object_id'],input_deg=n*90)
            for k in ['met3r','gen_lpips','iou','lpips']:
                for arm in ['A','F','delta']:out[arm+'_'+k]=r[arm+'_'+k]
            for k in ['front_both','final_both','all_four']:out[k]=int(r[k])
            result.append(out)
    result.sort(key=lambda r:(r['id'],r['input_deg']))
    with (ROOT/'sensitivity.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=result[0],lineterminator='\n')
        w.writeheader();w.writerows(result)
    for key in ['front_both','final_both','all_four']:
        print(key, [[r['id'] for r in result if r[key] and r['input_deg']==deg] for deg in [0,90]])
    for r,s in zip(result[::2],result[1::2]):assert r['asset']==s['asset'] and r['id']==s['id']
    for n in (0,90):
        q=[r for r in result if r['input_deg']==n]
        print(n,'means',*[round(float(np.mean([float(r[k]) for r in q])),5) for k in ['A_met3r','F_met3r','A_gen_lpips','F_gen_lpips','A_iou','F_iou','A_lpips','F_lpips']])
        print('MEt3R if Q06 omitted for sensitivity',np.mean([float(r['delta_met3r']) for r in q if r['id']!='Q06']))
def figure():
    canvas=Image.new('RGB',(2070,1515),'white');d=ImageDraw.Draw(canvas)
    tx=lambda x,y,s,size=28,c=INK,b=False,an='lm':label(d,x,y,s,size,c,b,an)
    tx(39,58,'同一物体换个输入角度，缺失的部件能否出现？',48,INK,True)
    tx(40,119,'两个角度都使用同一个种子 42。每行比较同一机位的 A、F 和真值。换行时相机随输入一起旋转。',29,SLATE)
    for col,name in enumerate(['输入视角','输入图','预测深度','A 无引导','F 固定引导','GT 真值']):
        tx(178+341*col,196,name,32,TEAL if col in [2,4] else INK,True,'mm')
    for j,(i,title) in enumerate([('Q03','咖啡杯'),('Q06','橡胶锤')]):
        for n,a in enumerate(arms):
            p=ROOT/a;b=p/'bases'/i;tag=i+'-42'
            top=233+303*(2*j+n);ix=[1,0][n]
            d.rounded_rectangle((27,top,330,top+286),14,fill='#eaf5f4' if n else '#eef3f9')
            for h,s in enumerate([i+'  '+title,['原机位','转 90°'][n],['观察 V2','观察 V1'][n]]):tx(178,top+69+h*75,s,31,SLATE if h==2 else INK,h==0,'mm')
            im=Image.open(b/'input.png').convert('RGBA')
            inp=Image.new('RGB',im.size,'#9ba8b0');inp.paste(im,(0,0),im)
            items=[inp]+[list(six(f))[ix] for f in [b/'raw.png',p/'runs'/tag/'A.png',p/'runs'/tag/'F.png',b/'GT.png']]
            for col,img in enumerate(items):canvas.paste(img.resize((288,288),Image.Resampling.LANCZOS),(376+341*col,top))
    tx(38,1471,'第一、三行中杯把和锤柄被遮挡。第二、四行中 A 和 F 都能生成这些部件，不能把恢复归功于深度引导。',28,SLATE)
    canvas.save(ROOT/'visibility.jpg',quality=95,subsampling=0)
figure()
if '--figure' not in sys.argv:check()
