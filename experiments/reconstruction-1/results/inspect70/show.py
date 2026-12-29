"""Assemble measured inputs and six depth views. No editing of model output pixels."""
from common import *
import csv
sys.path.insert(0,str(home.parent/'inspect69'))
import panels as v
from PIL import ImageDraw
def views(i,which,mode):
    with Image.open(home/mode/i/(which+'.png')) as raw:
        rgba=raw.convert('RGBA')
        t=Image.new('RGB',raw.size,'#263648')
        t.paste(rgba,mask=rgba.getchannel('A'))
        return [t.crop((x,y,x+320,y+320)) for y in (0,320,640) for x in (0,320)]
def main(mode,arms):
    base=home/('figures-'+mode);base.mkdir(exist_ok=True)
    rows=list(csv.DictReader((home/(mode+'-objects.csv')).open(encoding='utf-8-sig')))
    data={(r['id'],r['arm']):r for r in rows}
    labs=dict(F='灰度 · 固定',K='灰度 · 校准',C='彩色 · 固定',B='彩色 · 校准',GT='真实渲染')
    cols={'F':v.navy,'K':v.violet,'C':v.teal,'B':'#895235','GT':v.gray}
    s=227;step=s+5;w=222+6*step+18
    for t in plan:
        i=t['id'];n=t['seed']
        if not (home/mode/i/'meta.json').exists():continue
        im=Image.new('RGB',(w,124+step*(len(arms)+1)+78),'#FAFCFE')
        d=ImageDraw.Draw(im);v.label(d,(22,38),i+'    '+t['label']+'    /    TGS 预测深度',29,v.navy,True)
        v.label(d,(w-20,38),'单图输入      ·      六视角轮廓 IoU 越高越好',21,v.gray,False,'rm')
        v.label(d,(107,87),'单张输入图',22,v.navy,True,'mm')
        for k in range(6):v.label(d,(222+step*k+s//2,87),'V'+str(k+1),22,v.navy,True,'mm')
        im.paste(v.frames(i,n,'input').resize((151,151),Image.Resampling.LANCZOS),(31,122))
        for j,arm in enumerate(list(arms)+['GT']):
            a=122+j*step
            if arm=='GT':
                tiles=v.frames(i,n,'GT');sub='仅供核对'
            else:
                tiles=views(i,arm,mode);r=data[(i,arm)]
                sub=f"τ {float(r['tau']):.2f}    IoU {float(r['iou']):.3f}"
            b=167 if j==0 else s//2-20
            v.label(d,(17,a+b),arm+'    '+labs[arm],22,cols[arm],True)
            v.label(d,(17,a+b+37),sub,18,v.gray)
            for k in range(6):v.paste(d,im,tiles,k,222+step*k,a,s,v.boxes.get(i,{}).get(str(k+1)))
        v.label(d,(21,im.height-41),'红框仅为观察区域。深蓝为背景。各组使用相同相机，深度在每个视角内分别编码。校准只使用输入轮廓。',20,v.gray)
        v.save(im,base/(i+'.jpg'))
if __name__=='__main__':
    for a in sys.argv[1:]:
        main(a,'FKCB' if a=='data' else 'FK')
