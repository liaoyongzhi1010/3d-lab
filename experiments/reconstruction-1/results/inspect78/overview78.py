"""Compare all three pipelines. Fixed plotting scale for unsigned bars and paired differences."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import csv,json,math
import numpy as np
from PIL import Image,ImageDraw
from plate78 import ROOT,BASE,font,BLUE,TEAL,INK,SLATE,LINE
from stats78 import METRICS
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def export(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def key(r):return r['split'],r['id'],r['seed'],r['contrast']
def load(folder):
    raw=[r for r in read(folder/'backend-pairs.csv') if r['contrast'].startswith('backend_')]
    assert len(raw)==180 and len(set(map(key,raw)))==180
    return {key(r):r for r in raw}
def make():
    x,y=load(ROOT),load(ROOT/'conditioned')
    assert set(x)==set(y)
    ids=set((r['split'],r['tag']) for r in read(ROOT/'pilot.csv'))
    assert len(ids)==8
    summary=[]
    all_rows=[]
    for k,r in x.items():
        t=y[k]
        rec=dict(split=r['split'],group=r['group'],id=r['id'],label=r['label'],seed=r['seed'],arm=r['contrast'][-1],
                 pilot=int((r['split'],r['id']+'-'+r['seed']) in ids))
        for m in METRICS:
            assert abs(float(r['base_'+m])-float(t['base_'+m]))<1e-9
            rec['FS_'+m]=float(r['base_'+m])
            rec['DA3_'+m]=float(r['test_'+m])
            rec['POSE_'+m]=float(t['test_'+m])
        all_rows.append(rec)
    export(ROOT/'triplets.csv',all_rows)
    for group in ('main','GSO','synthetic','transfer','side','main_exclude_pilot_ids'):
        for a in 'FA':
            pilots={r['id'] for r in all_rows if r['pilot'] and r['split']=='main'}
            rows=[r for r in all_rows if r['arm']==a and (group in (r['split'],r['group']) or
                            (group=='main_exclude_pilot_ids' and r['split']=='main' and r['id'] not in pilots))]
            assert len(rows)==dict(main=78,GSO=27,synthetic=51,transfer=6,side=6,main_exclude_pilot_ids=66)[group]
            byid=defaultdict(list)
            for r in rows:byid[r['id']].append(r)
            order={r['id']:j for j,r in enumerate(read(BASE/'stage-objects.csv'))}
            byid=dict(sorted(byid.items(),key=lambda t:order.get(t[0],t[0])))
            n=len(byid)
            ix=np.random.default_rng(7401).integers(0,n,(10000,n))
            for m in METRICS:
                raw={b:np.array([mean(r[b+'_'+m] for r in entries) for entries in byid.values()]) for b in ('FS','DA3','POSE')}
                rec=dict(group=group,arm=a,objects=n,pairs=len(rows),metric=m)
                for b in raw:
                    rec[b]=float(raw[b].mean())
                for b in ('FS','DA3'):
                    d=raw['POSE']-raw[b]
                    rec['vs_'+b]=float(d.mean())
                    rec['lo_'+b],rec['hi_'+b]=np.quantile(d[ix].mean(1),[.025,.975])
                    rec['wins_'+b]=sum(r['POSE_iou']>r[b+'_iou'] and r['POSE_lpips']<r[b+'_lpips'] for r in rows)
                    rec['losses_'+b]=sum(r['POSE_iou']<r[b+'_iou'] and r['POSE_lpips']>r[b+'_lpips'] for r in rows)
                summary.append(rec)
                if a=='F' and m in ('iou','lpips'):
                    print(group,m,*(round(rec[k],4) for k in ('FS','DA3','POSE','lo_FS','hi_FS','wins_FS','losses_FS','wins_DA3')))
    export(ROOT/'overview.csv',summary)
    return summary,all_rows
def plot(summary,all_rows):
    im=Image.new('RGB',(1830,1220),'white')
    d=ImageDraw.Draw(im)
    def t(x,y,s,sz=26,c=SLATE,b=False):d.text((x,y),str(s),font=font(sz,b),fill=c)
    t(55,31,'同一组六视图，哪种后端重建得更好？',47,INK,True)
    t(56,112,'26 件开发物体   ×   每件 3 个种子   ×   每组 6 个新机位     /     两个阶段分别比较，按物体等权',27)
    colors=[BLUE,'#997142',TEAL]
    for j,(name,c) in enumerate(zip(('FreeSplatter-O','DA3 自估机位','DA3 加机位条件'),colors)):
        x=350+420*j
        d.rounded_rectangle([x,190,x+33,210],radius=5,fill=c)
        t(x+47,178,name,28,INK,True)
    t(55,257,'上游生成',28,INK,True)
    for j,(m,mx,name) in enumerate([('iou',.85,'轮廓 IoU  ↑'),('lpips',.5,'感知距离 LPIPS  ↓')]):
        start=345+j*734
        t(start,257,name,30,INK,True)
        for k,a in enumerate('AF'):
            row=next(r for r in summary if r['group']=='main' and r['metric']==m and r['arm']==a)
            top=342+220*k
            if not j:
                t(55,top+15,'A   无引导' if a=='A' else 'F   固定深度',31,BLUE,True)
                t(55,top+72,'Zero123++' if a=='A' else 'TGS  ·  0.75',25)
                d.line((55,top+182,1772,top+182),fill=LINE,width=2)
            for h,b in enumerate(('FS','DA3','POSE')):
                v=row[b];w=520*v/mx;y=top+53*h
                d.rounded_rectangle((start,y,start+520,y+28),radius=5,fill='#ECF1F4')
                d.rounded_rectangle((start,y,start+w,y+28),radius=5,fill=colors[h])
                t(start+550,y-9,'%.4f'%v,28,colors[h],True)
    t(55,790,'固定深度下，提供机位条件的 DA3 与 FreeSplatter-O 逐组比较',33,INK,True)
    for k,g in enumerate(('main','transfer','side')):
        rows=[r for r in all_rows if r['split']==g and r['arm']=='F']
        up=sum(r['POSE_iou']>r['FS_iou'] and r['POSE_lpips']<r['FS_lpips'] for r in rows)
        down=sum(r['POSE_iou']<r['FS_iou'] and r['POSE_lpips']>r['FS_lpips'] for r in rows)
        mid=len(rows)-up-down
        y=879+78*k
        t(55,y-5,('开发集','新增 6 件 · 原机位','同 6 件 · 转 90°')[k],27,INK,True)
        x=349
        for n,c in zip((up,mid,down),(TEAL,'#BDC9D3','#B34B37')):
            w=705*n/len(rows)
            if w:d.rectangle((x,y,x+w,y+34),fill=c)
            x+=w
        for j,(v,label,c) in enumerate(((up,'两项改善',TEAL),(mid,'其余',SLATE),(down,'两项变差','#B34B37'))):
            t(1094+j*221,y-6,f'{label} {v}/{len(rows)}',24,c,True)
    t(55,1137,'两项改善要求轮廓 IoU 提高且 LPIPS 降低。其余包括单项改善以及平局。新增物体两轮共用种子 42。',24)
    im.save(ROOT/'overview.png')
if __name__=='__main__':plot(*make())
