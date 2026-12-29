"""Post-hoc inspection of X082, using the scan settings of inspect72/chair_check.py.
No part of this check enters sampling, model selection, or the two headline metrics.
"""
from compare75 import *
import numpy as np
import csv

def intervals(tile,y,threshold):
    r=np.asarray(tile)[y].astype(int)
    mask=r[:,0]-r[:,1]>threshold
    coords=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    return [(int(a),int(b-1)) for a,b in coords if b-a>=4]

def main():
    out=Image.new('RGB',(1760,1260),'white')
    d=ImageDraw.Draw(out)
    text(d,38,54,"同一把椅子，前后两面能数出几根立柱？",41,NAVY,True,'lm')
    text(d,38,112,"X082     /     同一行是同一机位，数字标出椅背中部可分辨的红色竖条数，范围表示不同扫描行的读数。",25,MUTED,False,'lm')
    for j,(arm,(name,_,color)) in enumerate(ARMS.items()):
        text(d,337+310*j,171,arm+'   '+name,28,color,True)
    rows=[]
    for k,n in enumerate((42,123,2026)):
        grids=load("X082",n)[-1]
        for u,v in enumerate((2,5)):
            y=206+(k*2+u)*159
            if u==0:
                d.line((25,y-5,1735,y-5),RULE,2)
            text(d,35,y+58,f'种子 {n}',24,NAVY,True,'lm')
            text(d,35,y+102,f'V{v}',29,MUTED,True,'lm')
            for j,arm in enumerate(ARMS):
                tile=grids[arm][v-1]
                counts=[]
                for t in (60,80):
                    for h in range(129,138):
                        ints=intervals(tile,h,t)
                        rows.append(dict(id="X082",seed=n,arm=arm,view=v,y=h,threshold=t,
                                         visible_runs=len(ints),intervals=ints))
                        counts.append(len(ints))
                lo,hi=min(counts),max(counts)
                label=str(lo) if lo==hi else f'{lo}–{hi}'
                # Identical image crop for all methods and seeds.
                xx=190+j*310
                out.paste(tile.crop((30,55,290,187)).resize((290,147),LU),(xx,y))
                if arm!='GT' and not (lo==hi==6):
                    dash(d,xx+4,y+4,282,139)
                d.rounded_rectangle((xx+6,y+6,xx+69,y+40),6,fill="white")
                text(d,xx+37,y+23,label,24,TEAL if lo==hi==6 else RED,True)
    text(d,35,1203,"GT 两个机位均为 6。红框指示读数偏离 GT 的局部。种子 42 的 F、C、O 都呈现 V2 为 6、V5 为 7 的冲突。",23,NAVY,False,'lm')
    text(d,35,1238,"此项只用于复核红色椅背，未参与生成。每个机位检查 9 行像素和 2 个颜色阈值。",23,MUTED,False,'lm')
    out.save(ROOT/'chair.png')
    with (ROOT/'chair.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    main()
