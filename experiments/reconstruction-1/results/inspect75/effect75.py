"""Show the effective intervention and the matched local output, one view per replay."""
from compare75 import *
from proof75 import table
import numpy as np

def draw():
    rows=table('proof.csv')
    assert len(rows)==24
    items=[('H05',123,5),('H01',42,3),('H19',42,2)]
    W,H=1850,1010
    img=Image.new("RGB",(W,H),"white")
    d=ImageDraw.Draw(img)
    text(d,42,56,"压低对输入眼部的注意力后，后脑发生了什么？",42,NAVY,True,"lm")
    text(d,42,118,"三个预定重放样例    /    左侧为同一机位的生成结果，右侧为 O 在同一层、同一步内重新分配的注意力。",26,MUTED,False,"lm")
    for j,(label,color) in enumerate([("输入原图",NAVY),("F   固定引导",BLUE),("O   共视约束",TEAL),("GT   真实值",NAVY)]):
        text(d,320+j*285,185,label,28,color,True)
    text(d,1575,185,"指向眼部的注意力占比",28,NAVY,True)
    vals=[]
    for i,n,v in items:
        q=[r for r in rows if r['id']==i and int(r['view'])==v and int(r['seed'])==n]
        assert len(q)==4 and all(int(r['max_rgb_diff'])==0 for r in q)
        vals.append([np.mean([float(r[k]) for r in q]) for k in ("O_before_pct","O_after_pct")])
    maxpos=np.ceil(np.max(vals))
    for k,(i,n,v) in enumerate(items):
        y=218+225*k
        d.line((32,y,W-32,y),RULE,2)
        text(d,35,y+61,i,35,NAVY,True,'lm')
        text(d,35,y+113,f'V{v}',26,MUTED,False,'lm')
        text(d,35,y+161,f'种子 {n}',24,MUTED,False,'lm')
        original,_,grids=load(i,n)
        img.paste(original.resize((203,203),LU),(219,y+11))
        x,t,w,h=regions(i)[v]
        X,Y=x-30,t-26
        a,b=w+60,h+52
        scale=min(270/a,205/b)
        size=round(a*scale),round(b*scale)
        for j,arm in enumerate(('F','O','GT'),1):
            pos=round(320+285*j-size[0]/2),round(y+112-size[1]/2)
            img.paste(grids[arm][v-1].crop((X,Y,X+a,Y+b)).resize(size,LU),pos)
            dash(d,pos[0]+round((x-X)*scale),pos[1]+round((t-Y)*scale),round(w*scale),round(h*scale))
        for j,z in enumerate(vals[k]):
            yy=y+78+67*j
            color=MUTED if j==0 else TEAL
            text(d,1340,yy,'调节前' if j==0 else '调节后',24,color,True,'lm')
            d.rectangle((1435,yy-13,1680,yy+13),fill=FILL)
            d.rectangle((1435,yy-13,1435+245*z/maxpos,yy+13),fill=color)
            text(d,1810,yy,f'{z:.2f}%',27,color,True,'rm')
    d.line((32,893,W-32,893),RULE,2)
    text(d,42,929,"右侧统计红框内所有查询点，按 10 个头和第 11、15、19、23 步取平均。调节前后使用相同的 Q、K。",24,MUTED,False,'lm')
    text(d,42,972,"调节前和调节后都沿用 O 的去噪过程，不能把这组百分比直接解释为两张输出图之间的差值。",24,MUTED,False,'lm')
    img.save(ROOT/'effect.png')

if __name__=='__main__':
    draw()
