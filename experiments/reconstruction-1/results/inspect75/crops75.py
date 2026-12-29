"""Same crop across all methods, seeds, and GT. No score or outcome filtering."""
from compare75 import *

def sheet(toys):
    specs = ([('H05',5,'举手玩偶'),('H01',3,'正面挥手'),('H19',2,'反向举臂')] if toys else
             [('X082',5,'椅背与座板'),('N24',5,'工具齿尖'),('X162',5,'腿脚连接')])
    batches = []
    for i,v,name in specs:
        for seed in (42,123,2026):
            result = load(i,seed)
            if result is not None:
                batches.append((i,v,name,seed,result[-1]))
    if not batches:
        return
    h,w,left,top = 183,272,280,146
    out=Image.new('RGB',(left+w*5+12,top+len(batches)*h+69),'white')
    d=ImageDraw.Draw(out)
    text(d,28,39,'后脑的眼样斑' if toys else '椅背、齿间和腿脚的局部结构',35,NAVY,True,'lm')
    text(d,out.width-25,39,'同一机位、同一区域，按随机种子排列',24,MUTED,False,'rm')
    for j,(arm,(label,_,color)) in enumerate(ARMS.items()):
        text(d,left+(j+.5)*w,108,arm+'   '+label,26,color,True)
    for k,(i,v,name,seed,grids) in enumerate(batches):
        y=top+h*k
        d.line((14,y,out.width-14,y),RULE,4 if seed==42 else 1)
        text(d,29,y+49,f'{i}  /  V{v}',29,NAVY,True,'lm')
        text(d,29,y+91,name,24,NAVY,False,'lm')
        text(d,29,y+133,f'种子 {seed}',23,MUTED,False,'lm')
        x,t,a,b=regions(i)[v]
        # Give context to the boxed region. Keep the full torso edge or tooth tips visible.
        X,Y,A,B={'X082':(26,45,265,172),'N24':(53,19,222,144),
                 'X162':(102,114,192,137)}.get(i,(x-26,t-18,a+52,b+36))
        scale=min((w-8)/A,(h-12)/B)
        size=(round(A*scale),round(B*scale))
        for j,arm in enumerate(ARMS):
            pos=round(left+(j+.5)*w-size[0]*.5),round(y+(h-size[1])*.5)
            crop=grids[arm][v-1].crop((X,Y,X+A,Y+B))
            out.paste(crop.resize(size,LU),pos)
            dash(d,pos[0]+round((x-X)*scale),pos[1]+round((t-Y)*scale),round(a*scale),round(b*scale))
    text(d,24,out.height-32,'红框沿用注意力诊断时的观察区。完整六视图见图册。GT 只用于核对。',24,MUTED,False,'lm')
    out.save(ROOT/('toys.jpg' if toys else 'parts.jpg'),quality=96,subsampling=0)

if __name__=='__main__':
    sheet(True)
    sheet(False)
