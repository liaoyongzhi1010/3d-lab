"""Offline F vs S audit. Only PNG/JPEG review plates are written to review/.

Run python3 -B review83.py with Pillow, NumPy and a Chinese font. CH3_PROJECT
contains inspect77 and inspect69. CH3_ARCHIVE can override inspect69/archive.
No geometry, output, metadata or score is recomputed or edited.
"""
from pathlib import Path
import os, hashlib, json
from functools import lru_cache
from PIL import Image, ImageFont, ImageDraw
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(os.getenv('CH3_PROJECT',HERE.parent))
ARCH=Path(os.getenv('CH3_ARCHIVE',ROOT/'inspect69/archive'))
OUT=HERE/'review'
FONT=os.getenv('CJK_FONT','/System/Library/Fonts/Hiragino Sans GB.ttc')
INK='#112F45'
DIM='#456078'
BLUE='#215EA8'
GREEN='#00695F'
RED='#CE1A35'
RULE='#CCD9E5'
LIGHT='#F2F6FA'
LANCZOS=Image.Resampling.LANCZOS
NAMES={'H01':'正面挥手','H02':'小狗','H05':'举手玩偶','H14':'伸手玩偶','H19':'反向举臂',
       'X162':'恐龙','X206':'螺旋桨飞机','X210':'玩具小桌','X211':'红色飞机','X212':'双头龙玩具'}

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def grid(p,mode='RGB'):
    ar=np.asarray(Image.open(p).convert(mode))
    assert ar.shape[:2]==(960,640)
    return np.stack([ar[(i//2)*320:(i//2+1)*320,(i%2)*320:(i%2+1)*320] for i in range(6)])

@lru_cache(None)
def font(size,bold):
    try:return ImageFont.truetype(FONT,size,index=int(bold))
    except OSError:return ImageFont.truetype(FONT,size)

def label(d,x,y,s,size=24,fill=INK,bold=False,anchor='lm'):
    d.text((x,y),s,font=font(size,bold),fill=fill,anchor=anchor)

def dash(d,x,y,b,scale=1):
    left,top,right,bottom=b
    u,v=x+round(left*scale),y+round(top*scale)
    a,c=x+round(right*scale),y+round(bottom*scale)
    for color,width in [('white',5),(RED,3)]:
        for start in range(u,a,11):
            for t in (v,c):
                d.line((start,t,min(a,start+7),t),color,width)
        for start in range(v,c,11):
            for t in (u,a):
                d.line((t,start,t,min(c,start+7)),color,width)

def rgba(p,side):
    frame=Image.open(p).convert('RGBA')
    canvas=Image.new('RGB',frame.size,'#E9F0F5')
    canvas.paste(frame,mask=frame.getchannel('A'))
    return canvas.resize((side,side),LANCZOS)

def coords(diff):
    y,x=np.where(diff)
    l,t,r,b=int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)
    frame=max(3,l-5),max(3,t-5),min(317,r+5),min(317,b+5)
    side=min(320,max(r-l+52,b-t+52,90))
    xx=min(max(0,(l+r-side)//2),320-side)
    yy=min(max(0,(t+b-side)//2),320-side)
    return frame,(xx,yy,xx+side,yy+side)

def audit(row):
    i,n=row['id'],row['seed']
    tag=f'{i}-{n}'
    p=HERE/'runs'/(tag+'-S')
    m=read(p/'meta.json')
    assert (m['id'],m['seed'],m['arm'])==(i,n,'S')
    assert m['script']==sha(HERE/'surface83.py')
    assert m['reference']==row['reference'] and m['depth']==row['depth']
    assert m['geometry']==sha(HERE/'geometry'/f'{i}-40.npz')
    src=ARCH/row['F'][0]
    assert sha(src)==row['F'][1]==m['source_rgb']
    assert sha(p/'change.png')==m['modified'] and sha(p/'rgb.png')==m['rgb']
    truth=ARCH/'inspect65/bases'/i
    gt=truth/'GT.png'
    other=ROOT/'inspect65/bases'/i/'GT.png'
    if other.exists():assert sha(gt)==sha(other)
    assert sha(truth/'reference.png')==row['reference'] and sha(truth/'raw.png')==row['depth']
    if (src.parent/'score_F.json').exists(): assert read(src.parent/'score_F.json')['gt']==sha(gt)
    f,s=grid(src),grid(p/'rgb.png')
    diff=np.any(f!=s,axis=-1)
    mask=grid(p/'change.png','L')>0
    assert not np.any(diff&~mask) and int(mask.sum())==m['pixels']
    if not diff.any():return None
    z=grid(gt)
    crops={int(v):coords(diff[v]) for v in np.flatnonzero(diff.any((1,2)))}
    return dict(key=tag,id=i,seed=n,images=[f,s,z],diff=diff,mask=mask,crops=crops,
                ref=truth/'input.png',regions=m['regions'],details=m['details'])

def plate(data):
    i,n=data['id'],data['seed']
    c=data['crops']
    w=2250
    base=1190
    out=Image.new('RGB',(w,base+337),'white')
    d=ImageDraw.Draw(out)
    label(d,34,48,f"{i}   /   {NAMES[i]}     ·     种子 {n}",40,INK,True)
    label(d,w-32,49,f"改动 {len(c)} 个视角     /     实际改变 {data['diff'].sum():,} 个像素     /     候选掩码 {data['mask'].sum():,} 个像素",27,DIM,False,'rm')
    d.line((30,90,w-28,90),RULE,2)
    label(d,155,129,'输入原图',26,INK,True,'mm')
    for j in range(6):
        label(d,438+326*j,129,'V'+str(j+1),28,RED if j in c else INK,True,'mm')
    out.paste(rgba(data['ref'],220),(36,159))
    labels=[('F','固定深度引导',BLUE),('S','局部修补',GREEN),('GT','同机位真值',DIM)]
    for k,(key,title,color) in enumerate(labels):
        y=158+k*326
        label(d,144,y+(250 if k==0 else 133),key,34,color,True,'mm')
        label(d,144,y+(296 if k==0 else 182),title,24,color,True,'mm')
        for v,im in enumerate(data['images'][k]):
            x=278+326*v
            out.paste(Image.fromarray(im),(x,y))
            if v in c:dash(d,x,y,c[v][0])
    d.rounded_rectangle((26,1152,w-24,1511),12,fill=LIGHT)
    label(d,45,1193,'逐视角放大',30,INK,True)
    label(d,45,1260,'红框标出真实改动范围。',22,DIM)
    label(d,45,1309,'右侧为同一位置的原图裁剪。',22,DIM)
    label(d,45,1358,'未对齐局部结构。',22,DIM)
    label(d,45,1407,'真值只用于核查。',22,DIM)
    label(d,45,1456,'框内变化可能有误。',22,DIM)
    assert len(c)<=3
    pitch=1840/len(c)
    side=min(252,int((pitch-26)/3))
    for idx,(v,(_,box)) in enumerate(c.items()):
        cx=int(366+(idx+.5)*pitch)
        label(d,cx,1191,f"V{v+1}    ·    {int(data['diff'][v].sum())} 个像素变化",25,INK,True,'mm')
        for arm,(key,title,color) in enumerate(labels):
            x=cx+(arm-1)*(side+5)
            label(d,x,1235,key,23,color,True,'mm')
            patch=Image.fromarray(data['images'][arm][v]).crop(box).resize((side,side),LANCZOS)
            out.paste(patch,(x-side//2,1381-side//2))
    out.save(OUT/(data['key']+'.jpg'),quality=97,subsampling=0,optimize=True)

def overview(records,name,title):
    # All changed views on this page, no success-based filtering.
    rows=[(r,v) for r in records for v in r['crops']]
    w=1660; pitch=185
    out=Image.new('RGB',(w,161+pitch*len(rows)+60),'white')
    d=ImageDraw.Draw(out)
    label(d,30,47,title,35,INK,True)
    label(d,w-32,47,f"{len(records)} 组    /    {len(rows)} 个改动机位",25,DIM,False,'rm')
    d.line((30,87,w-30,87),RULE,2)
    for x,t in [(30,'物体与机位'),(280,'输入'),(491,'F  全图'),(700,'F  固定引导'),(920,'S  局部修补'),(1150,'GT  真值'),(1388,'改动位置')]:
        label(d,x,125,t,23,INK,True)
    for idx,(r,v) in enumerate(rows):
        y=161+pitch*idx
        box,clip=r['crops'][v]
        d.line((24,y-6,w-24,y-6),RULE,2)
        label(d,30,y+36,f"{r['id']}  /  V{v+1}",25,INK,True)
        label(d,30,y+84,NAMES[r['id']],22,DIM)
        label(d,30,y+132,f"种子 {r['seed']}",22,DIM)
        out.paste(rgba(r['ref'],170),(248,y))
        full=Image.fromarray(r['images'][0][v]).resize((170,170),LANCZOS)
        out.paste(full,(463,y))
        dash(d,463,y,box,170/320)
        for j in range(3):
            out.paste(Image.fromarray(r['images'][j][v]).crop(clip).resize((170,170),LANCZOS),(682+220*j,y))
        overlay=Image.fromarray(r['images'][0][v]).convert('L').convert('RGB')
        overlay.paste(RED,mask=Image.fromarray(r['diff'][v].astype(np.uint8)*255),box=(0,0,320,320))
        out.paste(overlay.crop(clip).resize((170,170),LANCZOS),(1342,y))
        label(d,1524,y+66,f"{int(r['diff'][v].sum())}",21,RED,True)
        label(d,1524,y+105,"像素",20,DIM)
    label(d,30,out.height-34,"红框按 F、S 的逐像素差自动生成。真值同机位等坐标裁剪，未做局部配准，不能直接据此判断修复。",23,DIM)
    out.save(OUT/(name+'.jpg'),quality=96,subsampling=0,optimize=True)

def counterexamples(records):
    lookup={r['key']:r for r in records}
    selection=[
        ('H05-123',5,'后脑眼样斑消失','可见改善'),
        ('H02-123',4,'侧脸真眼被擦掉','误删'),
        ('X206-2026',2,'白色轮毂被涂黑','误删'),
        ('X212-2026',3,'后脚被涂成灰色','误删'),
    ]
    out=Image.new('RGB',(1790,1250),'white')
    d=ImageDraw.Draw(out)
    label(d,30,49,'同样的局部修补，哪些细节被擦掉了？',39,INK,True)
    label(d,1753,49,'固定深度引导 F    /    局部修补 S',25,DIM,False,'rm')
    for x,t in [(118,'输入原图'),(373,'F  定位'),(654,'F  放大'),(939,'S  放大'),(1224,'GT  同机位')]:
        label(d,x,127,t,26,INK,True,'mm')
    label(d,1411,127,'局部观察',26,INK,True)
    for j,(key,v,desc,judge) in enumerate(selection):
        r=lookup[key]
        box,clip=r['crops'][v-1]
        y=168+j*249
        d.line((27,y-11,1758,y-11),RULE,2)
        out.paste(rgba(r['ref'],190),(23,y+19))
        full=Image.fromarray(r['images'][0][v-1]).resize((225,225),LANCZOS)
        out.paste(full,(261,y))
        dash(d,261,y,box,225/320)
        for a in range(3):
            out.paste(Image.fromarray(r['images'][a][v-1]).crop(clip).resize((225,225),LANCZOS),(542+285*a,y))
        label(d,1411,y+35,f"{r['id']}    /    V{v}",27,INK,True)
        label(d,1411,y+80,f"种子 {r['seed']}",23,DIM)
        label(d,1411,y+137,judge,24,GREEN if j==0 else RED,True)
        label(d,1411,y+180,desc,26,INK,True)
    label(d,30,1200,'红框标出 F 与 S 的实际改动范围。展示样例按观察结果挑选，完整复核包含全部 17 个发生改动的物体与种子组合。',24,DIM)
    out.save(OUT/'counterexamples.jpg',quality=97,subsampling=0,optimize=True)

def main():
    OUT.mkdir(exist_ok=True)
    plan=read(ROOT/'inspect77/plan.json')
    assert len({(r['id'],r['seed']) for r in plan})==len(plan)
    records=sorted(filter(None,map(audit,plan)),key=lambda r:(r['id'],r['seed']))
    print('all',len(plan),'changed',len(records),'objects',len(set(r['id'] for r in records)))
    print('views',sum(len(r['crops'])for r in records),'hits',sum(len(r['regions'])for r in records),
          'mask',sum(r['mask'].sum()for r in records),'actual',sum(r['diff'].sum()for r in records))
    for r in records:
        print(r['key'],[(v+1,int(r['diff'][v].sum()))for v in r['crops']])
        plate(r)
    counterexamples(records)
    for ids,filename,name in [({'H01','H02','H05','H14'},'front','玩偶与小狗'),({'H19'},'raised','反向举臂玩偶'),
            ({'X162','X206','X210','X211','X212'},'gso','GSO 扫描物体')]:
        rows=[r for r in records if r['id'] in ids]
        overview(rows,filename,name+'   /   改动机位逐一复核')

if __name__=='__main__':main()
