"""Display the archived conditions and six views. Red boxes are review regions only."""
from pathlib import Path
import os,sys,json
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
home=Path(__file__).resolve().parent
archive=home/'archive' if (home/'archive/inspect66/plan.json').is_file() else home.parent
plan=json.loads((home/'plan.json').read_text())
labels={t['id']:t['label'] for t in plan}
boxes=json.loads((home/'boxes.json').read_text())
navy='#172E46';teal='#00736D';violet='#4F45A1';gray='#52657A'
fontpath=os.environ.get('CJK_FONT','/System/Library/Fonts/Hiragino Sans GB.ttc')
@lru_cache(None)
def font(s,b):return ImageFont.truetype(fontpath,s,index=1 if b else 0)
def label(d,xy,st,s=22,col=navy,b=False,anchor='lm'):
    d.text(xy,st,font=font(s,b),fill=col,anchor=anchor)
def dashed(d,rect,w=3):
    x,y,a,b=rect
    for z in range(x,a,12):
        for j in (y,b):d.line((z,j,min(z+7,a),j),fill='#FF2D35',width=w)
    for z in range(y,b,12):
        for j in (x,a):d.line((j,z,j,min(z+7,b)),fill='#FF2D35',width=w)
def raw(i,seed,kind):
    if (home/'inputs'/i/'input.png').is_file():
        p=home/'inputs'/i
        older=home/'baseline'/f'{i}-{seed}'
    else:
        p=archive/'inspect65/bases'/i
        older=archive/'inspect65/runs'/f'{i}-{seed}'
    if kind=='input':return p/'input.png'
    if kind=='GT':return p/'GT.png'
    if kind=='tgs':return p/'raw.png'
    if kind in ['od','dd']:return home/'conditions'/i/(kind[0].upper()+'.png')
    if kind in 'AF':
        path=older/(kind+'.png')
        if not path.exists():path=archive/'inspect66/runs'/f'{i}-{seed}'/(kind+'.png')
        return path
    return home/'runs'/f'{i}-{seed}'/(kind+'.png')
def frames(i,n,k):
    with Image.open(raw(i,n,k)) as a:
        if k in ('od','dd','tgs','input'):
            rgba=a.convert('RGBA'); t=Image.new('RGB',a.size,('#263648' if k!='input' else '#808080'))
            t.paste(rgba,mask=rgba.getchannel('A'))
            if k=='input':return t
        else:t=a.convert('RGB')
        return [t.crop((x,y,x+320,y+320)) for y in (0,320,640) for x in (0,320)]
def paste(d,img,li,idx,x,y,s,mark=None):
    img.paste(li[idx].resize((s,s),Image.Resampling.LANCZOS),(x,y))
    if mark:
        a,b,c,e=mark
        dashed(d,(x+int(a*s/320),y+int(b*s/320),x+int((a+c)*s/320),y+int((b+e)*s/320)),max(2,s//100))
def save(img,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    img.save(path,quality=95,subsampling=0)
def column(d,x,y,main,sub,c):
    label(d,(x,y),main,23,c,True)
    label(d,(x,y+36),sub,18,gray)
def figure(i,n,rows,folder,s=247):
    p=home/folder/(f'{i}-{n}.jpg' if folder!='depth' else i+'.jpg')
    if p.exists() and '--force' not in sys.argv:return
    x0=207;gap=5;y0=128
    width=x0+(s+gap)*6+14
    img=Image.new('RGB',(width,y0+(s+gap)*len(rows)+78),'#FAFCFE')
    d=ImageDraw.Draw(img)
    label(d,(24,37),i+'   '+labels[i],31,navy,True)
    label(d,(width-22,36),'深度条件核查' if folder=='depth' else f'Zero123++ v1.1    /    固定强度 0.75    /    36 步    /    seed {n}',22,gray,False,'rm')
    label(d,(103,93),'输入原图',22,navy,True,'mm')
    for j in range(6):
        label(d,(x0+(s+gap)*j+s//2,93),f'V{j+1}    {30+60*j}°   '+('+30°' if j%2==0 else '-20°'),19,navy,True,'mm')
    img.paste(frames(i,n,'input').resize((175,175),Image.Resampling.LANCZOS),(16,y0))
    for v,(k,main,sub,col) in enumerate(rows):
        y=y0+(s+gap)*v
        li=frames(i,n,k)
        column(d,21,y+(s-56 if v==0 else s//2-16),main,sub,col)
        for j in range(6):
            paste(d,img,li,j,x0+(s+gap)*j,y,s,boxes.get(i,{}).get(str(j+1)))
    label(d,(21,img.height-39),'红框沿用原始观察区，表示核对位置。深度按各视角编码，深蓝为背景。' if folder=='depth' else '红框只标核对位置。带真值的引导组仅作诊断。GT 行展示同机位真实渲染。',19,gray)
    save(img,p)
def compact(cases,fn,kinds,head,foot,show=True,s=225):
    gap=22;x0=29;y0=121
    width=x0*2+s+gap+(len(kinds))*(s*2+3+gap)-gap
    img=Image.new('RGB',(width,y0+(s+50)*len(cases)+49),'white')
    d=ImageDraw.Draw(img)
    label(d,(x0,34),head,29,navy,True)
    label(d,(x0+s//2,89),'单图输入',22,navy,True,'mm')
    for v,(k,t,col) in enumerate(kinds):
        x=x0+s+gap+v*(s*2+3+gap)
        label(d,(x+s,89),t,22,col,True,'mm')
    for j,(i,n,v1,v2) in enumerate(cases):
        y=y0+(s+50)*j
        img.paste(frames(i,n,'input').resize((s,s),Image.Resampling.LANCZOS),(x0,y))
        label(d,(x0+s//2,y+s+20),i+'  '+labels[i],17,navy,True,'mm')
        for v,(k,t,col) in enumerate(kinds):
            x=x0+s+gap+v*(s*2+3+gap)
            li=frames(i,n,k)
            for l,vv in enumerate([v1,v2]):
                px=x+l*(s+3)
                paste(d,img,li,vv-1,px,y,s,boxes.get(i,{}).get(str(vv)) if show else None)
                label(d,(px+s//2,y+s+20),'V'+str(vv),17,gray,False,'mm')
    label(d,(x0,img.height-29),foot,18,gray)
    save(img,home/fn)
depth=[('tgs','F   预测深度','TGS',navy),('dd','D   局部真值','保持 F 前景',violet),('od','O   完整真值','GT 深度和轮廓',teal)]
rgb=[('A','A   无引导','仅单图条件',navy),('F','F   固定引导','TGS 深度',navy),('D','D   局部引导','保持 F 前景',violet),('O','O   真值引导','GT 深度和轮廓',teal),('GT','GT   参照','真实渲染',gray)]
if __name__=='__main__':
    for t in plan:
        i=t['id']
        if not (home/'conditions'/i/'meta.json').exists():continue
        figure(i,t['seed'],depth,'depth')
        for n in t['seeds']:
            if not raw(i,n,'O').is_file() or not (home/'runs'/f'{i}-{n}'/'O.json').exists():continue
            if (home/'runs'/f'{i}-{n}'/'D.json').exists():
                figure(i,n,rgb,'full')
            elif n==t['seed']:
                figure(i,n,[x for x in rgb if x[0]!='D'],'pilot')
    compact([('X082',42,2,5),('X162',42,2,5),('X217',42,2,5)],'depth-comparison.jpg',[('tgs','F    TGS 预测深度',navy),('od','O    真实深度',teal),('GT','同机位真实渲染',navy)],'输入几何核查    /    椅背、恐龙与 C 形夹','红框标注观察区域。六视角逐格归一化，深蓝为背景。最后两列为真实渲染，未参与扩散生成。',s=201)
    # Rebuild the offline browser after incremental image transfers.
    if (home/'gallery.py').is_file() and (home/'archive').exists():
        import runpy
        runpy.run_path(str(home/'gallery.py'))
