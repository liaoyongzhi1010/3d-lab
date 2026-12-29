"""Three chapter-3 figures. Run python3 -B inspect84/overview84.py.
Pillow for validating image sizes, librsvg for rendering. No model calls or GT.
SVG <image> elements embed the source PNG bytes and are clipped to tile bounds.
"""
from pathlib import Path
from hashlib import sha256
import os, base64, json, html, subprocess, tempfile, sys
from PIL import Image
from functools import lru_cache

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('CH3_PROJECT',HERE.parent))
OUT=HERE/'figs'; OUT.mkdir(exist_ok=True)
INK='#112F46'; SUB='#3D5A6E'; HAIR='#C6D5DE'; WHITE='#FFFFFF'
BLUE='#2358A4'; BLUE_BG='#EDF4FC'; BLUE_LINE='#BCD1EB'
AMB='#965019'; AMB_BG='#FFF5E8'; AMB_LINE='#E2BF92'
TEAL='#006B61'; TEAL_BG='#EAF7F3'; TEAL_LINE='#A7D4C7'
PLUM='#583F80'; PLUM_BG='#F3F0FA'; DEPTH='#203B4B'
RIG=[(30,30),(90,-20),(150,30),(210,-20),(270,30),(330,-20)]
def read(p):return json.loads(p.read_text())
def sha(p):return sha256(p.read_bytes()).hexdigest()
@lru_cache(None)
def data(key):
    oid,seed=key.split('-')
    base=ROOT/'inspect69/archive/inspect65/bases'/oid
    m=read(ROOT/'inspect69/archive/inspect65/runs'/key/'F.json')
    src=ROOT/'inspect83/compare'/key
    raw=base/'raw.png'; inp=src/'input.png'; F=src/'F.png'
    assert m['arm']=='F' and m['case']==oid and m['seed']==int(seed)
    assert m['base']==.75 and m['steps']==36 and m['delta']==0.
    assert m['depth']==sha(raw) and m['rgb']==sha(F)
    assert m['input']==sha(inp) and m['reference']==sha(base/'reference.png')
    assert Image.open(raw).size==Image.open(F).size==(640,960)
    assert Image.open(raw).mode=='RGBA' and Image.open(inp).mode=='RGBA'
    geo=ROOT/'inspect80/geo'/key
    r=read(geo/'record.json')
    assert r['source']==m['rgb'] and r['model']=='geo' and r['angles'][:2]==[[90,0],[270,0]]
    for j in range(1,7):assert sha(geo/f'N{j}.png')==r['render'][j-1]
    return inp,raw,F,geo
def f(v):return str(round(v,3))
class Svg:
    def __init__(self,w,h,title,detail):
        self.w=w;self.h=h;self.defs=[];self.out=[];self.images={}
        self.title=title
        self.box(0,0,w,h,WHITE)
        self.t(40,67,title,45,INK,True,'start')
        self.t(w-40,65,detail,28,SUB,False,'end')
        self.line([(40,97),(w-40,97)],HAIR,2)
    def t(self,x,y,s,size=30,color=INK,strong=False,anchor='middle'):
        self.out.append(f'<text x="{f(x)}" y="{f(y)}" font-family="Hiragino Sans GB, PingFang SC, Noto Sans CJK SC, Microsoft YaHei, sans-serif" font-size="{size}" font-weight="{700 if strong else 400}" text-anchor="{anchor}" fill="{color}">{html.escape(str(s))}</text>')
    def box(self,x,y,w,h,fill,edge='none',r=0,sw=2):
        self.out.append(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{r}" fill="{fill}" stroke="{edge}" stroke-width="{sw}"/>')
    def poly(self,points,color):
        ps=' '.join(f'{f(x)},{f(y)}' for x,y in points)
        self.out.append(f'<polygon points="{ps}" fill="{color}"/>')
    def ellipse(self,x,y,a,b,rot,fill,stroke='none',opacity=1,lw=2):
        self.out.append(f'<ellipse cx="{f(x)}" cy="{f(y)}" rx="{f(a)}" ry="{f(b)}" fill="{fill}" stroke="{stroke}" fill-opacity="{opacity}" stroke-width="{lw}" transform="rotate({rot} {f(x)} {f(y)})"/>')
    def line(self,pts,color=SUB,thick=4,arrow=False):
        pts=list(pts)
        if arrow:
            x,y=pts[-1];dx=x-pts[-2][0];dy=y-pts[-2][1]
            length=(dx*dx+dy*dy)**.5;dx/=length;dy/=length
            a,b=x-19*dx,y-19*dy
            self.poly([(x,y),(a+10*dy,b-10*dx),(a-10*dy,b+10*dx)],color)
            pts[-1]=(a,b)
        ps=' '.join(f'{f(x)},{f(y)}' for x,y in pts)
        self.out.append(f'<polyline points="{ps}" fill="none" stroke="{color}" stroke-width="{thick}" stroke-linecap="round" stroke-linejoin="round"/>')
    def arr(self,pts,c=SUB):self.line(pts,c,4.6,True)
    def image(self,p,x,y,w,h,clip=None):
        if p not in self.images:
            idx='im'+str(len(self.images)+1)
            self.images[p]=idx
            iw,ih=Image.open(p).size
            src=base64.b64encode(p.read_bytes()).decode()
            self.defs.append(f'<image id="{idx}" width="{iw}" height="{ih}" xlink:href="data:image/png;base64,{src}"/>')
        name=self.images[p]; idx='mask'+str(len(self.defs)+1)
        self.defs.append(f'<clipPath id="{idx}"><rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"/></clipPath>')
        if clip is None:a,b,c,d=0,0,*Image.open(p).size
        else:a,b,c,d=clip
        scale=min(w/(c-a),h/(d-b))
        tx=x+(w-(c-a)*scale)/2-a*scale;ty=y+(h-(d-b)*scale)/2-b*scale
        self.out.append(f'<g clip-path="url(#{idx})"><use xlink:href="#{name}" transform="matrix({scale} 0 0 {scale} {tx} {ty})"/></g>')
    def fore(self,p,x,y,w,h):
        self.image(p,x,y,w,h,Image.open(p).getchannel('A').getbbox())
    def tile(self,p,x,y,sz,j):
        a,b=(j%2)*320,(j//2)*320
        if p.name=='raw.png':self.box(x,y,sz,sz,DEPTH)
        self.image(p,x,y,sz,sz,(a,b,a+320,b+320))
    def grid(self,p,x,y,sz,gap=4,ncol=2,labels=False):
        for j in range(6):
            a=x+(sz+gap)*(j%ncol);b=y+(sz+gap)*(j//ncol)
            self.tile(p,a,b,sz,j)
            if labels:self.t(a+8,b+28,j+1,22,WHITE,True,'start')
    def save(self,name):
        output=OUT/(name+'.svg')
        output.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}"><title>{html.escape(self.title)}</title>\n<defs>'+''.join(self.defs)+'</defs>\n'+'\n'.join(self.out)+'</svg>\n')
        with tempfile.TemporaryDirectory() as tmp:
            env=dict(os.environ,XDG_CACHE_HOME=tmp)
            subprocess.run(['rsvg-convert','-o',str(OUT/(name+'.png')),str(output)],env=env,check=True)
        assert Image.open(OUT/(name+'.png')).size==(self.w,self.h)
        print(name,self.w,self.h)
def depth():
    g=Svg(1896,1364,'从同一组高斯渲染六个机位的深度','F  固定深度引导    /    随机种子 42')
    X=362;side=244;gap=6
    g.t(46,152,'单张输入图',34,INK,True,'start')
    g.t(46,193,'方位角 / 俯仰角',27,SUB,False,'start')
    for j,(az,el) in enumerate(RIG):
        a=X+j*(side+gap)+side/2
        g.t(a,149,'V'+str(j+1),35,INK,True)
        g.t(a,193,str(az)+'° / '+('+' if el>0 else '−')+str(abs(el))+'°',29,SUB)
    for row,(k,tag,spec) in enumerate([('H05-42','举手玩偶','H05   ·   合成'),('X206-42','螺旋桨飞机','X206   ·   GSO')]):
        y=219+row*526
        inp,raw,F,geo=data(k)
        g.box(38,y,202,2*side+gap,'#F0F5F9','none',13)
        g.fore(inp,49,y+57,180,236)
        g.t(139,y+365,tag,32,INK,True)
        g.t(139,y+413,spec,25,SUB)
        for h,(text,col,bg,file) in enumerate([('深度',TEAL,TEAL_BG,raw),('生成',BLUE,BLUE_BG,F)]):
            yy=y+h*(side+gap)
            g.box(248,yy,108,side,bg)
            g.t(302,yy+side/2+10,text,31,col,True)
            g.grid(file,X,yy,side,gap,6)
        if not row:g.line([(40,y+510),(1856,y+510)],HAIR,2)
    g.line([(40,1265),(1856,1265)],HAIR,2)
    g.t(40,1324,'每列为同一机位。各图按前景深度单独归一化，近处暗、远处亮。',29,SUB,False,'start')
    g.t(1856,1324,'模型输入按 V1 至 V6 排成 3 行 × 2 列',29,TEAL,True,'end')
    g.save('depth')


def splats(g,cx,cy,base=1,color=TEAL):
    for x,y,rx,ry,tilt,op in [(-34,-6,41,16,38,.20),(13,-20,31,20,-35,.16),(33,14,54,18,-31,.20),(-29,21,47,19,30,.22),(0,6,55,22,-22,.33),(7,38,43,14,-11,.19),(18,-8,54,16,39,.20),(2,-44,31,12,20,.25)]:
        g.ellipse(cx+base*x,cy+base*y,base*rx,base*ry,tilt,color,color,op,max(1.5,base*1.75))
def pipeline():
    inp,D,F,geo=data('H05-42')
    g=Svg(1900,1190,'共享三维几何引导的单图重建流程','固定引导 F    /    H05 举手玩偶    /    种子 42')
    g.t(40,155,'01   生成六视图',36,INK,True,'start')
    g.t(867,166,'六机位深度',32,TEAL,True)
    g.t(1699,166,'六张 RGB 视图',32,BLUE,True)
    g.box(40,229,214,304,'#EEF3F7','none',16)
    g.fore(inp,67,248,160,256)
    g.t(147,583,'单张输入图',32,INK,True)
    g.arr([(254,359),(339,359)],TEAL)
    g.box(344,200,302,318,TEAL_BG,TEAL_LINE,16)
    g.t(495,260,'TGS',44,TEAL,True)
    g.t(495,310,'灰度图与前景掩码',29,SUB)
    splats(g,495,388,.88)
    g.t(495,492,'初始 3DGS',34,INK,True)
    g.arr([(646,359),(709,359)],TEAL)
    g.grid(D,715,194,150,4,2,True)
    g.arr([(1019,286),(1085,286)],TEAL)
    g.box(1090,194,387,187,TEAL_BG,TEAL_LINE,16)
    g.t(1283,252,'Depth ControlNet',35,TEAL,True)
    g.t(1283,306,'生成多层控制残差',30,SUB)
    g.t(1283,353,'固定权重 0.75',32,TEAL,True)
    g.arr([(1283,381),(1283,471)],TEAL)
    g.t(1304,436,'逐步注入',26,TEAL,True,'start')
    g.box(1090,476,387,176,BLUE_BG,BLUE_LINE,16)
    g.t(1283,546,'Zero123++ v1.1',39,BLUE,True)
    g.t(1283,606,'联合去噪 36 步',32,INK,True)
    g.ellipse(290,359,8,8,0,BLUE)
    g.arr([(290,359),(290,710),(1283,710),(1283,658)],BLUE)
    g.box(363,675,780,64,WHITE)
    g.t(753,720,'彩色参考图经图像编码器和 VAE 提供外观条件',31,BLUE,True)
    g.arr([(1477,563),(1542,563)],BLUE)
    g.grid(F,1547,194,150,4,2,True)
    g.line([(40,772),(1860,772)],HAIR,2)
    g.t(40,838,'02   重建最终三维高斯',36,INK,True,'start')
    g.t(1623,838,'新机位渲染',34,INK,True)
    g.box(40,880,287,182,BLUE_BG,BLUE_LINE,16)
    g.t(184,960,'六张 RGB 视图',32,BLUE,True)
    g.t(184,1014,'来自步骤 01',29,SUB)
    g.arr([(327,971),(387,971)])
    g.box(392,880,344,182,'#F0F5F8',HAIR,16)
    g.t(564,955,'U²-Net',40,INK,True)
    g.t(564,1014,'分割前景并合成白底',29,SUB)
    g.arr([(736,971),(798,971)])
    g.box(803,880,450,182,TEAL_BG,TEAL_LINE,16)
    g.t(1028,955,'GeoLRM',41,TEAL,True)
    g.t(1028,1014,'从六张图估计最终 3DGS',30,INK,True)
    g.arr([(1253,971),(1380,971)],TEAL)
    for j,az in enumerate((90,270)):
        x=1386+j*241
        g.image(geo/f'N{j+1}.png',x,860,232,232)
        g.t(x+116,1140,f'N{j+1}    {az}° / 0°',27,SUB)
    g.t(40,1140,'初始高斯只提供深度条件。最终高斯由六张生成图重新估计。',30,SUB,False,'start')
    g.save('pipeline')


def picture(g,cx,cy,scale=1,mode='rgb',view=0):
    width,height=118*scale,104*scale
    g.box(cx-width/2,cy-height/2,width,height,WHITE,HAIR,round(9*scale),max(1.4,2.5*scale))
    colors={'rgb':['#F1BA56','#2F629E','#70B9BC'],'z':['#CBDCE2','#264C64','#7692A2']}[mode]
    if view%2:colors=[colors[0],colors[2],colors[1]]
    pts=[(0,-38),(37,-19),(37,19),(0,38),(-37,19),(-37,-19),(0,0)]
    if view%3==0:pts=[(x*.90,y) for x,y in pts]
    if view%3==2:pts=[(x,y*.87) for x,y in pts]
    for face,c in zip([[0,1,6,5],[1,2,3,6],[5,6,3,4]],colors):
        g.poly([(cx+pts[k][0]*scale,cy+pts[k][1]*scale) for k in face],c)
def views(g,cx,cy,mode='rgb',q=1):
    for j in range(6):
        picture(g,cx+q*(j%3-1)*64,cy+q*(j//3-.5)*56,.50*q,mode,j)

def motivation():
    g=Svg(1860,1060,'单图重建如何兼顾结构一致性与外观质量？','研究动机    /    路线示意')
    for i,(title,hero,a,b,mid,last,why,lim,theme,edge,paper) in enumerate([
      ('先生成多视图','01','联合生成','重建','多视图图像','三维高斯','扩散模型擅长补充纹理与外观。','局部结构一旦冲突，重建时很难兼顾各视角。',BLUE,BLUE_LINE,BLUE_BG),
      ('先预测三维高斯','02','单图预测','渲染','三维高斯','多视图图像','各视角来自同一份几何。','初始几何和纹理的误差也会传至多个视角。',AMB,AMB_LINE,AMB_BG)]):
        x=34+i*914
        g.box(x,134,878,418,paper,edge,20)
        g.t(x+38,198,hero+'   '+title,39,theme,True,'start')
        y=301
        picture(g,x+111,y,.95)
        if i:
            splats(g,x+435,y,.93,theme);views(g,x+750,y,'rgb',.9)
        else:
            views(g,x+435,y,'rgb',.95);splats(g,x+750,y,.96,theme)
        for p,q,s in [(x+192,x+312,a),(x+552,x+639,b)]:
            g.arr([(p,y),(q,y)],theme)
            g.t((p+q)/2,y-22,s,27,theme,True)
        for off,txt in [(111,'输入图像'),(435,mid),(750,last)]:g.t(x+off,405,txt,31,INK,True)
        g.line([(x+37,429),(x+840,429)],edge,2)
        g.t(x+39,477,why,31,INK,True,'start')
        g.t(x+39,525,lim,30,SUB,False,'start')
    g.box(34,590,1792,431,TEAL_BG,TEAL_LINE,20)
    g.t(74,657,'本章    先共享几何，再生成图像，最后重建',39,TEAL,True,'start')
    g.t(1783,652,'几何与外观来自同一张输入图',30,SUB,False,'end')
    y=822
    picture(g,157,y,.98)
    splats(g,508,y,.98)
    views(g,873,y,'z',1)
    views(g,1270,y,'rgb',1)
    splats(g,1672,y,1.07)
    for x1,x2,n in [(234,405,'单图预测'),(619,753,'深度渲染'),(994,1146,'引导扩散'),(1398,1558,'多视图重建')]:
        g.arr([(x1,y),(x2,y)],TEAL)
        g.t((x1+x2)/2,y-22,n,28,TEAL,True)
    for x,n in [(157,'输入图像'),(508,'初始 3DGS'),(873,'六视角深度'),(1270,'六张 RGB 图像'),(1672,'最终 3DGS')]:
        g.t(x,934,n,32,INK,True)
    g.arr([(157,756),(157,711),(1270,711),(1270,756)],BLUE)
    g.box(519,691,409,42,TEAL_BG)
    g.t(724,722,'原图提供外观参考',31,BLUE,True)
    g.t(74,992,'六个机位共同观察一个三维高斯场，渲染的深度图约束物体布局，扩散模型据此补充外观细节。',29,SUB,False,'start')
    g.save('motivation')
if __name__=='__main__':
    names={'motivation':motivation,'pipeline':pipeline,'depth':depth}
    for name in (sys.argv[1:] or names):names[name]()

