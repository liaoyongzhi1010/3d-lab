"""Charts use measured CSVs. No change to individual generated views."""
import csv,sys,statistics as st,subprocess,json
from pathlib import Path
from html import escape
p=Path(sys.argv[1]);out=p/'figures'
def read(name):return list(csv.DictReader((p/(name+'.csv')).open()))
ink='#15304b';teal='#007973';rust='#ae4529';sky='#e5eef9';grey='#546781'
def box(x,y,w,h,c,r=5):v.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
def txt(x,y,s,size=18,col=ink,w=450,align='start'):
    v.append(f'<text x="{x}" y="{y}" font-weight="{w}" fill="{col}" font-size="{size}" text-anchor="{align}">{escape(str(s))}</text>')
def mid(x,y,s,size=18,col=ink,w=520):txt(x,y,s,size,col,w,'middle')
def line(x,y,a,b,col=grey,width=2):
    v.append(f'<path d="M {x} {y} L {a} {b}" stroke="{col}" stroke-width="{width}" fill="none"/>')
def start(title,note,h):
    global v
    v=[f'<svg width="1320" height="{h}" xmlns="http://www.w3.org/2000/svg" font-family="Hiragino Sans GB, sans-serif">']
    box(0,0,1320,h,'#f7f9fc',0);box(0,0,10,h,teal,0)
    txt(40,51,title,30,ink,750);txt(41,87,note,18,grey)
def save(name):
    subprocess.run(['rsvg-convert','--zoom','1.25','-o',str(out/(name+'.png'))],input=''.join(v)+'</svg>',text=True,check=True)
start('共享几何如何进入六视图生成与重建','上游 TGS 提供单图先验。下游 FreeSplatter 从六张生成图独立重建，用于检验结构是否保留。',601)
def card(x,y,w,title,l1,l2,bg=sky):
    box(x,y,w,125,bg,10);mid(x+w/2,y+34,title,21,ink,700)
    mid(x+w/2,y+71,l1,17);mid(x+w/2,y+98,l2,17)
def arrow(x,y,a,b):
    line(x,y,a,b);dx=1 if a>x else -1
    if y==b:line(a-8*dx,b-5,a,b);line(a-8*dx,b+5,a,b)
    else:line(a-5,b-8,a,b);line(a+5,b-8,a,b)
card(43,128,194,'单张输入','RGB 参考图','前景掩码')
card(288,128,247,'TGS 预测 3DGS','16,384 个高斯','可选单图轮廓校正')
card(590,128,283,'六机位深度与置信度','按遮挡合成相机深度','源图支持与深度离散度')
card(930,128,344,'Zero123++ v1.1','六深度拼为 2 列 × 3 行','固定或自适应 ControlNet','#d6f1eb')
for x,a in [(237,288),(535,590),(873,930)]:arrow(x,187,a,187)
line(140,128,140,109);line(140,109,1090,109);arrow(1090,109,1090,128)
card(930,352,344,'联合生成六幅 RGB','同一种子，36 步','每个条件仅生成一组','#d6f1eb')
card(590,352,283,'前景与相机估计','统一背景分割','FreeSplatter-O-2DGS')
card(288,352,247,'新机位渲染','保留高斯场','检查开口与轮廓')
card(43,352,194,'独立评测','共见点分歧','前景质量与结构','#ffeadb')
arrow(1100,253,1100,352)
for x,a in [(930,873),(590,535),(288,237)]:arrow(x,415,a,415)
line(413,253,413,296);arrow(413,296,484,296);box(486,271,508,51,'#c9e9e4');mid(740,303,'G / E　共享高斯上的特征交换　·　第 4 至 28 步',18,teal,650)
line(994,296,1100,296)
box(42,511,1234,57,'#e9eef6');mid(658,546,'真值六图、深度与开口只参与独立评测和受控干预。各分支不读取目标视角，不使用部件数量规则。',19)
save('pipeline')
if not (p/'controls.csv').exists():sys.exit(0)
controls=read('controls')
start('只让三个视角缺一根柱，哪些组合会使重建少一道缝？','每格数字为开口数符合真值的新机位数（共 3 个）。列名 125 指在 V1、V2、V5 中删除同一根柱。',526)
seq=sorted({x['views'] for x in controls if x['missing']=='3'})
for j,k in enumerate(seq):
    x=173+j*55
    mid(x+25,150,k,17,ink,650)
    for i,c in enumerate(['W116','W118']):
        q=next(r for r in controls if r['obj']==c and r['views']==k)
        n=int(q['exact_views']);box(x,170+i*79,50,71,['#ffd7c3','#f9dcc3','#e0efed','#cceee5'][n])
        mid(x+25,214+i*79,n,22,rust if n<3 else teal,700)
for i,s in enumerate(['四柱 W116','六柱 W118']):txt(39,214+i*79,s,18,ink,660)
for j,number in enumerate([0,1,3,6]):
    rr=[r for r in controls if r['obj'] in ('W116','W118') and int(r['missing'])==number]
    x=44+j*311
    box(x,355,290,91,'#e8eef6');mid(x+145,385,str(number)+' 个机位删柱',17,grey)
    mid(x+145,424,str(sum(int(r['exact_views'])<3 for r in rr))+' / '+str(len(rr))+' 组开口数不符',21,ink,680)
txt(44,488,'六图都删柱时结构共同偏离真值。40 个三机位组合来自两把椅子，不能当作 40 个独立物体。',18,grey)
save('intervention')
if not (p/'summary.csv').exists():sys.exit(0)
summ=read('summary');raw=read('scores')
names={'A':'无引导','B':'固定深度','C':'轮廓校正','D':'自适应','G':'原始深度 + 交换','E':'自适应 + 交换'}
start('12 个物体的同种子配对结果','所有方法使用相同相机与分割。左两列越低越好，右两列越高越好。各列从零起算、分别定标。',656)
ar=list(names)
for i,a in enumerate(ar):txt(44,207+i*65,a+'   '+names[a],18,ink,660)
for j,(k,lab) in enumerate([('conflict','共见分歧 ↓'),('unsupported','六图无支持率 ↓'),('fg_ssim','前景 SSIM ↑'),('novel_iou','新机位 IoU ↑')]):
    x=261+257*j;mid(x+108,141,lab,20,ink,680)
    vals=[float(next(x[k] for x in summ if x['arm']==a and x['group']=='primary')) for a in ar]
    for i,m in enumerate(vals):
        y=187+65*i
        box(x,y,142,22,'#e3e9f1',3);box(x,y,m/max(vals)*142,22,teal if i in (1,2) else '#527da1',3)
        txt(x+153,y+18,f'{100*m:.2f}%' if j<2 else f'{m:.4f}',17)
txt(44,612,'共见分歧以真值为参照。无支持率只使用生成六图。两项不能单独证明部件恢复。',18,grey)
save('main-scores')
start('换种子后，开口还能恢复吗？','格内按 90°、270°、105° 的顺序给出三个机位的开口数。青色表示三个机位全部匹配，橙色表示至少一处不符。',627)
for j,a in enumerate(ar):mid(351+165*j,142,a+' '+names[a],16,ink,660)
for i,(c,s) in enumerate([(c,s) for c in ['W116','W118'] for s in ['42','123','2026']]):
    y=166+i*63+(16 if i>=3 else 0)
    txt(43,y+34,c+'  ·  '+s,19,ink,650);txt(185,y+34,'目标 '+('3' if c=='W116' else '5'),16,grey)
    for j,a in enumerate(ar):
        x=next(x for x in raw if x['obj']==c and x['seed']==s and x['arm']==a);ok=x['exact_views']=='3'
        box(275+j*165,y,151,54,'#cfeee6' if ok else '#ffdfce')
        mid(351+165*j,y+35,x['openings'].replace('/',' / '),20,teal if ok else rust,670)
txt(43,596,'同一物体的三次结果是重复测量。开口数相同仍需检查开口宽度、位置和整体轮廓。',18,grey)
save('repeat')
start('从无引导到固定深度，重建改善出现在哪些物体上？','每行表示同一输入与种子 42。图中给出 B 减 A 的配对差值，青色表示改善，橙色表示退步。',822)
for j,lab in enumerate(['共见分歧 / 百分点 ↓','无支持率 / 百分点 ↓','前景 SSIM ↑','新机位 IoU ↑']):mid(385+j*241,139,lab,18,ink,690)
for i in range(12):
    c='W'+str(112+i);y=161+i*48+(i//4)*10
    txt(44,y+28,c+'    '+['立柱','靠背','梯子'][i//4],18)
    for j,k in enumerate(['conflict','unsupported','fg_ssim','novel_iou']):
        a,b=[float(next(x[k] for x in raw if x['obj']==c and x['seed']=='42' and x['arm']==q)) for q in 'AB']
        delta=(b-a)*(100 if j<2 else 1);ok=(delta<0 if j<2 else delta>0)
        box(273+241*j,y,224,41,'#d4f1e9' if ok else '#ffe1d4');mid(385+j*241,y+28,f'{delta:+.3f}',18,teal if ok else rust,620)
txt(43,796,'不同指标方向可能相反，特别留意侧面输入、薄片和大角度的相机估计误差。',17,grey)
save('objects')

if (p/'ycb.csv').exists():
    ys=read('ycb')
    cn='弧形积木 积木 链条 夹钳 电钻 锤子 瓶子 挂锁 杯子 木板 玩具机身 水壶 螺旋桨 剪刀 锅铲 喷瓶 机翼 扳手'.split()
    objs=sorted({r['obj'] for r in ys});assert len(objs)==18
    def metric(c,s,a):
        return float(next(r['err1'] for r in ys if r['obj']==c and r['arm']==a and r['seed']==str(s)))*100
    start('实拍输入   /   一个视角的前景能否得到其他五个视角的支持？','18 个 YCB 物体，2 个固定种子。数字为无支持像素占前景的百分比，越低越好。每一行使用同一个输入，颜色按未取整值判断。',819)
    for j in range(2):
        x=34+j*645
        mid(x+71,155,'输入物体',19)
        for a,s in enumerate([42,123]):
            u=x+246+228*a
            mid(u,135,'种子 '+str(s),18)
            mid(u,162,'A 原版   →   B 固定深度',15,grey)
        for i,c in enumerate(objs[j*9:j*9+9]):
            y=183+i*60
            box(x,y,134,51,sky);mid(x+67,y+32,cn[i+j*9],17)
            for a,s in enumerate([42,123]):
                u=x+142+228*a
                b,d=(metric(c,s,k) for k in 'AB')
                box(u,y,215,51,'#d8f1e9' if d<b else '#ffdfd0')
                mid(u+107,y+33,f'{b:.3f}  →  {d:.3f}',18,teal if d<b else rust,650)
    txt(45,770,'绿色表示轮廓冲突减少，橙色表示增加。轮廓简化同样可能降低该比例，须结合六图检查部件是否保留。',19,ink)
    save('real-scores')
