"""Build chapter 3 A/F comparison plates from the archived, paired renders only.

Run with Python, Pillow and CJK_FONT when not on macOS. No model calls or inpainting.
All four view crops for each specimen share exactly the same ROI across A, F and GT.
"""
from pathlib import Path
import os, json, hashlib, csv
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
from functools import lru_cache

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get('CH3_PROJECT',HERE.parent))
DATA=BASE/'inspect83'
OUT=HERE/'plates'
FONT=os.environ.get('CJK_FONT','/System/Library/Fonts/Hiragino Sans GB.ttc')
INK,TEAL,BLUE,RED,SLATE='#0E2A43','#006C61','#244F98','#CF1337','#415C70'
ARMS=('A','F','GT')
NAMES=('无引导','固定深度','同机位真值')
COLOURS=(BLUE,TEAL,SLATE)
BGS=('#EBF2FC','#E6F6F1','#F0F4F6')
# Crop indices are one-based, pixel bounds are [x,y,x+width,y+height).
CASES={
 'X214-123':('玩具马','后腿的延伸方向',
   '观察 V1 与 V2 的后腿。无引导时，侧视只剩短突起。固定深度使后腿在两个角度都向下延伸。',
   {1:(74,95,168,168),2:(31,99,168,168)},
   'A 的 N1、N2 只见前腿向下支撑。F 的后腿延伸到腹部下方，仍未还原真值中前后错开的步态。',
   {1:(15,85,174,174),2:(145,85,174,174)},
   '跨视角姿态冲突。V1 的后腿有向下伸出的蹄端，V2、V5 的后腿仅为腹下短突起。F 恢复了朝下的轮廓。两侧腿在侧视中可能重叠，不能据此判断每张图都有四条腿。'),
 'N04-42':('五柱长椅','靠背开口的消失与恢复',
   'A 的 V4 能看到柱间背景，V5 却接近一块实板。F 在 V5 恢复了部分开口，仍有相邻立柱粘连。',
   {4:(79,36,202,145),5:(32,45,225,154)},
   '比较 N1 与 N2。F 的背面重新出现贯通的开口，但中心和两侧的细缝仍窄于真值。',
   {1:(69,53,203,122),2:(36,44,239,135)},
   '跨视角结构冲突，部分改善。A 的 V4 有可见间隙，V5 后侧接近实板。GT 的两个机位都有开口，故完整遮挡无法解释这一差别。F 在 V5 恢复部分开口，未完全分离。六视图 MEt3R 略升，应保留这项反向证据。'),
 'X106-2026':('球头立柱','可见球头数量',
   '沿红色球头从左向右数。A 的 V1 与 V2 分别可辨 6 个、5 个，F 在这两处均可辨 6 个。',
   {1:(50,73,218,108),2:(78,40,160,140)},
   'N1 和 N2 的底座形状更接近真值。相邻柱身仍有粘连，球头读数相符不能证明柱间缝隙已重建。',
   {1:(72,48,173,157),2:(74,55,175,151)},
   '跨视角计数冲突。V1、V2 的 GT 均露出 6 个球头，A 可辨 6 个和 5 个，F 均可辨 6 个。仅报告两个无遮挡角度的球头读数。部分柱身仍粘连，无法由此断定三维拓扑正确。'),
 'X211-2026':('红色飞机','机身朝向与两翼布局',
   '按 V2 的尾视和 V5 的迎面视对照真值。A 的机身明显斜转，F 的两翼更接近左右展开。',
   {2:(20,59,253,178),5:(25,72,257,173)},
   'N1 和 N2 中，F 的机身更居中，翼面更接近水平。翼尖、尾翼和贴纸仍与真值有明显差别。',
   {1:(15,84,284,151),2:(18,84,284,151)},
   '机位与朝向保持。A 在 V2 和 V5 偏向斜侧视，F 更接近目标机位上的尾视和迎面视。视角偏差可能来自整体姿态误判，不能单凭此例认定六张图之间有几何矛盾。'),
 'H14-42':('伸手玩偶','手与躯干之间的断口',
   '在 V2 和 V4，A 的手与肩之间都能看到灰色背景。F 补出了连接手和躯干的红色手臂。',
   {2:(155,57,133,133),4:(25,56,133,133)},
   'A 在 N1 与 N4 留下悬空的手。F 的两个新机位都能看到红色手臂与躯干相连。',
   {1:(146,58,144,144),4:(30,66,144,144)},
   '多视图共同偏离真值。A 的 V2 与 V4 均出现手臂断口，F 均恢复连接。两个视角都出现相同错误，因此这组证据支持结构保真度的改善，不能单独证明内部矛盾消失。'),
 'N24-42':('五齿工具','齿数统一后仍有多余横杆',
   'A 的 V2、V5 分别可辨 4 根和 5 根齿。F 在两处都能看到 5 根，但齿顶出现了多余的横杆。',
   {2:(77,48,167,118),5:(72,41,174,124)},
   '在 N1 和 N2，F 重建出了连接齿顶的横杆。真值的五根齿只有底部相连。',
   {1:(67,36,186,143),2:(75,34,179,143)},
   '失败边界。GT 在 V2 和 V5 清楚露出五根分离的齿。F 改善了 A 的 4/5 读数差异，却在两处都新增齿顶横杆，并传入 GeoLRM 新机位。说明局部计数相符仍可能对应错误三维结构。'),
 'H05-123':('举手玩偶','手势与正背面身份',
   'F 恢复了举手手势，却在 V5 后脑复制出眼睛。观察 V2、V5 正反两侧的深色斑点。',
   {2:(97,48,127,112),5:(93,67,128,112)},
   'F 的正面 N1 和背面 N2 都有明显的眼睛。真值只在正面有眼睛，背面为光滑曲面。',
   {1:(94,50,128,114),2:(91,60,128,114)},
   '外观失败。F 恢复举手姿态，V4、V5 后脑却出现深色眼斑，GeoLRM 的 N2 仍能看到重复眼睛。各角度可能共同支持一个正反面都有眼睛的物体，应归为身份或外观错误，单凭这一现象不能宣称有几何矛盾。'),
}
@lru_cache(None)
def font(size,bold):
    try:return ImageFont.truetype(FONT,size,index=int(bold))
    except OSError:return ImageFont.truetype(FONT,size)
def txt(d,x,y,s,size=29,color=INK,bold=False,anchor='mm',limit=9999):
    while size>16 and d.textlength(s,font=font(size,bold))>limit:size-=1
    d.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor,stroke_width=int(bold),stroke_fill=color)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def img(p):return Image.open(p).convert('RGB')
def scores(name):
    with (DATA/f'{name}-pairs.csv').open(encoding='utf-8-sig') as f:
        return {(r['key'],r['arm']):r for r in csv.DictReader(f) if r['arm'] in ('A','F')}
def bracket(d,x,y,xywh):
    left,top,w,h=xywh
    x+=left;y+=top
    e=min(31,w//4,h//4)
    for centre,sgn in [((x,y),(1,1)),((x+w-1,y),(-1,1)),((x+w-1,y+h-1),(-1,-1)),((x,y+h-1),(1,-1))]:
        u,v=centre;a,b=sgn
        line=[(u+e*a,v),(u,v),(u,v+e*b)]
        d.line(line,fill='white',width=9);d.line(line,fill=RED,width=6)
def sources(key,novel,table):
    oid,seed=key.split('-');m=read(BASE/'inspect77/gt'/oid/'meta.json')
    p=DATA/'compare'/key
    assert m['input']==sha(p/'input.png') and m['gt']==sha(p/'GT.png')
    orig=Image.open(p/'input.png').convert('RGBA')
    views=[];sums=[]
    for a in ARMS:
        if a!='GT':
            row=table[key,a]
            assert row['source']==sha(p/f'{a}.png') and int(row['seed'])==int(seed)
        if novel and a!='GT':
            f=DATA/'geo'/(key+'-A') if a=='A' else BASE/'inspect80/geo'/key
            rec=read(f/'record.json');assert rec['source']==row['source'] and rec['model']=='geo' and rec['ply']==row['ply']
            assert rec['angles']==m['angles'] and rec['render']==[sha(f/f'N{j}.png') for j in range(1,7)]
            frames=[img(f/f'N{j}.png') for j in range(1,7)];sums.append(rec['render'])
        elif novel:
            f=BASE/'inspect77/gt'/oid/'novel.png';assert sha(f)==m['rgb']
            t=img(f);frames=[t.crop((j*320,0,(j+1)*320,320)) for j in range(6)];sums.append(sha(f))
        else:
            f=p/f'{a}.png';t=img(f);assert t.size==(640,960)
            frames=[t.crop((j%2*320,j//2*320,j%2*320+320,j//2*320+320)) for j in range(6)];sums.append(sha(f))
        assert all(v.size==(320,320) for v in frames)
        views.append(frames)
    return orig,views,sums
def make(key,novel,table):
    obj,title,vnote,vbox,nnote,nbox,_=CASES[key]
    note,boxes=(nnote,nbox) if novel else (vnote,vbox)
    pre='N' if novel else 'V'
    orig,views,sums=sources(key,novel,table)
    stage='GeoLRM 新机位' if novel else '生成六视图'
    group='GSO 扫描物体' if table[key,'F']['group']=='GSO' else '合成物体'
    w=2232;h=1662
    page=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(page)
    # Display the complete input foreground with extra space around the silhouette.
    thumb=orig.crop(orig.getbbox());thumb.thumbnail((175,139),Image.Resampling.LANCZOS)
    d.rounded_rectangle((31,18,239,170),radius=10,fill='#EBF1F4')
    page.paste(thumb,(135-thumb.width//2,94-thumb.height//2),thumb)
    txt(d,135,197,'输入原图',27,SLATE)
    txt(d,277,56,f'{obj}   /   {title}',47,INK,True,'lm',1140)
    txt(d,w-35,56,f'{group}     ·     {key}     ·     {stage}',31,TEAL,True,'rm',745)
    txt(d,277,127,note,33,SLATE,False,'lm',1916)
    xs=[260+324*j for j in range(6)];ys=[222+i*325 for i in range(3)]
    for j,x in enumerate(xs):
        col=RED if j+1 in boxes else SLATE
        txt(d,x+160,196,f'{pre}{j+1}',31,col,True)
    for i,(arm,name,colour,bg) in enumerate(zip(ARMS,NAMES,COLOURS,BGS)):
        y=ys[i]
        d.rounded_rectangle((31,y,239,y+319),radius=10,fill=bg)
        txt(d,135,y+60,arm,49,colour,True)
        txt(d,135,y+118,name,33,colour,True)
        d.line((59,y+159,210,y+159),fill='#BDD1DE',width=2)
        if i==2:
            txt(d,135,y+213,'只用于',28,SLATE)
            txt(d,135,y+263,'评价和对照',28,SLATE)
        else:
            q=table[key,arm]
            for n,m,l in [(0,'iou' if novel else 'met3r','IoU' if novel else 'MEt3R'),(1,'lpips','LPIPS')]:
                txt(d,135,y+192+70*n,l+(' ↑' if m=='iou' else ' ↓'),24,SLATE)
                txt(d,135,y+226+70*n,f"{float(q[m]):.4f}",29,INK,True)
        for j,im in enumerate(views[i]):
            x=xs[j];page.paste(im,(x,y))
            if j+1 in boxes:bracket(d,x,y,boxes[j+1])
    for part,(vi,box) in enumerate(boxes.items()):
        x1=31+1101*part
        txt(d,x1,1247,f'{pre}{vi}   局部放大',31,INK,True,'lm')
        d.line((x1+211,1247,x1+1067,1247),fill='#C8D8E2',width=2)
        x,y,b,c=box
        assert 0<=x<x+b<=320 and 0<=y<y+c<=320
        for i,arm in enumerate(ARMS):
            tile=views[i][vi-1].crop((x,y,x+b,y+c))
            scale=min(351/b,260/c);tile=tile.resize((round(scale*b),round(scale*c)),Image.Resampling.LANCZOS)
            l=x1+358*i;d.rectangle((l,1290,l+350,1549),fill='#F2F5F7')
            page.paste(tile,(l+(351-tile.width)//2,1290+(260-tile.height)//2))
            txt(d,l+175,1582,f'{arm}   {NAMES[i]}',28,COLOURS[i],True)
    txt(d,w//2,1635,'红框只标出观察区。下方按同一窗口等比例放大。左侧指标使用这组六个完整机位计算。',25,SLATE)
    info=PngImagePlugin.PngInfo();info.add_text('provenance',json.dumps(dict(key=key,arms=ARMS,stage=pre,boxes=boxes,sources=sums)))
    path=OUT/(key+('-geo' if novel else '')+'.png')
    page.save(path,pnginfo=info)
    assert Image.open(path).size==(w,h)
    return path
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    a=scores('rgb');b=scores('geo')
    lines=['# 生成六视图与最终三维高斯的新机位对照','',
      '每组共用同一输入与种子。A 是无引导 Zero123++，F 使用 TGS 共享三维几何和固定强度 0.75 的深度控制。V1 至 V6 是生成视图，N1 至 N6 是经 U²-Net 分割和 GeoLRM 重建后从新机位渲染的结果。GT 仅供评价。','',
      '下列图片按问题可读性从 78 组中挑选，含改善、部分改善和反例。局部框用于观察，未参与生成和评分。每格主图保留原始 320 × 320 像素，局部采用等比例插值放大。输入图裁掉了透明留白。每份 PNG 的 provenance 字段记录来源摘要、视角和窗口坐标。','']
    for k,(o,t,vnote,vbox,nnote,nbox,summary) in CASES.items():
        f=make(k,False,a);g=make(k,True,b)
        lines+=['## '+k+'　'+o+'　'+t,'',f'[生成对照](plates/{f.name}) · [GeoLRM 新机位](plates/{g.name})','',summary,nnote,'',
                '六视图 MEt3R 与 LPIPS 分别由 %.4f、%.4f 变为 %.4f、%.4f。新机位 IoU 与 LPIPS 分别由 %.4f、%.4f 变为 %.4f、%.4f。'%tuple(float(tbl[k,arm][m]) for tbl,cols in [(a,['met3r','lpips']),(b,['iou','lpips'])] for arm in ('A','F') for m in cols),'']
    (HERE/'examples84.md').write_text('\n'.join(lines))
    print('Validated',len(CASES),'pairs of A/F/GT plates')
if __name__=='__main__':main()
