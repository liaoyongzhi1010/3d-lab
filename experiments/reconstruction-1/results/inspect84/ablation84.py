"""Recheck and plot existing paired six-view A/F ablations. No inference or writes to archives.
Run python3 -B inspect84/ablation84.py in the checkout or on the Mac with the 02,06,07 archives.
Set CH3_PROJECT to the results root, THESIS3 to local archives and CJK_FONT to a CJK font.
"""
from pathlib import Path
from functools import lru_cache
import os, json, csv, hashlib, statistics as st
from PIL import Image,ImageDraw,ImageFont
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('CH3_PROJECT',HERE.parent))
LOCAL=Path(os.environ.get('THESIS3',Path.home()/'thesis/第三章'))
OUT=HERE/'ablation'
FONT=os.environ.get('CJK_FONT','/System/Library/Fonts/Hiragino Sans GB.ttc')
def folder(i,name):
    return ROOT/name if (ROOT/name/'raw').is_dir() else next(LOCAL.glob(f'{i:02d}-*'))
P2=folder(2,'final42')
P6=folder(6,'contour46')
P7=folder(7,'chapter47')
SWEEP=('H05','X082','X214','H14')
LEVELS={'A':0.,'L':.25,'B':.5,'F':.75,'U':1.,'W':.75}
NAVY='#102D48';SLATE='#415C70';TEAL='#006C61';BLUE='#244F98';RED='#CC1836';ORANGE='#A84114'
FAINT='#F1F5F7';RULE='#C5D6DD';MINT='#E4F5F0';PALE='#FFF1E7';LIGHT='#EEF3FC'
def read(p):return json.loads(p.read_text())
def table(p):return list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
def write(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def src(key,arm):
    return {'A':P7,'F':P7,'W':P7,'L':P6,'B':P2,'U':P6}.get(arm,P7)/'raw'/key
def tiles(x):return x.reshape(3,320,2,320,4).transpose(0,2,1,3,4).reshape(6,320,320,4)
def data():
    pth=ROOT/'inspect77/plan.json'
    if not pth.is_file():pth=next(LOCAL.glob('34-*/plan.json'))
    plan={(q['id'],q['seed']):q for q in read(pth)}
    dev=read(P7/'samples.json')['dev'].split()
    order=read(P7/'samples.json')['conflict'].split()
    assert len(dev)==14 and set(SWEEP)<set(dev) and len(order)==9 and set(order)<set(dev)
    rows6={(q['id'],q['arm']):q for q in table(P6/'tables/cases.csv') if q['group']=='primary'}
    rows7={(q['id'],q['arm']):q for q in table(P7/'tables/cases.csv') if q['group']=='dev'}
    check6={(q['id'],q['arm']):q for q in table(P6/'tables/hashes.csv') if q['group']=='primary'}
    check7={(q['id'],q['arm']):q for q in table(P7/'tables/hashes.csv') if q['group']=='dev'}
    audit={q['id']:float(q['gt_extract_iou']) for q in table(P7/'tables/audit.csv')}
    records={}
    for obj in dev:
        group=src(obj,'F')
        for a in LEVELS:
            if (a in ('L','U') and obj not in SWEEP) or (a=='W' and obj not in order):continue
            d=src(obj,a)
            meta=read(d/f'{a}.json')
            seed=meta['seed'];p=plan[obj,seed]
            assert seed==(2026 if obj=='X214' else 42) and meta['steps']==36
            assert sha(group/'reference.png')==p['reference']==meta['reference']
            assert sha(group/'raw.png')==p['depth']
            assert meta['rgb']==sha(d/f'{a}.png')
            if a in ('A','F'):assert p[a][1]==meta['rgb']
            if a=='W':
                assert meta['order']==[1,4,3,2,5,6] and meta['original']==p['depth'] and meta['depth']==sha(group/'swap.png')
                raw=tiles(np.asarray(Image.open(group/'raw.png').convert('RGBA')))
                swapped=tiles(np.asarray(Image.open(group/'swap.png').convert('RGBA')))
                assert np.array_equal(raw[[0,3,2,1,4,5],...],swapped)
            elif a!='A':assert meta['depth']==p['depth']
            if a!='A':
                assert meta['input']==sha(group/'input.png')
                assert meta.get('base',meta.get('scale'))==LEVELS[a]
                assert not meta.get('delta') and not meta.get('gain')
            else:assert not meta.get('depth')
            score=read(d/(('score_' if a in 'AFW' else 'measure_')+a+'.json'))
            assert score['gt']==sha(group/'GT.png') and score['sha']==meta['rgb'] and len(score['views'])==6
            means=score.get('avg',score.get('means'))
            for name in ('met3r','lpips','overlap'):
                assert abs(st.mean(float(z[name]) for z in score['views'])-means[name])<1e-6
                if a!='W':
                    assert abs(float(rows6[obj,a][name])-means[name])<1.e-6
                    assert check6[obj,a]['rgb']==meta['rgb']
                if a in 'AFW':
                    assert abs(float(rows7[obj,a][name])-means[name])<1.e-6
                    assert check7[obj,a]['out']==meta['rgb']
            records[obj,a]=dict(id=obj,seed=seed,arm=a,scale=LEVELS[a],met3r=means['met3r'],lpips=means['lpips'],
                overlap=means['overlap'],rgb_sha256=score['sha'],reference_sha256=p['reference'],
                depth_sha256=meta.get('depth') or '',gt_sha256=score['gt'])
            if a in 'AFW':
                for name in ('iou','err1','err3','err1_relaxed'):
                    assert abs(st.mean(float(z[name]) for z in score['views'])-float(rows7[obj,a][name]))<1e-6
                    records[obj,a][name]=float(rows7[obj,a][name])
    strength=[]
    for obj in dev:
        for a in ('ALBFU' if obj in SWEEP else 'ABF'):
            r=records[obj,a]
            strength.append(dict(sweep4=int(obj in SWEEP),**{k:v for k,v in r.items() if k not in ('iou','err1','err3','err1_relaxed')}))
    write('strength.csv',strength)
    write('order.csv',[dict(**records[i,a],gt_extract_iou=audit[i]) for i in order for a in 'AWF'])
    report=[]
    for label,ids,arms in [('sweep4',SWEEP,'ALBFU'),('paired14',dev,'ABF'),('order9',order,'AWF'),('order8_posthoc',[i for i in order if audit[i]>=.9],'AWF')]:
        for a in arms:
            line=dict(sample=label,n=len(ids),arm=a,scale=LEVELS[a])
            for f in ('met3r','lpips','overlap','iou','err1','err3','err1_relaxed'):
                line[f]=st.mean(records[i,a][f] for i in ids) if f in ('met3r','lpips','overlap') or label.startswith('order') else ''
            report.append(line)
    write('summary.csv',report)
    summary={(r['sample'],r['arm']):r for r in report}
    for label,tab,group,arms in [('sweep4',P6,'sweep','ALBFU'),('paired14',P6,'primary','ABF'),('order9',P7,'conflict','AWF')]:
        byarm={r['arm']:r for r in table(tab/'tables/summary.csv') if r['group']==group}
        for a in arms:
            assert all(abs(float(byarm[a][k])-summary[label,a][k])<1.e-6 for k in ('met3r','lpips'))
    assert [i for i in order if audit[i]<.9]==['N24']
    return records,summary,dev,order

@lru_cache(None)
def font(size,bold=False):
    try:return ImageFont.truetype(FONT,size,index=int(bold))
    except OSError:return ImageFont.truetype(FONT,size)
def text(d,loc,msg,size=30,color=NAVY,bold=False,anchor='mm',limit=None):
    if limit:
        while d.textlength(msg,font=font(size,bold))>limit:size-=1
    d.text(loc,msg,fill=color,anchor=anchor,font=font(size,bold),stroke_width=0)
def rgb_tile(k,a,v):
    f=src(k,a)/f'{a}.png';x=(v-1)%2*320;y=(v-1)//2*320
    im=Image.open(f).convert('RGBA');assert im.size==(640,960)
    tile=im.crop((x,y,x+320,y+320));bg=Image.new('RGB',tile.size,'#243746')
    bg.paste(tile,mask=tile.getchannel('A'))
    return bg
def input_tile(k,size):
    im=Image.open(src(k,'F')/'input.png').convert('RGBA')
    im=im.crop(im.getchannel('A').getbbox());im.thumbnail((size-12,size-12),Image.Resampling.LANCZOS)
    bg=Image.new('RGB',(size,size),FAINT);bg.paste(im,((size-im.width)//2,(size-im.height)//2),im)
    return bg
def square(d,rect):
    x1,y1,x2,y2=rect
    for width,c in ((7,'white'),(4,RED)):
        for x in range(x1,x2,17):
            for y in (y1,y2):d.line((x,y,min(x+11,x2),y),fill=c,width=width)
        for y in range(y1,y2,17):
            for x in (x1,x2):d.line((x,y,x,min(y+11,y2)),fill=c,width=width)
def strength(summary):
    w,h=1880,1550
    out=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(out)
    text(d,(35,53),'深度引导强度如何影响生成结果',49,NAVY,True,'lm')
    text(d,(w-35,54),'4 件物体   /   每件 1 个种子',32,TEAL,True,'rm')
    text(d,(35,123),'同一行使用相同输入、机位与种子。右列为同机位真值，表中数值按完整六视图计算，再对 4 件物体取平均。',32,SLATE,False,'lm',w-70)
    d.line((35,166,w-35,166),fill=RULE,width=2)
    size=236;gx=254
    cols=[90+n*gx for n in range(7)]
    for j,(title,colour) in enumerate(zip(('输入','0  无引导','0.25','0.50','0.75   F','1.00','GT'),(SLATE,BLUE,BLUE,BLUE,TEAL,BLUE,SLATE))):
        if j==4:d.rounded_rectangle((cols[j]-4,183,cols[j]+size+3,1240),radius=14,fill=MINT)
        text(d,(cols[j]+size//2,214),title,35,colour,True)
    for n,(k,v) in enumerate([('H05',5),('X082',5),('X214',2),('H14',2)]):
        y=254+245*n
        d.rounded_rectangle((cols[0],y,cols[0]+size-1,y+235),fill=FAINT,radius=9)
        out.paste(input_tile(k,173),(cols[0]+31,y+5))
        text(d,(cols[0]+size//2,y+204),f'{k}   /   V{v}',29,NAVY,True)
        for j,a in enumerate(('A','L','B','F','U','GT'),1):
            im=rgb_tile(k,a,v)
            # Same context window and aspect ratio per row.
            crop={'H05':(40,40,280,280),'X082':(40,40,280,280),'X214':(0,0,320,320),'H14':(40,40,280,280)}[k]
            out.paste(im.crop(crop).resize((size,236),Image.Resampling.LANCZOS),(cols[j],y))
    d.line((35,1251,w-35,1251),fill=RULE,width=2)
    for j,(metric,label) in enumerate([('met3r','MEt3R  ↓'),('lpips','LPIPS  ↓')]):
        y=1307+j*76
        text(d,(cols[0]+size//2,y),label,34,NAVY,True)
        low=min(summary['sweep4',a][metric] for a in 'ALBFU')
        for i,a in enumerate('ALBFU',1):
            val=summary['sweep4',a][metric];best=val==low
            if best:d.rounded_rectangle((cols[i]+5,y-30,cols[i]+size-5,y+31),fill=MINT,radius=12)
            text(d,(cols[i]+size//2,y),f'{val:.5f}',36,TEAL if best else NAVY,best)
        text(d,(cols[6]+size//2,y),'—',32,SLATE)
    d.line((35,1444,w-35,1444),fill=RULE,width=2)
    text(d,(35,1493),'0.75 的 MEt3R 最低。增加到 1.00 时，LPIPS 再降 0.00046，MEt3R 升高 0.00406。',32,SLATE,False,'lm')
    out.save(OUT/'strength.png')
def ordering(summary):
    w,h=1920,1720
    out=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(out)
    text(d,(35,51),'深度图与目标机位必须对应',49,NAVY,True,'lm')
    text(d,(w-35,51),'相机错位压力测试    /    固定强度 0.75',32,TEAL,True,'rm')
    text(d,(35,118),'W 仅交换 V2 和 V4 的深度图。两机位的仰角均为 -20°，方位角相差 120°。',32,SLATE,False,'lm')
    d.line((35,159,w-35,159),fill=RULE,width=2)
    size=300;cols=[25,336,644,967,1275,1594]
    for i,(label,c) in enumerate(zip(('输入与机位','错位深度','W   错位生成','对应深度','F   正常生成','GT   同机位真值'),(SLATE,ORANGE,ORANGE,TEAL,TEAL,SLATE))):
        text(d,(cols[i]+150,210),label,32,c,True)
    for n,(k,v,box,note) in enumerate([('X214',2,(101,73,258,164),'头颈与躯干连接异常'),('X214',4,(78,53,222,178),'头与躯干朝向冲突'),('H05',2,(174,143,235,225),'手臂旁多出一只手'),('X082',2,(61,154,241,249),'座面下支撑位置异常')]):
        y=250+n*312
        d.rounded_rectangle((cols[0],y,cols[0]+299,y+299),radius=10,fill=FAINT)
        out.paste(input_tile(k,182),(cols[0]+59,y+2))
        text(d,(cols[0]+150,y+209),f'{k}   /   V{v}',31,NAVY,True)
        text(d,(cols[0]+150,y+262),note,28,ORANGE,True,limit=285)
        for j,a in enumerate(['swap','W','raw','F','GT'],1):
            im=rgb_tile(k,a,v)
            im=im.crop((40,40,280,280)).resize((size,size),Image.Resampling.LANCZOS)
            out.paste(im,(cols[j],y))
            if j in (1,3):
                d.rounded_rectangle((cols[j]+9,y+8,cols[j]+77,y+50),radius=8,fill=ORANGE if j==1 else TEAL)
                text(d,(cols[j]+43,y+29),f'V{6-v if j==1 else v}',26,'white',True)
            else:
                l,t,r,b=box
                square(d,(cols[j]+round(1.25*(l-40)),y+round(1.25*(t-40)),cols[j]+round(1.25*(r-40)),y+round(1.25*(b-40))))
    d.line((35,1513,w-35,1513),fill=RULE,width=2)
    text(d,(35,1567),'9 件物体各取 1 个种子，恢复正确对应后，9 件的轮廓 IoU 上升，8 件的 LPIPS 下降，5 件的 MEt3R 下降。',31,NAVY,True,'lm',w-70)
    text(d,(35,1650),'红框指示同机位的观察区。上图展示其中 3 件，恢复机位对应后仍可能存在肢体融合或细节误差。',31,SLATE,False,'lm')
    out.save(OUT/'order.png')

def notes(records,summary,dev,order):
    def fmt(sample,arms,order_test=False):
        rows=['| 设置 | MEt3R ↓ | LPIPS ↓ | 平均重叠比例 |'+(' 轮廓 IoU ↑ |' if order_test else ''),
              '|---|---:|---:|---:|'+('---:|' if order_test else '')]
        for arm in arms:
            s=summary[sample,arm]
            label={'A':'A 无引导','F':'F 正确对应，0.75','W':'W 交换 V2/V4，0.75'}.get(arm,f"{s['scale']:.2f}")
            rows.append(f"| {label} | {s['met3r']:.5f} | {s['lpips']:.5f} | {s['overlap']:.5f} |"+(f" {s['iou']:.5f} |" if order_test else ''))
        return '\n'.join(rows)
    test_rows=[]
    for label,ids,prev,post in [('sweep4',SWEEP,'A','F'),('sweep4',SWEEP,'F','U'),('paired14',dev,'A','F'),('paired14',dev,'B','F'),('order9',order,'W','F')]:
        def delta(field):
            return [records[obj,post][field]-records[obj,prev][field] for obj in ids]
        ds=delta('met3r');ps=delta('lpips')
        test_rows.append(dict(sample=label,n=len(ids),before=prev,after=post,
            met3r_delta=st.mean(ds),lpips_delta=st.mean(ps),met3r_lower=sum(t<0 for t in ds),
            lpips_lower=sum(t<0 for t in ps),both_lower=sum(x<0 and y<0 for x,y in zip(ds,ps)),
            iou_delta=st.mean(delta('iou')) if prev=='W' else '',iou_higher=sum(t>0 for t in delta('iou')) if prev=='W' else '',
            err1_delta=st.mean(delta('err1')) if prev=='W' else '',err1_lower=sum(t<0 for t in delta('err1')) if prev=='W' else ''))
    write('paired.csv',test_rows)
    assert [(r['met3r_lower'],r['lpips_lower'],r['both_lower']) for r in test_rows]==[(4,4,4),(2,3,2),(10,13,10),(10,12,9),(5,8,5)]
    assert test_rows[-1]['iou_higher']==test_rows[-1]['err1_lower']==9
    def unsupported(group):
        return '、'.join(f"{summary[group,a]['err1']:.2%}" for a in 'AWF')
    msg=f"""# 固定深度引导的两项消融

这两项实验回答不同问题。强度实验决定六视图生成时给深度条件多大权重。错位实验检验深度是否需要与目标机位一一对应。所有数字均来自已有的 A6000 六视图输出，不涉及后续三维重建。

## 配对原则

按原档案的 14 个样本 ID 配对，每个 ID 只有一个随机种子，X214 用 2026，其余用 42。同一 ID 的各组使用相同参考图、随机种子和 36 步联合去噪。各引导组共用同一份 TGS 预测深度，错位组仅改变拼接位置。GT 只用于评价和图示。样本中存在同类物体及相近变体，计数按 ID 统计。4 例强度扫描和 9 例错位实验均来自这 14 例，也与主实验重合，不能相加或充当独立复验。改善件数为同一 ID 的严格配对比较，分母为物体数，非图像数。

MEt3R 在 256 × 256 下评测 V1→V2、V2→V3、V3→V4、V4→V5、V5→V6、V6→V1，使用 MASt3R、DINO16、FeatUp 和余弦距离。平均重叠比例取该指标返回的有效重叠掩码占比，供解释 MEt3R 时参考。LPIPS 使用 AlexNet v0.1，在 320 × 320 下逐视图与同机位 GT 比较。轮廓 IoU 比较生成前景与同机位真值掩码。每项指标先在每个样本的六对视图或六个机位上等权平均，再对各样本等权平均。差值使用未舍入原数计算。

## 一、固定权重的选择

### 4 例五档扫描

样本为 {'、'.join(SWEEP)}。0 表示 A 直接无引导生成。0.25、0.50、0.75、1.00 分别对应旧档案 L、B、F、U，均为同一常数作用于全部深度控制残差。

{fmt('sweep4','ALBFU')}

![同一输入与种子下五档强度对照](strength.png)

从 0 增至 0.75 时，两项均值逐档降低。继续增至 1.00 后，MEt3R 升高 0.00406，LPIPS 下降 0.00046。以本章优先考察的跨视图一致性为依据，后续取 0.75。0.75 和 1.00 的 MEt3R 各在 2 例占优，这一选择只代表样本均值上的折中。H05 可观察背面的举臂姿态，H14 可观察上臂与躯干的连接，X214 提示侧视肢体仍可能缺失。图中每行只取一个机位展示，表中评测覆盖所有机位。

### 14 例同输入配对

样本为 {'、'.join(dev)}。14 例均有 0.50 和 0.75，只有上述 4 例具有完整五档。保留 A 供参考。

{fmt('paired14','ABF')}

0.50 提高至 0.75 后，MEt3R 平均降低 0.01475，10/14 例改善。LPIPS 平均降低 0.03013，12/14 例改善。两项同时改善的有 9/14 例。相对 A，F 有 10/14 例 MEt3R 降低，13/14 例 LPIPS 降低，10/14 例两项均降低。本组没有 14 例与 1.00 的完整配对。

## 二、深度与目标相机的对应关系

原档案的错位子集为 {'、'.join(order)}。W 和 F 都使用强度 0.75。F 按 V1 至 V6 的顺序拼为 3 行 2 列，W 把输入深度顺序设为 1、4、3、2、5、6，保持目标相机、参考图和评价顺序不动。V2、V4 仰角均为 -20°，方位角分别为 90° 和 210°。两组使用完全相同的六个深度块。此操作检验错误对应造成的影响，不能单独证明共享三维表示优于所有其他深度来源。

{fmt('order9','AWF',True)}

![交换深度机位的对照](order.png)

从 W 恢复到 F，MEt3R 平均降低 0.01366，5/9 例改善。LPIPS 平均降低 0.02294，8/9 例改善。轮廓 IoU 平均增加 0.03627，9/9 例均有改善。两项距离同时下降的有 5/9 例。最稳定的证据来自物体轮廓和对应机位的外观保真度。错误机位也能给出看似合理的形状，MEt3R 并非总能检测这类变化。

图中选取 3 例的 4 个目标机位。X214 展示 V2、V4 两个被互换的方向，H05 和 X082 展示同一错位操作下手臂及座面支撑的变化。红框为人工标注的同位置观察窗，未用于计算任何指标。深度图左上角标注深度来自哪个机位。完整评分使用所有六个机位，包含没有被直接互换的四个机位。

### 可选诊断与局限

无支持率 err1 只作轮廓相容性诊断，建议不列作核心结论。对目标机位的每个前景像素，沿相机射线在相机深度 0.9 至 3.1 内等距采样 144 点。对每个点，投影到另外五个相机，检查是否同时落在五个前景掩码内。掩码先用 3 × 3 核膨胀一次以容许 1 像素误差。如果所有采样点都未能同时命中五个掩码，则记该像素无支持。分母为本视图前景像素数，随后按六视图和样本等权平均。err3 将核改为 7 × 7，err1_relaxed 将所需命中数降至 4。该几何检验无法识别一致画错的部件、纹理错误与语义错位。

9 例的 A、W、F 依次为 {unsupported('order9')}，F 相对 W 有 9/9 例下降，但 F 的均值高于 A。自动分割按图像边界 RGB 中位数估计背景，逐像素 RGB 均方根距离超过 12 与边界距离中位数 6 倍中的较大值时记作前景，并移除少于 48 像素的八连通区域。分割质量会显著影响轮廓指标。N24 即使用 GT 彩图自动提取前景，与真实掩码的平均 IoU 也仅为 0.402。事后只保留 GT 自动提取 IoU 至少 0.90 的 8 例，仅排除 N24，A、W、F 分别为 {unsupported('order8_posthoc')}。这组敏感性检查显示无支持率对分割误差敏感，正文所有 9 例统计全部保留 N24。

## 数据与复核

- `strength.csv` 存放 50 条逐样本原始均值，14 × 3 加 4 × 2。过滤 `sweep4=1` 得到完整五档的 20 条记录。过滤 `arm` 为 A、B、F 得到 14 例三档。
- `order.csv` 存放 27 条逐样本记录，含 9 例 A、W、F 及前景提取审计值。`err1` 等字段保存 [0,1] 比例。
- `summary.csv` 按组汇总，`paired.csv` 的差值为后者减前者。指标值保留未舍入小数。图文中用五位小数或百分比展示。
- 原档案 `contour46/tables/cases.csv`、`chapter47/tables/cases.csv`、`chapter47/tables/audit.csv` 和 `chapter47/samples.json` 提供分组和核查依据。图片和逐视图得分来自 `final42/raw/<ID>` 的 B、`contour46/raw/<ID>` 的 L/U、`chapter47/raw/<ID>` 的 A/W/F、原图、真值和深度。
- 评价实现见 `contour46/code/eval46.py`、`chapter47/code/score.py`、`chapter47/code/upstream/real37_eval.py`。机位互换见 `chapter47/code/swap.py`。
- 运行 `python3 -B ablation84.py`，需 NumPy、Pillow 与中文字体。脚本读取同级上层结果目录中的 final42、contour46、chapter47、inspect77/plan.json，也可指定环境变量 CH3_PROJECT 为结果目录。Mac 备选档案为 THESIS3 指定的第三章目录（默认 ~/thesis/第三章）下编号 02、06、07、34。可通过 CJK_FONT 指定字体。脚本核对各组原图、参考图、深度、生成结果和真值的 SHA-256，逐像素核对错位顺序，并从逐视图评分重新检查均值与配对件数。脚本复核已有得分及插图，不重新运行神经网络。
"""
    (OUT/'notes.md').write_text(msg,encoding='utf-8')
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    records,summary,dev,order=data()
    notes(records,summary,dev,order)
    strength(summary)
    ordering(summary)
    print('Checked 50 strength records and 27 order records, including repeated A/F controls.')
