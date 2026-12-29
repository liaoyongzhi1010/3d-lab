"""A/F only. Regenerate the per-object stability data, figure and notes from inspect83.
Run python3 -B inspect84/stability84.py with NumPy and Pillow. Optionally set
CH3_PAIRS to the directory with rgb-pairs.csv and geo-pairs.csv, CJK_FONT to
a Chinese font. No network access or model inference is required.
"""
import csv, os, math
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
SRC=Path(os.environ.get('CH3_PAIRS',HERE.parent/'inspect83'))
OUT=HERE/'stability'
FONT=os.environ.get('CJK_FONT','/System/Library/Fonts/Hiragino Sans GB.ttc')
NAMES={'all':'全部','synthetic':'合成物体','GSO':'GSO 扫描物体'}
LABELS={'rgb_met3r':'六视图 MEt3R','rgb_lpips':'六视图 LPIPS','rgb_iou':'六视图 IoU',
        'geo_lpips':'GeoLRM LPIPS','geo_iou':'GeoLRM IoU'}
METRICS=list(LABELS)
SIGN={k:(-1 if k.endswith(('met3r','lpips')) else 1) for k in METRICS}
EPS=1e-9

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def load(stage):
    with (SRC/(stage+'-pairs.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['arm'] in ('A','F')]
    data={}
    for r in rows:
        key=r['id'],int(r['seed']),r['arm']
        assert key not in data and r['key']==f'{key[0]}-{key[1]}' and r['tag']==r['key']+'-'+r['arm']
        assert len(r['source'])==64
        data[key]=r
    assert len(data)==156
    return data

def summarize():
    rgb=load('rgb');geo=load('geo')
    assert set(rgb)==set(geo)
    cases={}
    for key,row in rgb.items():
        i,seed,arm=key
        assert all(row[k]==geo[key][k] for k in ('key','label','group','source','seed','arm','tag'))
        assert i not in cases or cases[i]==(row['group'],row['label'])
        cases[i]=(row['group'],row['label'])
    ids=sorted(cases)
    assert Counter(cases[i][0] for i in ids)=={'synthetic':17,'GSO':9}
    pair_rows=[];object_rows=[];by_id={}
    for i in ids:
        group,label=cases[i]
        seeds=[2718 if i=='X174' else 42,123,2026]
        assert {(s,a) for k,s,a in rgb if k==i}=={(s,a) for s in seeds for a in ('A','F')}
        vals={}
        for seed in seeds:
            pair=dict(id=i,label=label,group=group,seed=seed)
            for arm in ('A','F'):
                key=i,seed,arm
                pair[arm+'_source_sha256']=rgb[key]['source']
                pair[arm+'_ply_sha256']=geo[key]['ply']
                for name in METRICS+['rgb_overlap','geo_psnr']:
                    stg,k=name.split('_')
                    v=float((rgb if stg=='rgb' else geo)[key][k])
                    assert math.isfinite(v)
                    pair[arm+'_'+name]=v
                    vals.setdefault(name,{}).setdefault(arm,[]).append(v)
            for name in METRICS:
                pair['gain_'+name]=SIGN[name]*(pair['F_'+name]-pair['A_'+name])
            pair_rows.append(pair)
        result={}
        for name in METRICS+['rgb_overlap','geo_psnr']:
            a,f=(np.array(vals[name][k],float) for k in ('A','F'))
            delta=f-a
            gains=SIGN.get(name,1)*delta
            score=dict(A=a.mean(),F=f.mean(),F_minus_A=delta.mean(),gain=gains.mean(),
                       better=int((gains>EPS).sum()),tied=int((abs(gains)<=EPS).sum()),worse=int((gains< -EPS).sum()))
            if name=='rgb_overlap':
                score.update(gain='',better='',tied='',worse='')
            object_rows.append(dict(id=i,label=label,group=group,metric=name,**score,
                                    **{f'slot{j}_seed':s for j,s in enumerate(seeds,1)},
                                    **{f'slot{j}_F_minus_A':d for j,d in enumerate(delta,1)}))
            result[name]=dict(**score,g=gains)
        by_id[i]=result
    # Same resampling stream and lexical order as analyze83.py for the first
    # three A/F RGB groups. Keep each object's three paired seeds together.
    rng=np.random.default_rng(8317)
    summary={};summary_rows=[];joint_rows=[]
    for scope in ('all','GSO','synthetic'):
        ix=[i for i in ids if scope=='all' or cases[i][0]==scope]
        n=len(ix); d={}
        for name in METRICS+['rgb_overlap','geo_psnr']:
            rows=[by_id[i][name] for i in ix]
            g=np.stack([r['g'] for r in rows])
            p=np.asarray([r['F_minus_A'] for r in rows])
            lo=hi=''
            if name.startswith('rgb_'):
                lo,hi=np.quantile(rng.choice(p,(20000,n),replace=True).mean(1),[.025,.975])
            s=dict(scope=scope,objects=n,pairs=n*3,metric=name,A=np.mean([r['A'] for r in rows]),
                   F=np.mean([r['F'] for r in rows]),F_minus_A=p.mean(),rgb_ci95_lo=lo,rgb_ci95_hi=hi,
                   n_pairs_better=int((g>EPS).sum()),n_pairs_tied=int((abs(g)<=EPS).sum()),n_pairs_worse=int((g< -EPS).sum()),
                   n_objects_mean_better=int((g.mean(1)>EPS).sum()),n_objects_mean_worse=int((g.mean(1)< -EPS).sum()),
                   n_objects_3of3=int((g.min(1)>EPS).sum()),n_objects_0of3=int((g.max(1)<=EPS).sum()))
            if name=='rgb_overlap':
                for k in s:
                    if k.startswith('n_'):s[k]=''
            summary_rows.append(s);d[name]=s
        summary[scope]=d
        for title,cols in [('rgb_met3r+rgb_lpips',METRICS[:2]),('all_five',METRICS)]:
            arr=np.asarray([[by_id[i][name]['g'] for name in cols] for i in ix])
            joint_rows.append(dict(scope=scope,metrics=title,objects=n,pairs=n*3,
                n_pairs_all_better=int((arr.min(1)>EPS).sum()),
                n_objects_means_all_better=int((arr.mean(2).min(1)>EPS).sum()),
                n_objects_3of3_all_better=int((arr.min((1,2))>EPS).sum())))
    assert [summary['all'][name]['n_objects_3of3'] for name in METRICS]==[14,23,23,22,23]
    assert [summary['GSO'][name]['n_objects_3of3'] for name in METRICS]==[5,8,7,7,7]
    assert [summary['all'][name]['n_pairs_better'] for name in METRICS]==[54,72,71,69,71]
    assert abs(summary['all']['rgb_met3r']['rgb_ci95_hi']-0.0006048639882037446)<1e-9
    assert all(r['n_pairs_tied']==0 for r in summary_rows if r['metric'] in METRICS)
    write('pairs.csv',pair_rows);write('objects.csv',object_rows);write('summary.csv',summary_rows);write('joint.csv',joint_rows)
    return cases,by_id,summary,joint_rows

NAVY='#112F49';SLATE='#456276';TEAL='#006B61';RUST='#A33712';LIGHT='#EFF4F8';RULE='#C5D4DD'
MINT='#D4F1E8';PEACH='#FFE4D3';BLUE='#255483'
@lru_cache(None)
def font(size,bold):
    try:return ImageFont.truetype(FONT,size,index=int(bold))
    except OSError:return ImageFont.truetype(FONT,size)
def draw_chart(cases,items,summary):
    w=2050;h=2240
    im=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(im)
    def text(x,y,s,size,color=NAVY,b=False,anchor='mm',limit=None):
        if limit:
            while d.textlength(s,font=font(size,b))>limit:size-=1
        d.text((x,y),s,font=font(size,b),fill=color,anchor=anchor)
    def line(y,c=RULE,sw=2):d.line((36,y,w-36,y),fill=c,width=sw)
    def symbol(x,y,v):
        fg,bg=(TEAL,MINT) if v>EPS else (RUST,PEACH) if v< -EPS else (SLATE,LIGHT)
        d.rounded_rectangle((x-16,y-16,x+16,y+16),radius=7,fill=bg)
        if abs(v)>EPS:
            d.line((x-9,y,x+9,y),fill=fg,width=4)
            if v>0:d.line((x,y-9,x,y+9),fill=fg,width=4)
        else:d.ellipse((x-3,y-3,x+3,y+3),fill=fg)
    text(36,56,'固定深度引导的改善能否在不同种子下重复？',50,NAVY,True,'lm')
    text(w-38,56,'26 件物体    /    78 组配对',34,TEAL,True,'rm')
    text(38,127,'A 为无引导，F 为 TGS 固定深度引导。每件物体使用 3 个种子。六视图指标评估生成图，GeoLRM 指标评估重建后的新视图。',31,SLATE,False,'lm',w-78)
    line(171)
    cx=[520+i*329 for i in range(5)]
    text(42,219,'全部 26 件',36,NAVY,True,'lm')
    text(42,277,'组均值   A → F',31,SLATE,False,'lm')
    text(42,332,'三次均改善的件数',30,TEAL,True,'lm')
    for x,name in zip(cx,METRICS):
        s=summary['all'][name]
        text(x,219,LABELS[name]+(' ↓' if SIGN[name]<0 else ' ↑'),33,BLUE if name.startswith('rgb') else TEAL,True,limit=315)
        text(x,276,f"{s['A']:.4f} → {s['F']:.4f}",31,NAVY,True)
        text(x,330,f"{s['n_objects_3of3']} / 26",37,TEAL,True)
    line(378)
    text(40,421,'逐件平均改善量',31,NAVY,True,'lm')
    text(312,421,'MEt3R 和 LPIPS 取 A - F，IoU 取 F - A。',30,SLATE,False,'lm')
    symbol(1010,421,1);text(1041,421,'改善',30,TEAL,True,'lm')
    symbol(1150,421,-1);text(1180,421,'退化',30,RUST,True,'lm')
    text(1324,421,'每格右侧的三个符号对应三个种子。',30,SLATE,False,'lm')
    y=466;step=51
    for scope in ('synthetic','GSO'):
        group=sorted((i for i in cases if cases[i][0]==scope),key=lambda i:-items[i]['rgb_met3r']['gain'])
        d.rounded_rectangle((35,y,w-35,y+104),radius=10,fill=LIGHT)
        text(47,y+31,f"{NAMES[scope]}   {len(group)} 件",32,NAVY,True,'lm',299)
        text(47,y+76,'组均值 / 三次均改善',26,SLATE,False,'lm')
        for x,name in zip(cx,METRICS):
            q=summary[scope][name]
            text(x,y+31,f"{q['A']:.4f} → {q['F']:.4f}",30,NAVY,True)
            text(x,y+76,f"{q['n_objects_3of3']} / {len(group)}",28,TEAL,True)
        y+=111
        for j,i in enumerate(group):
            mid=y+step//2
            if j%2:d.rectangle((35,y,w-35,y+step-1),fill='#F8FAFC')
            text(44,mid,i,26,SLATE,True,'lm')
            text(140,mid,cases[i][1],28,NAVY,False,'lm',202)
            for x,name in zip(cx,METRICS):
                rec=items[i][name];g=rec['gain']
                text(x+14,mid,f'{g:+.4f}',29,TEAL if g>0 else RUST,True,'rm')
                for z,sg in enumerate(rec['g']):symbol(x+52+40*z,mid,sg)
            y+=step
        for x in cx:d.line((x-165,y-step*len(group),x-165,y-1),fill=RULE,width=1)
        y+=14
    line(y+2)
    text(39,y+51,'三个符号按 42、123、2026 排列。X174 首个种子为 2718。各组按 MEt3R 平均改善量排序，全部样本均列出。',29,SLATE,False,'lm',w-80)
    text(39,y+115,'GSO 扫描件中有 4 件的 MEt3R 平均值变差。X174 的 MEt3R 三次均变差，重建 LPIPS 和 IoU 却三次均改善。',31,NAVY,True,'lm',w-80)
    assert y+150<h
    im.crop((0,0,w,y+171)).save(OUT/'figure.png')

def notes(cases,items,summary,joint_rows):
    def detail(scope):
        lines=['| 指标 | A | F | 差值 F−A | 改善的配对数 | 三次均值改善的物体数 | 三次都改善的物体数 |',
               '|---|---:|---:|---:|---:|---:|---:|']
        for key in METRICS:
            r=summary[scope][key]
            title=LABELS[key]+(' ↓' if SIGN[key]<0 else ' ↑')
            lines.append(f"| {title} | {r['A']:.5f} | {r['F']:.5f} | {r['F_minus_A']:+.5f} | {r['n_pairs_better']}/{r['pairs']} | {r['n_objects_mean_better']}/{r['objects']} | {r['n_objects_3of3']}/{r['objects']} |")
        return '\n'.join(lines)
    def ci(scope):
        s=summary[scope]['rgb_met3r']
        return f"[{s['rgb_ci95_lo']:+.5f}, {s['rgb_ci95_hi']:+.5f}]"
    def negatives(scope):
        return '、'.join(i+' '+cases[i][1] for i in sorted(cases) if cases[i][0]==scope and items[i]['rgb_met3r']['gain']<0)
    assert [r['n_objects_3of3_all_better'] for r in joint_rows]==[13,13,4,4,9,9]
    msg=f"""# 26 件物体在三个随机种子下的配对复核

固定深度引导对生成图像和重建新视图的保真度改善较稳定。26 件物体中，23 件的生成 LPIPS 和 22 件的重建 LPIPS 在三个种子下均降低。衡量生成视图间一致性的 MEt3R 有 14 件在三个种子下均降低。GSO 扫描物体的平均 MEt3R 从 0.27313 降至 0.26622，9 件中仍有 4 件的平均值变差。

![每件物体在三个种子下的改善方向和平均改善量](figure.png)

图中每行对应一个物体 ID，每列右侧三个符号分别对应 42、123、2026。X174 用 2718 替代 42。绿色加号表示该种子下 F 优于 A，橙色减号表示退化。行内数值为平均改善量，MEt3R 和 LPIPS 取 A−F，IoU 取 F−A，正值有利于 F。下列表格统一按 F−A 报告原始差值。差值及改善件数都用未舍入值计算。

## 统计口径

A 为 Zero123++ v1.1 无引导，F 使用同一输入的 TGS 预测几何和固定强度 0.75 的深度引导。每个 ID 的三个种子逐一配对。生成指标先在六个机位或相邻闭环的六对视图上平均，GeoLRM 指标先在重建后另外六个机位上平均。按同一物体 ID 取三个种子的均值，再取组内物体等权均值。若 F 对某物体三个种子的平均表现更好，计入“均值改善”。只有三个种子全部改善，才计入“三次都改善”。两者的分母均按物体计。改善阈值沿用原统计脚本的数值容差 1e-9，五项指标均无持平记录。三次均有改善只说明方向一致，无法据此推定提升具有足够大的视觉差异。

本次复核保留开发样本中的全部 17 个合成物体 ID 和 9 个 GSO 扫描物体 ID。GSO 输入是扫描模型渲染图。相似玩偶与支撑结构的变体可能相互关联，78 对结果共享 26 个输入，不能视为 78 个独立物体。GT 仅用于评估保真度和展示。MEt3R 的有效重叠区域随生成结果变化，对局部语义错误的响应也可能与其他指标不同。六视图轮廓 IoU 还受自动提取前景的影响，尤其是低对比度物体。

## 全部 26 件

{detail('all')}

六视图 MEt3R 与 LPIPS 同时改善的有 52/78 对。五项指标同时改善的有 48/78 对。若要求同一物体的三个种子都满足五项同时改善，有 13/26 件，其中合成物体 9/17 件，GSO 扫描物体 4/9 件。上述联合计数为事后描述，五项指标相互相关。

## 合成物体 17 件

{detail('synthetic')}

MEt3R 按物体平均变差的有 {negatives('synthetic')}。N15 三齿工具的 MEt3R 均值虽降低，但只有一个种子改善，生成与重建的 LPIPS、IoU 在三个种子下均变差。

## GSO 扫描物体 9 件

{detail('GSO')}

MEt3R 按物体平均变差的有 {negatives('GSO')}。其中 X174 的 MEt3R 三次均变差，但其余四项三次均改善。X212 的生成 LPIPS 三次均降低，重建 LPIPS 却三次均升高。X206 的 MEt3R 三次均改善，重建 IoU 三次均退化。因此需要分别报告生成视图内部的一致性、同机位保真度与下游重建效果。

## MEt3R 的不确定性

对 F−A 的 MEt3R 差值按物体 ID 整体重采样，每次保留该物体三个种子。20,000 次 bootstrap 的 2.5% 至 97.5% 分位区间，全部物体为 {ci('all')}，合成物体为 {ci('synthetic')}，GSO 为 {ci('GSO')}。总体和 GSO 区间都跨过零。因此本组可以报告 MEt3R 平均下降，同时明确扫描组和总体仍有不确定性。区间描述该开发样本内部波动，无法校正样本选择偏差。

## 可复核材料

- `pairs.csv` 保留 78 条 A/F 配对、评分和原始文件摘要。`objects.csv` 按物体及指标列出均值、逐种子的差值和改善次数。`summary.csv` 为分组汇总。`joint.csv` 为多项指标同时改善的计数。
- `rgb_overlap` 仅记录有效重叠比例，不按升降判定优劣。`geo_psnr` 为补充指标，未纳入五项联合计数。`gain` 与图中的改善量同向，`F_minus_A` 是原始差值。
- 运行 `python3 -B stability84.py` 需要 NumPy、Pillow 和中文字体。默认从上层目录的 `inspect83/rgb-pairs.csv`、`inspect83/geo-pairs.csv` 读取 A、F 记录。可设 CH3_PAIRS 指向这两个原始文件所在目录，CJK_FONT 指向字体文件。脚本核对配对 ID、种子、来源分组和六视图摘要，沿用原始分析脚本的 NumPy 随机数种子 8317 和抽样顺序，复核生成指标的物体重采样区间。该脚本不重新运行模型。
"""
    (OUT/'notes.md').write_text(msg,encoding='utf-8')

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    data=summarize()
    draw_chart(*data[:3]);notes(*data)
    print('Verified 78 A/F pairs on 26 IDs, including 9 GSO objects.')
