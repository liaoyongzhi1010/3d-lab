"""Rebuild numeric tables in the chapter 3 backend note from fully scored comparisons."""
from overview78 import ROOT,read
from statistics import mean
from pathlib import Path
import json
def index(src,cols):
    rows=read(src)
    out={tuple(r[k] for k in cols):r for r in rows}
    assert len(out)==len(rows)
    return out
def run():
    data=index(ROOT/'overview.csv',['group','arm','metric'])
    stats=[index(folder/'backend-summary.csv',['group','contrast','metric']) for folder in [ROOT,ROOT/'conditioned']]
    wins=[index(folder/'backend-wins.csv',['group','contrast']) for folder in [ROOT,ROOT/'conditioned']]
    def val(b,k,g='main',a='F'):return float(data[g,a,k][b])
    def fmt(b,k,g='main',a='F'):return f'{val(b,k,g,a):.4f}'
    def ci(st):return f"[{float(st['lo']):+.4f}, {float(st['hi']):+.4f}]"
    names={'FS':'FreeSplatter-O','DA3':'DA3 自估机位','POSE':'DA3 加机位条件'}
    gnames={'main':'开发集 26 件','synthetic':'其中合成 17 件','GSO':'其中扫描 9 件','transfer':'新增原机位 6 件','side':'新增转 90° 同 6 件','main_exclude_pilot_ids':'剔除先导涉及的物体后 22 件'}
    note=(ROOT/'decision.txt').read_text().strip()
    lines=['# 第三章 · 相同六视图的 3DGS 后端对照','',note,'',
           '离线打开 [图册](index.html)，切换物体、种子和 A/F。上方两行为生成图和对应真值，下方四行为同一批新机位的三个渲染结果及真值。V 与 N 表示两套相机。 [红框对照](comparison.png) · [局部失真](limits.png) · [汇总数据](overview.csv) · [复现步骤](protocol.md)','',
           '## 最终重建定性展示','',
           '![最终 3DGS 的红框对照](selected.png)','',
           '以下四件是按最终重建清晰度和六个新视角平均 IoU、LPIPS 均改善选取的定性例子。两条流程共用 FreeSplatter-O。主表不按展示标准筛选，保留全部种子。','',
           '- [伸手玩偶 H14，种子 2026](selected/H14-2026.jpg) 的 V3 可见侧脸异常，N3 可见三个黑眼点。F 组在该新机位可见两个，GT 也为两个。','- [方头机器人 H04，种子 42](selected/H04-42.jpg) 的 V5 和 N2 在无引导下看不到抬起的手。F 和 GT 同角度均可见。相机和手臂姿态都会影响遮挡，只能确认可见性改善。','- [扫描玩具车 X174，种子 2718](selected/X174-2718.jpg) 的 N5 车头前方离散黄块减少，顶面细节仍缺失。','- [扫描飞机 X211，种子 42](selected/X211-42.jpg) 的 N4 机身轮廓更接近目标，机翼花纹还不完整。','',
           '![重建质量](overview.png)','',
           '## 固定深度引导之后，更换后端有什么变化','',
           '主集为 26 件物体、78 个物体与种子组合。每个组合有六个新视角。各模型使用相同的生成 RGB 和前景来源。DA3 加机位条件时额外输入生成器的相机设定。真实图像、真实深度和目标轮廓均不参与重建。','',
           '| 后端 | IoU ↑ | LPIPS ↓ | 全图 PSNR ↑ | 并集 PSNR ↑ | 相对 FreeSplatter-O 两项改善 / 两项变差 |',
           '|---|---:|---:|---:|---:|---:|']
    for m in names:
        w='参照'
        if m!='FS':
            q=wins[int(m=='POSE')]['all','backend_F']
            w=q['both_better']+' / '+q['both_worse']
        lines.append('| '+names[m]+' | '+' | '.join(fmt(m,k) for k in ('iou','lpips','psnr','union_psnr'))+' | '+w+' |')
    lines+=['','两项改善须 IoU 上升且 LPIPS 下降。两项变差则方向相反。其余情况不计为胜负。PSNR 单位为 dB。并集随预测轮廓变化，单看像素误差可能遗漏模糊、漂浮色块或位置偏移。','']
    for i,name in enumerate(('DA3 自估机位','DA3 加机位条件')):
        w=wins[i]['all','backend_F']
        lines.append(f"- {name}减 FreeSplatter-O 的物体级配对 95% 区间，IoU 为 {ci(stats[i]['all','backend_F','iou'])}，LPIPS 为 {ci(stats[i]['all','backend_F','lpips'])}。先按物体平均后有 {w['objects_both_better']}/26 件两项改善，三个种子都两项改善的有 {w['all_seeds_both_better']}/26 件。")
    lines+=['','## 引导收益是否依赖特定重建器','',
            'A 使用原始 Zero123++。F 使用 TGS 的同一高斯场渲染六个相对深度，经固定权重 0.75 的 Depth ControlNet 引导。两组共用参考图和上游种子。','',
            '| 后端 | A → F 轮廓 IoU ↑ | A → F 感知距离 LPIPS ↓ | 同时改善 / 78 |','|---|---:|---:|---:|']
    for m in names:
        w=wins[int(m=='POSE')]['all','guidance_'+('FS' if m=='FS' else 'DA3')]
        lines.append('| '+names[m]+' | '+' | '.join(fmt(m,k,a='A')+' → '+fmt(m,k) for k in ('iou','lpips'))+' | '+w['both_better']+' |')
    lines+=['','上游相邻生成视图的 MEt3R 从 0.28589 降至 0.26627，变化的物体级 95% 区间为 [−0.03816, +0.00025]，包含零。新视角渲染改善可以支持下游效用，不能单独证明视图间部件冲突稳定消失。','',
            '## 机位条件的影响','']
    rows=[r for r in read(ROOT/'conditioned/backend-poses.csv') if r['split']=='main']
    assert len(rows)==78
    old=[r for r in read(ROOT/'backend-poses.csv') if r['split']=='main']
    angles=[mean(float(r[k]) for r in rs) for k,rs in [('FS_F_deg',old),('DA3_F_deg',old),('DA3_F_deg',rows)]]
    lines+=['F 组下，输入相机旋转配准后的平均残差分别为 FreeSplatter-O %.2f°、DA3 自估 %.2f°、DA3 加条件 %.2f°。给定生成器的名义相机自然有助于减小此残差，不能把它当作独立的位姿精度验证。'%tuple(angles),'',
            '| 子集 | FS 的 IoU / LPIPS | DA3 自估 | DA3 加条件 | 加条件较 FS 两项改善 | 加条件较自估两项改善 |','|---|---:|---:|---:|---:|---:|']
    for g in gnames:
        r=data[g,'F','iou']
        lines.append('| '+gnames[g]+' | '+' | '.join(fmt(m,'iou',g)+' / '+fmt(m,'lpips',g) for m in names)+' | '+r['wins_FS']+'/'+r['pairs']+' | '+r['wins_DA3']+'/'+r['pairs']+' |')
    lines+=['','8 对先导已包含在后续汇总，单独见 [先导对照](pilot.csv)。上表最后一行为敏感性分析。两个新增方向只使用种子 42，不能将其合并当作 12 件物体。所有样本保留。','',
            '## 值得回看的结构','',
            '- [玩具马](plates/main-X214-123-F.jpg)与[玩偶](plates/main-H14-42-F.jpg)展示肢体重影、脸部和抬臂方向。','- [剪刀](plates/main-X216-2026-F.jpg)展示位置恢复后手柄孔洞仍然填实。','- [杯子](plates/transfer-Q03-42-F.jpg)展示缺失把手。单张输入看不到把手，仅凭它无法确定背面真实形状。','- [快艇](plates/transfer-Q04-42-F.jpg)展示人偶和船身的间隔被填充。[玩具桌](plates/main-X210-123-F.jpg)展示画面漂浮色块。','',
            '这些案例按可读性选取。局部红框描述可见差异，不能把每一处与真值的偏差都称为跨视图不一致。','',
            '完整的三组分数见 [triplets.csv](triplets.csv)。[自估机位](backend-summary.csv)和[提供机位条件](conditioned/backend-summary.csv)分别保留 8 份明细及统计表。图册支持逐机位查看。服务器保留全部 PLY，Mac 第 35 组的 models 目录附有部分样本。']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
