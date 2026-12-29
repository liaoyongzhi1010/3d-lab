"""Reproduce the retrospective seed plates and transcription of visual observations.

Place next to examples84.py. Reads only the A, F and GT archives. Text observations
are manually transcribed from the images, not estimates produced by a classifier.
"""
import csv, json
from PIL import Image, ImageDraw, PngImagePlugin
import examples84 as ex

SEEDS = (42, 123, 2026)
SPECS = {}

def register(oid, title, windows, rule, gt, summary, observations):
    """Window coordinates are (x, y, width, height) on the 320-pixel source frame."""
    assert len(observations) == len(SEEDS) and len(gt) == len(windows)
    for seed, row in zip(SEEDS, observations):
        assert len(row) == 5 and len(row[0]) == len(row[2]) == len(windows), (oid, seed)
    for x, y, w, h in windows.values():
        assert 0 <= x < x+w <= 320 and 0 <= y < y+h <= 320
    SPECS[oid] = title, windows, rule, gt, summary, observations

register('H05','举手玩偶  /  举臂和背面眼睛',
    {1:(68,37,190,194),2:(68,37,190,194),5:(61,37,190,194)},
    '先看红色肢段是否伸到头侧，再看背面双手是否都在肩下。单独记录背面眼斑。',
    ('一臂举起','一臂举起','举起，后脑无眼'),
    '三次 A 都在 V1 出现头侧红臂和黄球，V5 却有两只低垂的手。F 的举臂线索在三个角度得到保留，种子 123 的后脑仍出现眼睛。',
    [
        (('头侧黄球和红臂','脸旁红段，另见垂手','双手下垂'), '姿态线索冲突',
         ('举起','举起','举起，后脑无眼'), '举臂线索相符', 'V2 脸旁黄块与头粘连，不据此推定手臂数。'),
        (('头侧黄球和红臂','双手下垂','双手下垂'), '姿态线索冲突',
         ('举起','举起','举起，后脑有眼'), '举臂相符，外观错误', '正背面都有眼斑，姿态改善不等于身份恢复。'),
        (('头侧黄球和红臂','双手下垂','双手下垂'), '姿态线索冲突',
         ('举起','举起','举起，后脑无眼'), '举臂线索相符', 'V1 黄球靠近脸部，沿红色肢段定位。V5 两只垂手均可见。'),
    ])
register('X214','玩具马  /  后腿的伸展方向',
    {1:(57,79,186,208),2:(26,79,186,208),5:(115,79,186,208)},
    '沿臀部向下找后蹄。看是否明显伸至腹下，侧面重叠时不数腿，也不把单腿轮廓直接判为缺腿。',
    ('向下伸展','向下伸展','向下伸展'),
    '种子 123 和 2026 中，A 的后腿在斜后方伸向下方，在侧面只剩短突起或斜向尾部。F 的三处轮廓都向下。种子 42 的 A 已能看到向下的后蹄。',
    [
        (('向下伸展','向下伸展','可见屈腿和蹄端'), '无明确冲突',
         ('向下伸展','向下伸展','向下伸展'), '方向相符', 'V5 似有屈腿，观察角度也会改变投影长度。'),
        (('向下伸展','腹下短突起','腹下短突起'), '伸展方向冲突',
         ('向下伸展','向下伸展','向下伸展'), '方向相符', '两侧均未保留斜后方所见的长腿，不推断具体腿数。'),
        (('向下伸展','斜向尾部','腹下无长后腿'), '伸展方向冲突',
         ('向下伸展','向下伸展','向下伸展'), '方向相符', 'V2 后腿与尾巴靠近，结合另一侧 V5 审看。'),
    ])
register('X106','球头立柱  /  从不同方向数可见球头',
    {1:(47,41,230,145),2:(47,41,230,145),5:(47,41,230,145)},
    '按顶端轮廓数可辨球头。连成一片时标为不确定。跳过沿柱列方向观察、球头正常重叠的 V3 和 V6。',
    ('6 个','6 个','6 个'),
    '种子 2026 的 6、5、6 变为 6、6、6。种子 42 和 123 的 A 在 V5 多出一个球头，F 在这个角度仍有重复或粘连。',
    [
        (('6 个','6 个','7 个'), '可见数冲突',
         ('局部粘连，数目不定','6 个','7 个'), '仍有可见数冲突', 'F 的 V1 左起第二个球头附近有多余红色轮廓，V2 和 V5 仍有差异。'),
        (('6 个','6 个','7 个'), '可见数冲突',
         ('6 个','6 个','疑似 7 个，粘连'), '不确定', 'F 的 V5 顶端相连，不能判定为已统一。'),
        (('6 个','5 个','6 个'), '可见数冲突',
         ('6 个','6 个','6 个'), '三个角度读数相符', '只说明三个角度可辨的球头数相同，柱身仍有粘连。'),
    ])
register('N24','五齿工具  /  齿数和齿间连接',
    {2:(71,38,190,138),5:(71,38,190,138)},
    '分别看齿尖数量和齿顶有无横杆。齿间若呈整片实板，就不再把表面凸起当成独立的齿。',
    ('5 齿，尖端分离','5 齿，尖端分离'),
    '种子 42 的 F 在两侧均可见五根竖条，但齿顶多出横杆。另两次 F 都填实了部分齿间空隙。共同画错与视图间矛盾应分开报告。',
    [
        (('4 齿','5 齿'), '可见数冲突',
         ('5 根竖条，顶端相连','5 根竖条，顶端相连'), '数目相符，共同画错', '顶端横杆与底部固定杆并存，不能称为完整修复。'),
        (('5 齿','5 齿'), '读数相符',
         ('部分填实，顶端相连','大部填实，顶端相连'), '共同填实，数目不定', 'A 的两角度原本已经相符，F 引入多余连接。'),
        (('4 齿','可辨 6 个齿尖'), '可见数冲突',
         ('齿间成板','齿间成板'), '共同填实，数目不定', 'A 的 V5 相邻齿部分粘连。F 的表面凸条不代表独立齿。'),
    ])
register('N04','五柱长椅  /  靠背能否看到背景',
    {4:(27,22,270,173),5:(13,35,290,173)},
    '只有看到背景或座面穿过靠背才算开口。深绿色阴影不算开口。斜视可能使相邻柱身相互遮挡。',
    ('可见多个开口','可见多个开口'),
    '种子 42 的 A 在 V4 有开口、V5 近实板，F 在 V5 出现局部开口。V4 的斜视仍难排除遮挡。其余种子也未提供稳定修复的证据。',
    [
        (('可见窄缝','接近实板'), '疑似开口冲突',
         ('开口难辨','部分开口'), '局部改善，仍不确定', 'A 的 V4 可见背景，V5 未见对应开口。F 的 V4 不能判为完全恢复。'),
        (('开口难辨','可见开口'), '不确定',
         ('开口难辨','可见开口'), '不确定', 'V4 为斜视，柱面遮挡和细缝消失难区分。'),
        (('开口难辨','可见开口'), '不确定',
         ('开口难辨','可见开口'), '不确定', '柱面阴影不能当成贯通开口，不由粗细变化认定冲突。'),
    ])
register('H14','伸手玩偶  /  手与肩的连续性',
    {2:(151,55,135,135),4:(25,55,135,135)},
    '看黄手与绿色躯干之间能否沿红色手臂连续追踪。两处同样断开属于共同画错。',
    ('手臂连续','手臂连续'),
    '种子 42 的 A 在两侧都断臂，F 在两侧都恢复连接。另两个种子的 A 已连续。这一例子支持局部结构保真度改善。',
    [
        (('断开','断开'), '共同断开',
         ('连续','连续'), '恢复连接', '同样的断口同时出现在两个角度，不属于两幅图相互矛盾。'),
        (('连续','连续'), '连接相符',
         ('连续','连续'), '连接相符', 'F 在 V4 后脑仍有深色斑点，本表只评价手臂。'),
        (('连续','连续'), '连接相符',
         ('连续','连续'), '连接相符', '手臂与身体相接，不等于手掌细节完全正确。'),
    ])
register('X211','红色飞机  /  机身朝向',
    {2:(10,50,300,202),5:(10,50,300,202)},
    '对照尾视和迎面视，观察机身中轴是否明显斜转。整机旋转与局部结构冲突分开记录。',
    ('近尾视','近迎面视'),
    '种子 2026 中 F 的朝向更接近目标机位。种子 42 和 123 的 A 已大致居中，翼面形状仍与真值有差别。朝向偏差本身不能证明跨视角矛盾。',
    [
        (('大致尾视','大致迎面视'), '朝向近似',
         ('大致尾视','大致迎面视'), '朝向近似', '两翼细节和位置不同，不据此推断跨视角冲突。'),
        (('尾部居中，双叉','机首居中，双叉'), '共同形态偏差',
         ('大致尾视','大致迎面视'), '朝向近似', 'A 两侧均出现向上分叉的翼面，可能同属一种错误构型。'),
        (('明显斜侧视','明显斜侧视'), '共同朝向偏差',
         ('大致尾视','大致迎面视'), '朝向较接近真值', '不能排除整体旋转，仅用于评估目标机位保持。'),
    ])


def render(oid, table, writer, lines):
    title, windows, rule, gt, summary, observations = SPECS[oid]
    n = len(windows)
    views = ' / '.join('V'+str(k) for k in windows)
    pairs = [ex.sources(f'{oid}-{s}', False, table) for s in SEEDS]
    assert len(set(t[2][-1] for t in pairs)) == 1
    assert len({ex.sha(ex.DATA/'compare'/f'{oid}-{s}'/'input.png') for s in SEEDS}) == 1
    width, height = 2120, 1652
    img = Image.new('RGB', (width,height), 'white')
    d = ImageDraw.Draw(img)
    def label(x,y,txt,size=29,colour=ex.INK,bold=False,anchor='mm',limit=9999):
        ex.txt(d,x,y,txt,size,colour,bold,anchor,limit)
    def place(row, texts, x0, y0, span, h, gt_row=False):
        stride = span // n
        for j,(vi,(x,y,w,l)) in enumerate(windows.items()):
            tile = row[vi-1].crop((x,y,x+w,y+l))
            scale = min((stride-8)/w, h/l)
            tile = tile.resize((round(w*scale),round(l*scale)), Image.Resampling.LANCZOS)
            px = x0+stride*j
            d.rectangle((px,y0,px+stride-9,y0+h-1), fill='#E9EFF1')
            img.paste(tile,(px+(stride-8-tile.width)//2,y0+(h-tile.height)//2))
            label(px+(stride-8)//2,y0+h+24, f'V{vi}   {texts[j]}', 26, ex.SLATE if gt_row else ex.INK, limit=stride-15)
    label(37,57, title,49,ex.INK,True,'lm')
    label(width-34,57, f'{oid}     /     同一区域，三个种子',35,ex.TEAL,True,'rm')
    label(37,124,rule,31,ex.SLATE,False,'lm',width-72)
    d.rounded_rectangle((26,175,2094,459),radius=12,fill='#F3F7F9')
    orig=pairs[0][0]
    thumb=orig.crop(orig.getbbox())
    thumb.thumbnail((206,189), Image.Resampling.LANCZOS)
    img.paste(thumb,(161-thumb.width//2,297-thumb.height//2),thumb)
    label(160,427,'输入原图',26,ex.SLATE)
    label(343,268,'同机位真值',32,ex.INK,True,'lm')
    label(343,324,'仅供对照',26,ex.SLATE,False,'lm')
    place(pairs[0][1][-1], gt, 595,193,1460,208,True)
    for i,(arm,bg,colour) in enumerate(zip(('A   无引导','F   固定深度引导'),ex.BGS,ex.COLOURS)):
        px=216+i*950
        d.rounded_rectangle((px,484,px+927,553),radius=8,fill=bg)
        label(px+464,519,arm,35,colour,True)
    label(117,519,'随机种子',30,ex.SLATE,True)
    filename=f'seeds-{oid}.png'
    lines.extend([f'## {oid}　{title}', '',rule, '',summary,'', f'![{oid} 三个种子对照](plates/{filename})', '',
                  f'下表按 {views} 的顺序记录。GT 为「{"、".join(gt)}」。', '',
                  '| 种子 | A 无引导 | F 固定深度 | 判读边界 |','| --- | --- | --- | --- |'])
    for i,(seed,obs,(_,rows,sums)) in enumerate(zip(SEEDS,observations,pairs)):
        av,aj,fv,fj,boundary=obs
        y0=573+i*335
        label(117,y0+130,str(seed),40,ex.INK,True)
        for j,(values,classification) in enumerate(((av,aj),(fv,fj))):
            place(rows[j],values,216+j*950,y0,936,267)
            kw={f'V{k}':v for k,v in zip(windows,values)}
            writer.writerow(dict(key=f'{oid}-{seed}',object_id=oid,topic=title,seed=seed,arm=ex.ARMS[j],views=views,
                                 **kw,judgment=classification,limits=boundary,
                                 rule=rule,GT=' / '.join(gt),roi_xywh=json.dumps(windows),source_sha256=sums[j],gt_sha256=sums[2]))
        lines.append(f'| {seed} | {" / ".join(av)}（{aj}） | {" / ".join(fv)}（{fj}） | {boundary} |')
        d.line((32,y0+322,width-32,y0+322),fill='#CFDCE5',width=2)
    label(width//2,1611,'同一机位固定取景窗口，三次均保留。文字为回顾性目视记录，仅针对画面中可见的局部。',28,ex.SLATE)
    info=PngImagePlugin.PngInfo()
    info.add_text('provenance',json.dumps(dict(oid=oid,rois=windows,seeds=SEEDS,arms=ex.ARMS,source_sha256=[t[2] for t in pairs])))
    img.save(ex.OUT/filename,pnginfo=info)
    lines.append('')


def main():
    ex.OUT.mkdir(exist_ok=True,parents=True)
    lines=['# 同一部件在不同视角和随机种子下是否保持一致','',
        '从已有 26 个物体中回顾性选取七个便于判读的案例。每个物体保留 42、123、2026 三个既有种子，逐一配对 A 无引导与 F 固定深度引导。共 21 对生成结果，同一物体的重复采样有相关性。','',
        '以下均为知道组别的目视判读，窗口和观察角度看过结果后才选定。每个机位对 A、F、GT 和三个种子使用完全相同的窗口并等比例显示。GT 仅供确认预期可见性与保真度。斜视、正常遮挡、重叠、粘连导致无法判断的区域保留不确定结论。','',
        '“冲突”表示同一结构在指定视角的可见线索有明显矛盾。“相符”仅覆盖列出的局部。不同视角共同画错同一部件、整体朝向偏差、背面纹理复制均另行说明。未对不可见结构作三维推断，也不据此估计总体成功率。','',
        '图中列出局部观察结果。逐组原图摘要、窗口与判读记录见 [parts84.csv](parts84.csv)，代表种子的完整六视角和重建对照见 [examples84.md](examples84.md)。','']
    table=ex.scores('rgb')
    with (ex.HERE/'parts84.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['key','object_id','topic','seed','arm','views','V1','V2','V3','V4','V5','V6',
                'judgment','limits','rule','GT','roi_xywh','source_sha256','gt_sha256'])
        writer.writeheader()
        for oid in SPECS:
            render(oid,table,writer,lines)
    (ex.HERE/'parts84.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Validated',len(SPECS)*len(SEEDS),'pairs across',len(SPECS),'objects')


if __name__=='__main__':
    main()
