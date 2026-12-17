"""Build a self-contained, script-free viewer for the 12 selected paired cases."""
import argparse
import base64
from html import escape
from pathlib import Path
from statistics import mean

from audit import REPORT, SEEDS, keyed, read

GROUPS = [
    ('turtle', '龟车', 'evaluation', 'Melissa_Doug_Cart_Turtle_Block', '看俯视图中车身的宽度和四个车轮。'),
    ('fem', '包装盒', 'evaluation', 'FemDophilus', '比较方盒的厚度。换种子可以看到引导也会让误差扩大。'),
    ('taxi', '双车', 'vehicles', 'CITY_TAXI_POLICE_CAR', '观察两辆车的相对位置和朝向。网格仍会丢失车轮细节。'),
    ('school', '校车', 'vehicles', 'SCHOOL_BUS', '对比引擎盖前缘的凹陷、车头宽度和车轮。'),
]


def image(filename, alt):
    raw = (REPORT/'figures'/filename).read_bytes()
    kind = 'jpeg' if filename.endswith('.jpg') else 'png'
    assert raw.startswith(b'\xff\xd8') if kind=='jpeg' else raw.startswith(b'\x89PNG')
    data = base64.b64encode(raw).decode()
    return f'<img loading="lazy" alt="{escape(alt)}" src="data:image/{kind};base64,{data}">'


def headings(*labels):
    return '<div class="heads">'+''.join(f'<b>{x}</b>' for x in labels)+'</div>'


def display():
    css = """
    *{box-sizing:border-box}body{font:15px/1.55 system-ui,sans-serif;background:#eff2f6;color:#152638;margin:0}
    main{max-width:1020px;margin:0 auto;padding:24px 16px}header,footer{padding:0 6px}
    h1{font-size:clamp(22px,3vw,32px);margin:4px 0}p{margin:8px 0 15px;color:#435668}
    a{color:#076551}small{color:#526478}nav{display:flex;flex-wrap:wrap;gap:8px}
    nav a,label{border:1px solid #ced8df;border-radius:8px;padding:5px 14px;background:white;text-decoration:none}
    section{border-radius:16px;background:white;margin:18px 0;padding:18px;border:1px solid #dbe2e7}
    h2{margin:0;font-size:21px}aside{float:right;color:#006954;font-variant-numeric:tabular-nums}
    input{position:absolute;opacity:0}label,summary{cursor:pointer}label{display:inline-block;margin:0 4px 10px 0}
    input:checked+label{background:#114b47;color:white;border-color:#114b47}input:focus-visible+label{outline:3px solid #56add9}
    article{display:none}table{width:100%;text-align:center;font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse}
    th,td{padding:6px 0;border-bottom:1px solid #e9edf1}th{color:#4e6579;font-weight:500}
    .heads{display:flex;padding:9px 0;margin-top:12px;border-radius:6px;background:#edf2f6;color:#2b465e}
    .heads b{flex:1;text-align:center;font-weight:600}.heads b:last-child{color:#006954}
    img{display:block;width:100%;height:auto}summary{color:#11665c;padding:10px 0}
    details{border-top:1px solid #e9edf1}.source{display:grid;grid-template-columns:1fr 1fr;align-items:center}
    .source img{max-height:380px;object-fit:contain}footer{font-size:13px;color:#526478}
    @media(max-width:620px){section{padding:10px}main{padding:12px 6px}table,.heads{font-size:12px}
    aside{float:none}label{padding:5px 9px}}
    """
    panels = []
    for tag,title,fold,obj,hint in GROUPS:
        scores = keyed(read(REPORT/(fold+'.csv')),'object','arm','seed')
        arm_means = [mean(float(scores[obj,a,s]['fscore']) for s in SEEDS) for a in ('A','weak')]
        split = '独立评测' if fold=='evaluation' else '补充车辆'
        part = f'<section id="{tag}"><aside>平均 F 分数　{arm_means[0]:.3f} → {arm_means[1]:.3f}</aside>'
        part += f'<h2>{title}</h2><small>{split} · {obj}</small><p>{hint}</p>'
        articles = []
        for s in SEEDS:
            name = tag+s if s!='42' else ('turtleweak' if tag=='turtle' else tag)
            ident = f'{tag}-{s}'
            part += f'<input type="radio" id="{ident}" name="{tag}" {"checked" if s=="42" else ""}><label for="{ident}">种子 {s}</label>'
            css += f'#{ident}:checked ~ .case-{ident}{{display:block}}'
            cells = ''
            for arm,desc in [('A','无引导'),('weak','预测深度')]:
                row = scores[obj,arm,s]
                nums = ''.join(f'<td>{float(row[k]):.4f}</td>' for k in ('fscore','cd','iou','consistency'))
                cells += f'<tr><td>{desc}</td>{nums}</tr>'
            art = f'<article class="case-{ident}"><table><tr><th>条件</th><th>F ↑</th><th>CD ↓</th><th>真实 IoU ↑</th><th>一致性 ↑</th></tr>{cells}</table>'
            art += headings('真实网格','无引导','预测深度引导')+image(name+'.jpg',title+'俯视与斜视')
            art += '<details><summary>查看两组六视图</summary>'+headings('无引导','预测深度引导')
            art += image(name+'-views.jpg',title+'六视图')+'</details></article>'
            articles.append(art)
        part += ''.join(articles)+'<details><summary>查看单图输入与预测深度</summary><div class="source">'
        part += image(tag+'-input.png', title+'输入')+image(tag+'-depth.png',title+'预测深度')+'</div></details></section>'
        panels.append(part)
    nav = ''.join(f'<a href="#{t}">{n}</a>' for t,n,*_ in GROUPS)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>单图重建 · 预测深度对照</title><style>{css}</style><main><header>
<small>GSO　/　RTX A6000　/　4 个物体 × 3 个种子</small><h1>预测深度能恢复物体厚度吗？</h1>
<p>同一张图、同一个种子，比较无引导与预测深度引导（强度 0.25）。真实网格只作参照。切换种子核对稳定性，展开下方查看彩色视图。图例经过挑选，不能代替总体结果。</p>
<nav>{nav}</nav></header>{''.join(panels)}<footer>网格统一按评测规则对齐与归一化。F 的阈值为 0.02，CD 为未平方的双向平均距离。真实 IoU 比较生成与实际轮廓，一致性由其余五张轮廓预测留出视角。<br>
网格及输入由 <a href="https://huggingface.co/datasets/hugging-3d/gso-objects">Google Scanned Objects</a>（Google LLC，<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>）渲染并经模型重建。
<a href="https://github.com/liaoyongzhi1010/3d-lab/tree/codex/chapter3/experiments/reconstruction-1/results/pilot-v1">查看全量数据</a></footer></main></html>"""


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.parse_args().output.write_text(display(),encoding='utf-8')
