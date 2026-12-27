"""Offline results browser. Always expose all 26 rows regardless of figure selection."""
from pathlib import Path
import csv,html
def read(n):return list(csv.DictReader(open(n+'.csv')))
def figure(key,caption):
    p='figures/'+key+'.png'
    assert Path(p).exists()
    return f'<figure><a href="{p}"><img loading="lazy" src="{p}" alt="{caption}"></a><figcaption>{caption}　<a href="paper/{key}.svg">SVG</a></figcaption></figure>'
stuff=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>第三章 · 深度引导复核</title>
<style>
body{margin:0;color:#142f43;background:#f6f8fa;font:17px/1.65 system-ui,sans-serif}main{margin:auto;padding:26px 3vw 72px;max-width:1180px}header{padding:12px 0 24px}h1,h2{line-height:1.35}h1{font-size:clamp(25px,4vw,39px);margin:10px 0}h2{margin:42px 0 12px;font-size:24px}a{color:#006d74;text-underline-offset:3px}nav{display:flex;gap:12px 22px;flex-wrap:wrap;font-size:.93em}p{max-width:52em}figure,details,table{border:1px solid #dce4e9;background:white;border-radius:8px;margin:14px 0;padding:8px}img{max-width:100%;height:auto;display:block;margin:auto}figcaption{padding:10px 12px;font-size:16px}figure a img{cursor:zoom-in}summary{cursor:pointer;padding:5px 10px}th,td{padding:6px 12px;text-align:right;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}tr:last-child{background:#e1f4ef}table{width:100%;border-spacing:0;font-size:clamp(13px,2.3vw,17px)}.sl{overflow:auto}small{color:#436078}strong{color:#00675d}
</style><main><header><small>第三章　/　18　　RTX A6000　·　26 件物体　·　每件六视图</small>
<h1>固定引导何时会填错间隙？</h1>
<p>当无引导预览中可见的空隙被共享深度填满时，用另一视角复核，再减弱局部深度引导。<strong>个别结构有改善，整体优势仍不稳定。</strong></p>
<nav><a href="#fig">图例精选</a><a href="#repeat">重复采样</a><a href="#all">26 件逐个看</a><a href="README.md">实验分析</a><a href="REPRODUCE.md">复现步骤</a><a href="delta.csv">配对数据</a><a href="paired.csv">统计区间</a><a href="paper/">论文配图</a></nav></header>
<div class="sl"><table><tr><th>方法</th><th>MEt3R ↓</th><th>LPIPS ↓</th><th>IoU ↑</th></tr>''']
names={'A':'A　无引导','F':'F　固定深度','D':'D　原置信度加权','E':'E　单视角检测','K':'K　跨视角复核'}
for r in read('summary'):
    if r['group']=='all':
        stuff.append('<tr><td>'+names[r['arm']]+'</td>'+''.join('<td>%.5f</td>'%float(r[k]) for k in ['met3r','lpips','iou'])+'</tr>')
stuff.append('</table></div><p>与 F 相比，K 的 MEt3R 有 14 件改善、3 件持平、9 件变差。8 件的 MEt3R 与 LPIPS 同时下降。两项均值差的配对区间均跨零。</p><h2 id="fig">精选对照　·　种子 42</h2><p>点击图看原尺寸。各方法共用相同裁剪。数字是给定截面上的可见区段，红框只用于读图。</p>')
for key,msg in [('plate-tool','五齿工具。无引导在两视角中可辨认的齿数不同。固定引导补足五齿又连上横杆。复核后齿顶重新分离。'),('plate-table','玩具小桌。固定引导产生的短刺在复核后消失。此例说明共有伪影能减轻。'),('plate-chair','椅背。固定引导中能分辨的立柱为 6 和 7，复核后为 6 和 6。整组六视图的两项分数仍变差。')]:
    stuff.append(figure(key,msg))
stuff.append('<h2 id="repeat">重复采样与失败边界</h2>')
stuff.append(figure('plate-lamp','五灯支架，追加种子 123。V2 和 V5 均可辨出五个灯头。种子 42 和 2026 仍有粘连。'))
stuff.append('<p>追加种子的六视图　<a href="figures/rerun-N10.png">灯头</a>　<a href="figures/rerun-X082.png">椅背</a>　<a href="figures/rerun-N24.png">工具</a></p>')
stuff.append(figure('robust','同一组参数使用三种种子复核。横杆减弱与齿数正确要分开判断。'))
stuff.append(figure('focus','用相同位置对比两种检测方式。灯头在复核后仍有粘连。'))
stuff.append(figure('effects','按 K 相对 F 的 MEt3R 变化排序。完整结果含退步样例。'))
stuff.append('<h2 id="all">全部 26 件　·　展开六视图</h2><p>每页从上至下依次为 TGS 深度、无引导、固定引导、原置信度、单视角检测、跨视角复核、GT。差值为 K 减 F，两个负值表示两项均改善。</p>')
for r in read('delta'):
    i=r['id'];p=f'figures/all-{i}.png';assert Path(p).exists()
    stuff.append(f'<details><summary>{i}　{html.escape(r["object"])}　<small>Δ MEt3R {float(r["met3r_KF"]):+.5f}　Δ LPIPS {float(r["lpips_KF"]):+.5f}</small></summary><a href="{p}"><img loading="lazy" src="{p}" alt="{i} 全部视角"></a></details>')
stuff.append('</main></html>')
Path('index.html').write_text('\n'.join(stuff)+'\n')
