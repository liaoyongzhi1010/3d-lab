"""Build the offline attention review. Run python3 -B inspect75/gallery75.py
after updating the images, decision.txt or result CSVs. Open index.html locally.
The gallery only indexes existing outputs and never assigns an experiment verdict.
"""
import csv
from html import escape
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
NAMES = {"H05":"举手玩偶", "H01":"正面挥手", "H19":"反向举臂玩偶",
         "X082":"六柱椅背", "N24":"五齿工具", "X162":"恐龙", "H14":"伸手玩偶",
         "H15":"侧面举臂", "N10":"五灯支架", "H04":"机器人", "H13":"举臂玩偶"}
ARMS = {"A":"无引导", "F":"固定深度", "C":"几何对应", "O":"共视约束"}
GROUPS = {"all":"全部物体", "toys":"玩偶", "other":"其他物体"}
LINKS = {"README.md":"实验说明", "protocol.md":"预定方案", "labels.md":"局部判读",
         "four-means.csv":"四组均值", "four-deltas.csv":"配对差值", "four.csv":"逐种子结果",
         "four-views.csv":"逐机位分数", "local.csv":"红框统计", "proof.csv":"干预前后注意力",
         "diagnostic75.csv":"注意力明细",
         "paired75.csv":"同物体配对", "trajectory.csv":"去噪轨迹", "coverage.csv":"干预覆盖", "profile75.csv":"层与步数",
         "per_layer75.csv":"逐层明细", "chair.csv":"椅背前后核对", "with-archived-F.csv":"历史 F 对照",
         "sensitivity.csv":"逐件排除复核"}


def rows(name):
    path = ROOT / (name + ".csv")
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def catalogue():
    scores = {(r["id"], r["seed"]): r for r in rows("four")}
    sets = {"rgb": [], "map": [], "time": []}
    for folder, key in [("comparisons","rgb"),("boards","map")]:
        for p in (ROOT/folder).glob("*.jpg"):
            tag = p.stem.split("-")
            oid = tag[0]
            name = oid + "　" + NAMES.get(oid, "")
            score = ""
            if key == "rgb" and len(tag) == 2:
                name += "　种子 " + tag[1]
                r = scores.get((oid, tag[1]))
                if r:
                    score = "MEt3R / LPIPS　" + "　·　".join(
                        f"{a}　{float(r[a + '_met3r']):.5f} / {float(r[a + '_lpips']):.5f}" for a in ARMS)
            elif key == "map" and len(tag) == 4:
                name += f"　{tag[1].upper()}　种子 {tag[2]} 和 {tag[3]}"
            else:
                name = p.stem
            sets[key].append(dict(path=p.relative_to(ROOT).as_posix(), name=name, score=score))
    order = {oid:i for i,oid in enumerate(NAMES)}
    def rank(item):
        stem = Path(item["path"]).stem
        oid, _, rest = stem.partition("-")
        return order.get(oid,99), {"123":0,"42":1,"2026":2}.get(rest,3),stem
    for pictures in sets.values():
        pictures.sort(key=rank)
    if (ROOT/"trajectory.png").is_file():
        sets["time"].append(dict(path="trajectory.png", name="不同去噪步的局部注意力", score=""))
    if (ROOT/"coverage.png").is_file():
        sets["coverage"] = [dict(path="coverage.png",name="六件物体的红框查询点",score="")]
    if (ROOT/"effect.png").is_file():
        sets["effect"] = [dict(path="effect.png",name="同一次去噪中眼部注意力的变化",score="")]
    for file,label in [("toys.jpg","玩偶　·　同机位三种子"),("parts.jpg","其他类别　·　同机位三种子"),
                       ("chair.png","椅背　·　前后机位三种子")]:
        if (ROOT/file).is_file():
            sets.setdefault("parts",[]).append(dict(path=file,name=label,score=""))
    return sets


def table(headers, records):
    if not records:
        return ""
    cols = "".join(f"<th scope='col'>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>" for cells in records)
    return f"<div class='scroll'><table><thead><tr>{cols}</tr></thead><tbody>{body}</tbody></table></div>"


def delta(r, metric):
    n = float(r[metric + "_delta"])
    low, high = r.get(metric + "_low"), r.get(metric + "_high")
    interval = f"[{float(low):+.5f}, {float(high):+.5f}]" if low and high else "区间暂缺"
    return f"<b>{n:+.5f}</b><small>{interval}</small>"


def panels():
    means, changes = rows("four-means"), rows("four-deltas")
    buttons, blocks = [], []
    for group, title in GROUPS.items():
        m = [r for r in means if r["group"] == group and r["arm"] in ARMS]
        c = [r for r in changes if r["group"] == group and r["ref"]+r["variant"] in ("FO","CO")]
        if not m and not c:
            continue
        first = not blocks
        size = (m or c)[0]
        buttons.append(f'<button data-group="{group}" aria-pressed="{str(first).lower()}">{title}</button>')
        body = [f'<p>{int(size["objects"])} 件物体　·　{int(size["pairs"])} 个同种子配对</p>']
        body.append(table(["方法","MEt3R ↓","LPIPS ↓","重叠率","轮廓 IoU"],[
            [r["arm"]+"　"+ARMS[r["arm"]], f"{float(r['met3r']):.5f}", f"{float(r['lpips']):.5f}",
             f"{float(r['overlap']):.2%}", f"{float(r['iou']):.4f}"] for r in m]))
        if c:
            body.append("<h3>配对差值与 95% 区间</h3>")
            body.append(table(["比较","Δ MEt3R","Δ LPIPS","两项均降低","像素相同","三个种子均改善"],[
                [r["ref"]+" → O", delta(r,"met3r"), delta(r,"lpips"),
                 f"{int(r['pair_wins'])} / {int(r['pairs'])}", str(int(r["pixel_ties"])),
                 f"{int(r['all_seeds_win'])} / {int(r['three_seed_objects'])}" if int(r["three_seed_objects"]) else "—"]
                for r in c]))
        blocks.append(f'<div id="stat-{group}"' + ("" if first else " hidden") + '>' + ''.join(body) + '</div>')
    if not blocks:
        return '<p class="note">四组评分尚未汇总，当前仅浏览已回传的图像。</p>'
    return ('<div class="buttons">' + ''.join(buttons) + '</div>' + ''.join(blocks)
            + '<p class="note">只计入已取得四组评分的配对。先在物体内平均，再对物体等权。'
              '差值为 O 减去前一组，负值表示误差降低。区间按物体重采样。'
              '最后一列只统计三个种子均已评分的物体，并要求每次两项都改善。</p>')


def linkbar():
    options = dict(LINKS)
    for p in sorted(ROOT.glob("*.csv")):
        options.setdefault(p.name, p.name)
    return ''.join(f'<a href="{escape(k)}">{escape(v)}</a>' for k,v in options.items() if (ROOT/k).is_file())


def build():
    sets = catalogue()
    note = ROOT / "decision.txt"
    verdict = note.read_text(encoding="utf-8-sig").strip() if note.is_file() else ""
    summary = escape(verdict or "实验尚未完成。下方展示当前已回传的图像和评分，结论待复核。")
    summary = "<br>".join(summary.splitlines())
    buttons = []
    for key, label in [("rgb","四组对照"), ("parts","三种子局部放大"), ("map","注意力热图"),
                       ("time","去噪轨迹"), ("coverage","干预范围"), ("effect","干预前后")]:
        if key not in sets:
            continue
        count = len(sets[key])
        value = f" {count} / 18" if key == "rgb" else (f" {count}" if key in ("map","parts") else "")
        buttons.append(f'<button data-set="{key}"' + ("" if count else " disabled") + f'>{label}{value}</button>')
    fields = dict(summary=summary,buttons="".join(buttons),panels=panels(),links=linkbar(),
                  data=json.dumps(sets, ensure_ascii=False).replace("<",r"\u003c"),
                  readme='<a href="README.md">实验说明</a>' if (ROOT/"README.md").is_file() else "")
    html = re.sub(r"@@([a-z]+)@@",lambda m: fields[m.group(1)], TEMPLATE)
    (ROOT/"index.html").write_text(html, encoding="utf-8")
    print("Images:", {k:len(v) for k,v in sets.items()}, "scored:",len(rows("four")), "decision:",bool(verdict))


TEMPLATE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · 跨视图注意力实验</title>
<style>
*{box-sizing:border-box}body{background:#f2f6f8;color:#163047;margin:0;font:16px/1.65 -apple-system,system-ui,sans-serif}
main{max-width:1420px;margin:0 auto;padding:28px clamp(12px,3.2vw,44px)}
nav,.bar,.buttons,.controls,footer{display:flex;gap:9px 16px;align-items:center;flex-wrap:wrap}
.bar{justify-content:space-between}.buttons,.controls{gap:8px}nav,footer{font-size:15px}
a{color:#125d99;text-underline-offset:4px}.brand{color:#167369;font-weight:600;letter-spacing:1px;font-size:14px}
h1,h2,h3{line-height:1.4;margin:8px 0 10px}h1{font-size:clamp(24px,3vw,36px)}h2{font-size:22px}h3{font-size:18px;margin-top:20px}
p{margin:10px 0}.summary{max-width:78em}.note,small,#count{color:#4e6578;font-size:14px}
section{background:white;border:1px solid #d6e0e7;border-radius:12px;margin-top:20px;padding:clamp(12px,2vw,23px)}
button,select{font:inherit;font-size:15px;border-radius:7px;background:#fff;color:#15364f;border:1px solid #bacbd6;min-height:38px;padding:5px 12px;cursor:pointer}
button:disabled{opacity:.55;cursor:default}button[aria-pressed=true]{background:#124861;color:white;border-color:#124861}
button:not(:disabled):hover,select:hover{border-color:#167369}
*:focus-visible{outline:3px solid #1e80be;outline-offset:2px}select{max-width:100%;min-width:0}
#count,#scores,table{font-variant-numeric:tabular-nums}#count{margin:0 6px}
.controls{border-top:1px solid #dce5eb;margin:12px 0;padding-top:14px}#open{margin-left:6px}
#scores{font-size:14px;margin:6px 0;color:#125952}#frame{overflow:auto;border-top:1px solid #e5ecef}
#frame img{display:block;max-width:100%;height:auto;margin:auto}#frame.full{max-height:81vh}#frame.full img{max-width:none}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:15px;white-space:nowrap;text-align:right}
th{background:#edf4f7;font-weight:500}td,th{padding:9px 12px;border-bottom:1px solid #dbe5eb}td:first-child,th:first-child{text-align:left;font-weight:600}
small{display:block;font-size:13px}footer{padding:7px 0}#files{margin-bottom:12px}
@media(max-width:640px){.controls select{width:100%}button,select{min-height:44px;padding:6px 9px}#open{margin-left:0}.buttons{flex-wrap:wrap}#count{margin:0}.note{font-size:13px}}
</style></head><body><main>
<div class="bar"><span class="brand">第三章　/　Zero123++ v1.1　·　A6000</span>
<nav><a href="#viewer">看原图</a><a href="#results">配对指标</a><a href="#files">实验数据</a>@@readme@@</nav></div>
<h1>跨视图注意力与局部结构冲突</h1>
<p class="summary">@@summary@@</p>
<section id="viewer"><div class="bar"><div class="buttons" role="group" aria-label="图像类别">@@buttons@@</div><span id="count"></span></div>
<div class="controls" id="controls"><select id="choice" aria-label="物体、机位和种子"></select>
<button id="prev">上一组</button><button id="next">下一组</button><button id="zoom" aria-pressed="false">原尺寸</button>
<a id="open" target="_blank" rel="noopener">打开原图 ↗</a></div>
<p id="caption" class="note"></p><div id="scores" aria-live="polite"></div>
<div id="frame"><img id="plot" alt="实验对照图"></div>
<noscript>切换图像需允许本地 JavaScript 运行。</noscript>
</section>
<section id="results"><h2>同一输入、同一种子的配对结果</h2>@@panels@@</section>
<section id="files"><h2>实验记录</h2><footer>@@links@@</footer>
<p class="note">打开本地 index.html 即可浏览。选择图像类别和物体，或用左右方向键切换。移动图册时请保留同目录下的图片与数据文件。</p></section>
</main>
<script>
(()=>{
const sets=@@data@@, get=id=>document.getElementById(id);
const labels={rgb:'A 无引导　·　F 固定深度　·　C 几何对应，未检查遮挡　·　O 共视约束　·　GT 仅供核对。红框标出同一局部区域。',
parts:'同一物体、同一机位的三个种子。局部放大用于核对变化，遮挡与部件朝向请结合完整六视图判断。',
map:'红框为固定引导 F 的查询区域。带青框的样例另标出参考图的眼部。每张图内两个种子共用色阶。注意力分布不能单独证明因果。',
coverage:'青色实点表示 O 直接干预的查询位置。分母含框内的背景点，不能据此判断修复成功率。',
effect:'三组重放。右图比较同一去噪轨迹、同一层调节前后的注意力，左图对照不同方法的最终结果。',
time:'按去噪步查看局部注意力。分组依据来自历史固定引导结果。'};
const tabs=[...document.querySelectorAll('[data-set]')], groups=[...document.querySelectorAll('[data-group]')];
const pos=Object.fromEntries(Object.keys(sets).map(key=>[key,0]));let mode;
function zoom(flag){
 get('frame').classList.toggle('full',flag);get('zoom').setAttribute('aria-pressed',String(flag));
 get('zoom').textContent=flag?'适应宽度':'原尺寸';
}
function show(index){
 const list=sets[mode], n=list.length;pos[mode]=(index+n)%n;const row=list[pos[mode]];
 get('choice').value=String(pos[mode]);get('count').textContent=(pos[mode]+1)+' / '+n;
 get('plot').src=row.path;get('plot').alt=row.name;get('open').href=row.path;
 get('scores').textContent=row.score;get('frame').scrollTo(0,0);
}
function choose(key){
 if(!key){get('controls').style.display='none';get('frame').hidden=true;get('caption').textContent='图像待回传。';return}
 mode=key;const list=sets[key];tabs.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.set===mode)));
 get('choice').replaceChildren();list.forEach((r,i)=>get('choice').add(new Option(r.name,String(i))));
 for(const id of ['prev','next','choice'])get(id).disabled=list.length<2;
 get('caption').textContent=labels[mode];zoom(false);show(pos[mode]);
}
tabs.forEach(b=>b.onclick=()=>choose(b.dataset.set));
groups.forEach(b=>b.onclick=()=>groups.forEach(t=>{
 const active=t===b;t.setAttribute('aria-pressed',String(active));get('stat-'+t.dataset.group).hidden=!active;
}));
get('choice').onchange=()=>show(Number(get('choice').value));
get('prev').onclick=()=>show(pos[mode]-1);get('next').onclick=()=>show(pos[mode]+1);
get('zoom').onclick=()=>zoom(!get('frame').classList.contains('full'));
document.addEventListener('keydown',e=>{
 if(!mode||e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==='SELECT'||get('frame').classList.contains('full'))return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();show(pos[mode]+(e.key==='ArrowLeft'?-1:1))}
});
choose(Object.keys(sets).find(k=>sets[k].length))
})();
</script></body></html>"""

if __name__ == "__main__":
    build()
