"""Combine two fixed six-scene developer cohorts, using only the standard library.

python3 choice_twelve.py OUT --first FIRST_TABLES --extra EXTRA_TABLES
python3 choice_twelve.py OUT   # if OUT/first and OUT/extra are already populated
"""
import argparse
import csv
import json
import math
from itertools import permutations
from pathlib import Path
from shutil import copyfile
from statistics import fmean


TITLES = {"flash": "Flash3D", "view": "ViewCrafter 1024", "genrec": "GenRec", "gen3c": "GEN3C"}
COHORTS = {
    "first": {"102": "白色楼梯", "123": "厨房与楼梯", "038": "红木厨房",
              "030": "木质旋梯", "078": "储物间", "013": "厨房与侧窗"},
    "extra": {"032": "铁艺旋梯", "211": "近景木扶手", "225": "楼梯平台",
              "069": "白色岛台", "129": "开放式吧台", "224": "客厅陈列柜"},
}
REGIONS = ("all", "visible", "edge", "new")
METRICS = {"psnr": 1, "ssim": 1, "lpips": -1}
CONTOURS = ("recall", "precision", "recall4", "recall8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def load(folder, group):
    rows = read_csv(folder / "scenes.csv")
    methods = list(dict.fromkeys(r["method"] for r in rows))
    if (len(methods) not in (3, 4) or not set(methods) <= TITLES.keys()
            or "flash" not in methods):
        raise ValueError(f"{group}: unexpected methods {methods}")
    names = COHORTS[group]
    index = {(r["name"], r["method"], r["region"]): r for r in rows}
    expected = {(n, m, z) for n in names for m in methods for z in REGIONS}
    if len(index) != len(rows) or index.keys() != expected:
        raise ValueError(f"{group}: incomplete or duplicated scene, method or region")
    manifest = folder / "manifest.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if (meta["methods"] != methods or meta["common_xyxy"] != [0, 5, 512, 315]
                or {x["name"]: x["scene"] for x in meta["scenes"]} !=
                {n: index[n, "flash", "all"]["scene"] for n in names}):
            raise ValueError(f"{group}: incompatible source manifest")
    for n in names:
        src = index[n, "flash", "all"].copy()
        counts = {z: int(index[n, "flash", z]["pixels"]) for z in REGIONS}
        if (counts["all"] != 512 * 310 or min(counts.values()) <= 0
                or sum(counts[z] for z in REGIONS[1:]) != counts["all"]):
            raise ValueError(f"{n}: invalid region sizes")
        for m in methods:
            for z in REGIONS:
                r = index[n, m, z]
                if (not r["scene"] or r["scene"] != src["scene"] or r["angle"] != src["angle"]
                        or int(r["pixels"]) != counts[z] or not 19.49 <= float(r["angle"]) <= 20.51):
                    raise ValueError(f"{n}: inconsistent scene, angle or masks")
                for field in (*METRICS, *CONTOURS):
                    if field in CONTOURS and r[field] == "":
                        continue
                    r[field] = float(r[field])
                    if not math.isfinite(r[field]) or (field in CONTOURS and not 0 <= r[field] <= 1):
                        raise ValueError(f"{n} {m} {z}: invalid {field}")
                r["angle"] = float(src["angle"])
                r["pixels"] = counts[z]
    return methods, [dict(group=group, **index[n, m, z]) for n in names for m in methods for z in REGIONS]


def summarize(rows, methods):
    """Equal weight per scene. Pair on the same camera before averaging differences."""
    averages, pairs = [], []
    for group in ("all", *COHORTS):
        for region in REGIONS:
            by_method = {m: {r["name"]: r for r in rows if r["method"] == m and r["region"] == region
                             and group in ("all", r["group"])} for m in methods}
            for method, records in by_method.items():
                row = dict(group=group, method=method, region=region, scenes=len(records))
                for f in (*METRICS, *CONTOURS):
                    values = [r[f] for r in records.values() if r[f] != ""]
                    row[f] = fmean(values) if values else ""
                    if f in CONTOURS:
                        row["n_" + f] = len(values)
                averages.append(row)
            for method, reference in permutations(methods, 2):
                left, right = by_method[method], by_method[reference]
                row = dict(group=group, method=method, reference=reference, region=region, scenes=len(left))
                deltas = []
                for f, direction in METRICS.items():
                    values = [direction * (left[n][f] - right[n][f]) for n in left]
                    row["gain_" + f] = fmean(values)
                    row["wins_" + f] = sum(v > 0 for v in values)
                    row["ties_" + f] = values.count(0)
                    row["losses_" + f] = sum(v < 0 for v in values)
                    deltas.append(values)
                row["wins_all"] = sum(min(v) > 0 for v in zip(*deltas))
                row["losses_all"] = sum(max(v) < 0 for v in zip(*deltas))
                row["ties_all"] = sum(all(x == 0 for x in v) for v in zip(*deltas))
                row["mixed"] = len(left) - row["wins_all"] - row["losses_all"] - row["ties_all"]
                pairs.append(row)
    return averages, pairs


def build(out, first=None, extra=None):
    folders = {"first": first or out / "first", "extra": extra or out / "extra"}
    methods, rows = load(folders["first"], "first")
    others, more = load(folders["extra"], "extra")
    if methods != others:
        raise ValueError("The two cohorts must have the same methods and panel column order")
    rows.extend(more)
    if len({r["scene"] for r in rows}) != 12:
        raise ValueError("Duplicate scene IDs across the two cohorts")
    means, pairs = summarize(rows, methods)
    viewers = []
    for group, folder in folders.items():
        files = [f"{n}.jpg" for n in COHORTS[group]]
        files += [p.name for p in folder.glob("*.csv")]
        for name in ("manifest.json", "compare.html"):
            if (folder / name).is_file():
                files.append(name)
        if "compare.html" in files:
            viewers.append(group)
        dest = out / group
        if folder.resolve() != dest.resolve():
            if dest.exists() and any(dest.iterdir()):
                raise FileExistsError(f"Use a fresh output directory to avoid mixing reports: {dest}")
            dest.mkdir(parents=True, exist_ok=True)
            for name in files:
                copyfile(folder / name, dest / name)
        for name in files:
            if not (dest / name).stat().st_size:
                raise ValueError(f"Empty report asset: {dest / name}")
    write_csv(out / "scenes.csv", rows)
    write_csv(out / "means.csv", [r for r in means if r["group"] == "all"])
    write_csv(out / "groups.csv", [r for r in means if r["group"] != "all"])
    write_csv(out / "paired.csv", pairs)
    data = dict(methods=methods, titles=TITLES, names={**COHORTS["first"], **COHORTS["extra"]},
                scenes=rows, means=means, pairs=pairs, viewers=viewers)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (out / "index.html").write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    print(out / "index.html", "12 scenes", ", ".join(methods))


HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第四章 · 20° 新视角的生成质量</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1440px;background:#f3f6f7;color:#17354a;padding:26px;
font:15px/1.65 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(25px,3vw,36px);line-height:1.25;margin:8px 0}h2{font-size:18px;margin:0}p{margin:5px 0;color:#50697a}
small,a,b{color:#08675b}a{text-underline-offset:4px}small{letter-spacing:.1em;font-weight:700}
nav,header,.tools,footer{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header,footer{justify-content:space-between}
nav{margin:20px 0 12px}button,select{font:inherit;padding:6px 12px;border:1px solid #c3d1d9;border-radius:7px;background:white;color:inherit;cursor:pointer}
button[aria-pressed=true]{background:#163c50;color:white;border-color:#163c50}button:disabled{opacity:.55;cursor:default}
section,article{background:#fff;border:1px solid #d9e3e8;border-radius:12px;padding:15px;min-width:0}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.scroll{overflow:auto}
table{width:100%;white-space:nowrap;border-collapse:collapse;text-align:right;font-size:14px}th,td{padding:7px 6px;border-bottom:1px solid #ebeff1}
td:first-child,th:first-child{text-align:left}th{font-weight:500;color:#50697a}td.best{background:#e6f5f0;color:#05634f;font-weight:700}
section header{min-height:40px}section p,article p,details{font-size:13px}details{cursor:pointer;margin:12px 0 25px}
#photos{margin-top:12px;align-items:start}#photos.large{grid-template-columns:1fr}article img{display:block;width:100%;margin:8px 0;cursor:zoom-in}
article:has(input:checked){border-color:#087464}input{accent-color:#087464}article label{cursor:pointer;font-weight:650}footer{margin:24px 0}
@media(max-width:1000px){.grid{grid-template-columns:1fr}body{padding:12px}article,section{padding:10px}}
</style></head><body>
<small>第四章　 /　生成监督核验　 /　开发样本</small>
<h1>转过 20°，哪些结构补回来了？</h1>
<p>单张实拍输入，比较 Flash3D 粗渲染与生成模型的同机位末帧。目标实拍只用于离线评估。此处尚未优化三维高斯。</p>
<nav id="groups" aria-label="开发样本">
<button data-group="all">全部 12 景</button><button data-group="first">原组 6 景</button><button data-group="extra">新增 6 景</button>
<select id="region" aria-label="计分区域"><option value="new">新显露内部</option><option value="visible">首帧可见内部</option>
<option value="edge">边界</option><option value="all">共同视野全图</option></select></nav>
<div class="grid">
<section><header><h2 id="scope"></h2><a href="means.csv">十二景均值</a></header>
<div class="scroll" id="means"></div><p>每个场景等权，绿色标出最优均值。PSNR 和 SSIM 越高越好，LPIPS 越低越好。</p></section>
<section><header><h2>逐景配对</h2><label>参照 <select id="ref"></select></label></header>
<div class="scroll" id="pairs"></div>
<p>每项依次显示胜 / 平 / 负的场景数。三项全胜要求同一场景三项均严格优于参照。CSV 中正增益表示改善。</p></section>
</div>
<details><summary>如何划分区域和统计轮廓？</summary>
<p>两个开发组采用相同的 512 × 310 共同视野，取 512 × 320 网格中从零计数的第 5 至 314 行。依据首帧前表面深度重投影和 z-buffer，
先单列深度边界，再将其余像素按首帧是否覆盖分为可见内部和新显露内部。所有方法共用这一分区。几何误差可能影响分区。</p><p>原组红框参考过包含实拍的旧对照。新增组红框只看首帧和粗渲染选定。红框仅用来放大局部，不决定统计区域。两组均为开发样本。</p>
<p>各区域按全部像素汇总，红框只用于局部观察。SSIM 和 LPIPS 的响应可能受相邻区域影响。新显露区的缺失轮廓召回率衡量实拍中
距 Flash3D 轮廓超过 2 像素的边缘，有多少能在新增轮廓的 2 像素内找到明暗方向差不超过 30° 的对应。无缺失轮廓的场景不计该项。</p>
</details>
<header><h2 id="count"></h2><div class="tools">
<button id="picked" aria-pressed="false">只看勾选</button><button id="size" aria-pressed="false">单列大图</button>
<span id="links"></span></div></header>
<p>点图打开原尺寸红框对照。勾选可将多个场景放在一起查看，汇总指标始终覆盖所选开发组的全部场景。</p>
<div class="grid" id="photos"></div>
<footer><span>开发集生成质量诊断　·　未经独立测试集验证</span>
<div class="tools"><a href="scenes.csv">逐景明细</a><a href="groups.csv">分组均值</a><a href="paired.csv">配对增益与胜负</a><a href="#">回到顶部 ↑</a></div></footer>
<script>
const data=__DATA__, el=id=>document.getElementById(id), title=m=>data.titles[m];
let group='all', only=false;
const selected=new Set(), labels={first:'原组',extra:'新增组'};
for(const m of data.methods) el('ref').add(new Option(title(m),m));
el('ref').value='flash';
el('links').innerHTML=data.viewers.map(g=>'<a href="'+g+'/compare.html">'+labels[g]+'滑动对照</a>').join('　');
function table(head,body){
 return '<table><thead><tr>'+head.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+body+'</tbody></table>';
}
function scores(rows,novel){
 let fields=['psnr','ssim','lpips'],head=['方法','PSNR ↑','SSIM ↑','LPIPS ↓'];
 if(novel){fields.push('recall');head.push('轮廓召回 ↑')}
 return table(head,rows.map(r=>{
   let body=fields.map(f=>{
     if(r[f]===''||(f==='recall'&&r.method==='flash'))return '<td>—</td>';
     let values=rows.filter(k=>k[f]!==''&&(f!=='recall'||k.method!=='flash')).map(k=>k[f]);
     let best=(f==='lpips'?Math.min:Math.max)(...values);
     let v=f==='recall'?(100*r[f]).toFixed(1)+'%':r[f].toFixed(f==='psnr'?2:4);
     return '<td class="'+(r[f]===best?'best':'')+'">'+v+'</td>';
   }).join('');
   return '<tr><td>'+title(r.method)+'</td>'+body+'</tr>';
 }).join(''));
}
function gallery(){
 const region=el('region').value, rows=data.scenes.filter(r=>r.region===region&&(group==='all'||r.group===group));
 const cards=rows.filter(r=>r.method==='flash'&&(!only||selected.has(r.name)));
 el('count').textContent='红框对照 · '+cards.length+' 景';
 el('picked').textContent='只看勾选 ('+selected.size+')';
 el('picked').disabled=!only&&!selected.size;
 el('picked').setAttribute('aria-pressed',only);
 el('photos').innerHTML=cards.map(c=>{
   let n=c.name,url=c.group+'/'+n+'.jpg',desc=n+'　'+data.names[n]+'　'+c.angle.toFixed(2)+'°';
   return '<article><header><label><input type="checkbox" data-name="'+n+'" '+(selected.has(n)?'checked':'')+'> '+desc+'</label>'+
    '<small>'+labels[c.group]+'</small></header><a target="_blank" rel="noopener" href="'+url+'"><img loading="lazy" alt="'+desc+' 红框对比" src="'+url+'"></a>'+
    '<div class="scroll">'+scores(rows.filter(r=>r.name===n),region==='new')+'</div></article>';
 }).join('')||'<p>当前组没有勾选的场景。关闭“只看勾选”可恢复全部图片。</p>';
}
function refresh(){
 const reg=el('region'), ref=el('ref').value, chosen=r=>r.group===group&&r.region===reg.value;
 const means=data.means.filter(chosen), pairs=data.pairs.filter(r=>chosen(r)&&r.reference===ref);
 for(const b of el('groups').querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset.group===group);
 el('scope').textContent=reg.selectedOptions[0].text+' · '+means[0].scenes+' 景均值';
 el('means').innerHTML=scores(means,reg.value==='new');
 el('pairs').innerHTML=table(['方法','PSNR','SSIM','LPIPS','三项全胜'],pairs.map(r=>{
   const values=['psnr','ssim','lpips'].map(f=>'<td>'+[r['wins_'+f],r['ties_'+f],r['losses_'+f]].join(' / ')+'</td>').join('');
   return '<tr><td>'+title(r.method)+'</td>'+values+'<td>'+r.wins_all+' / '+r.scenes+'</td></tr>';
 }).join(''));
 gallery();
}
el('photos').onchange=e=>{
 let n=e.target.dataset.name;
 if(e.target.checked)selected.add(n);else selected.delete(n);
 if(only){only=selected.size>0;gallery()}
 else{el('picked').textContent='只看勾选 ('+selected.size+')';el('picked').disabled=!selected.size}
};
el('picked').onclick=()=>{only=!only;gallery()};
el('size').onclick=()=>el('size').setAttribute('aria-pressed',el('photos').classList.toggle('large'));
el('groups').onclick=e=>{if(e.target.dataset.group){group=e.target.dataset.group;only=false;refresh()}};
el('region').onchange=el('ref').onchange=refresh;
refresh();
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=Path)
    parser.add_argument("--extra", type=Path)
    args = parser.parse_args()
    build(args.out, args.first, args.extra)
