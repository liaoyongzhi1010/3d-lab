"""Build a portable, file://-compatible comparison viewer from complete A/F plates.

Run plate77.py first, then this file. CH3_PROJECT points to the parent of inspect69
if needed. Only materials within inspect77 are linked by the generated page.
"""
import csv
from html import escape
import json
import math
from pathlib import Path
import re

from plate77 import ANGLES, GEN, ROOT, name, read, rows


def data_file(filename):
    p=ROOT/filename
    if not p.is_file():
        return []
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def summary(row, scores, stages):
    score=scores.get((row["id"],row["seed"]),{})
    stage=stages.get((row["id"],row["seed"]),{})
    metrics=[]
    for key,label,n,source in [("met3r","MEt3R ↓",5,row), ("lpips","LPIPS ↓",5,row),
                                ("iou","生成轮廓 IoU ↑",4,stage), ("mask_iou","前景 IoU ↑",4,stage),
                                ("iou","轮廓 IoU ↑",4,score), ("lpips","LPIPS ↓",5,score),
                                ("psnr","PSNR ↑",2,score)]:
        if source is row:
            values=[source.get(key+"_"+a) for a in "AF"]
        else:
            values=[source.get(a+"_"+key) for a in "AF"]
        if any(x is None or not x.strip() for x in values):
            continue
        a,f=map(float,values)
        if all(map(math.isfinite,(a,f))):
            metrics.append(["生成" if source is row else ("分割" if source is stage else "重建"),label,
                            f"{a:.{n}f}", f"{f:.{n}f}", f"{f-a:+.{n}f}"])
    return metrics


def entries():
    scores={(x["id"],x["seed"]):x for x in data_file("novel-pairs.csv")}
    stages={(x["id"],x["seed"]):x for x in data_file("stage-pairs.csv")}
    plan=rows()
    order=read(ROOT/"plan.json") if (ROOT/"plan.json").exists() else list(plan.values())
    items=[]
    for task in order:
        oid, seed=task["id"],str(task["seed"])
        tag=oid+"-"+seed
        r=plan[tag]
        plate="plates/"+tag+".jpg"
        if not (ROOT/plate).is_file():
            continue
        links={}
        for key,label in [("field","新机位 RGB"), ("masks","生成图的 U²-Net 前景"),
                          ("alpha","新机位渲染透明度")]:
            strips=[{"path":f"fields/{tag}/{a}-{key}.png","label":f"{a}　{label}"} for a in "AF"]
            if not all((ROOT/s["path"]).is_file() for s in strips):
                continue
            if key in ("field","alpha"):
                gt=f"gt/{oid}/"+("novel.png" if key=="field" else "mask.png")
                if (ROOT/gt).is_file():
                    strips.append({"path":gt,"label":"GT　新机位"+("真实值" if key=="field" else "前景")})
            links[key]=strips
        detail=f"details/{tag}.png"
        items.append(dict(id=oid,seed=seed,name=name(r),plate=plate,images=links,
                          detail=detail if (ROOT/detail).is_file() else None,
                          scores=summary(r,scores,stages)))
    return items,len(plan)


def highlights(items):
    links=[]
    if (ROOT/"transfer/index.html").is_file():
        links.append('<a class="button transfer" href="transfer/index.html">新物体 · 原机位 →</a>')
    if (ROOT/"side/index.html").is_file():
        links.append('<a class="button transfer" href="side/index.html">新物体 · 转 90° →</a>')
    if (ROOT/"results.png").is_file():
        links.append('<a class="button transfer" href="results.png">各阶段结果 →</a>')
    examples=sorted((r for r in items if r["detail"]),key=lambda r:(r["id"],int(r["seed"])))
    if examples:
        links.append('<b>红框放大图</b>')
        for r in examples:
            title=escape(f'{r["name"]} · {r["seed"]}')
            links.append(f'<a href="{escape(r["detail"])}" target="_blank" rel="noopener">{title}</a>')
        if (ROOT/"details/notes.md").is_file():
            links.append('<a href="details/notes.md">图注与选框说明</a>')
    if not links:
        return ""
    return '<div class="bar highlights">'+"".join(links)+"</div>"


def resources():
    names={"README.md":"实验说明","protocol.md":"评估方案","plan.json":"运行计划",
           "novel-pairs.csv":"新机位逐组评分","novel-views.csv":"新机位逐视角评分",
           "novel-summary.csv":"新机位汇总","novel-objects.csv":"逐件结果",
           "stage-summary.csv":"生成与分割汇总","stage-objects.csv":"逐件生成结果",
           "stage-manifest.csv":"输入与重建摘要","stage-pairs.csv":"生成与分割配对",
           "stage-views.csv":"生成机位逐视角评分",
           "summary.csv":"指标汇总","pairs.csv":"逐组结果","objects.csv":"逐件数据",
           "decision.txt":"结论","sensitivity.csv":"输入角度对照","trace.csv":"生成与重建对照","reproduce.md":"复算说明","visibility.jpg":"输入遮挡对照图"}
    for p in sorted(ROOT.glob("*.csv")):
        names.setdefault(p.name,p.name)
    return "".join(f'<a href="{escape(p)}">{escape(label)}</a>'
                   for p,label in names.items() if (ROOT/p).is_file())


def main():
    items,total=entries()
    decision=ROOT/"decision.txt"
    note=decision.read_text(encoding="utf-8-sig").strip() if decision.exists() else ""
    fields=dict(rows=json.dumps(items,ensure_ascii=False).replace("<",r"\u003c"),
                count=len(items),total=total,objects=len({q["id"] for q in items}),
                links=resources(),highlights=highlights(items),new=json.dumps(ANGLES),old=json.dumps(GEN),
                note=("<p id='decision'>"+escape(note).replace("\n","<br>")+"</p>") if note else "")
    html=re.sub(r"@@(\w+)@@",lambda m:str(fields[m.group(1)]),TEMPLATE)
    tmp=ROOT/"index.tmp"
    tmp.write_text(html,encoding="utf-8")
    tmp.replace(ROOT/"index.html")
    print(f"Gallery {len(items)}/{total} pairs, {fields['objects']} objects, "
          f"{sum(any(s[0]=='重建' for s in x['scores']) for x in items)} scored on new views")


TEMPLATE="""<!doctype html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · 共享深度与三维高斯重建</title>
<style>
:root{--ink:#152f42;--muted:#486375;--teal:#006457;--blue:#235798;--line:#d3e0e7;--pale:#f0f6f8}
*{box-sizing:border-box}body{margin:0;background:#eef4f6;color:var(--ink);font:16px/1.6 system-ui,"PingFang SC",sans-serif}
main{max-width:1580px;margin:auto;padding:24px 3vw 40px}
header,.bar,.legend,nav,.toolbar,footer,.row,.scores{display:flex;align-items:center;gap:9px;flex-wrap:wrap;min-width:0}
header{justify-content:space-between;margin:0 0 10px}h1{font-size:clamp(22px,3vw,34px);line-height:1.4;margin:3px 0;letter-spacing:.02em}
.kicker{font-size:14px;color:var(--teal);font-weight:700;letter-spacing:.04em}.count{font-weight:600;color:var(--muted)}
p{margin:6px 0 12px}.legend{font-size:15px;color:var(--muted);gap:8px 24px}
.a{color:var(--blue)}.f{color:var(--teal)}#decision{border-left:4px solid var(--teal);background:#fff;padding:13px 20px;line-height:1.85}
button,select,.button{font:inherit;font-size:15px;min-width:0;max-width:100%;border-radius:7px;border:1px solid #c6d6df;cursor:pointer;color:var(--ink);padding:7px 13px;background:#fff;line-height:1.6}
button:hover:not(:disabled),.button:hover,select:hover{background:#e8f4f1;color:var(--teal)}
button:disabled,select:disabled{opacity:.5;cursor:default}
button[aria-pressed=true],button[aria-pressed=true]:hover:not(:disabled){background:var(--teal);color:white;border-color:var(--teal)}
:focus-visible{outline:3px solid #c54908;outline-offset:2px}
[hidden]{display:none!important}.button{text-decoration:none}a{color:var(--blue);text-underline-offset:3px}
.highlights{gap:6px 18px;font-size:15px;padding:12px 0;border-top:1px solid var(--line);margin-bottom:5px}
.highlights a{white-space:nowrap}.transfer,#detail{color:var(--teal);font-weight:650;border-color:#90bfb6}
.toolbar{background:white;border:1px solid var(--line);border-radius:13px 13px 0 0;padding:14px 17px;justify-content:space-between}
label{display:flex;gap:7px;align-items:center;color:var(--muted);font-size:14px;min-width:0}#object{min-width:170px}
nav{justify-content:space-between;background:#f9fbfc;border:1px solid var(--line);border-top:0;padding:12px 17px}
.note{font-size:14px;color:var(--muted);margin:10px 0;line-height:1.75}
#caption{padding:10px 17px;margin:0;background:white;border:1px solid var(--line);border-top:0}
.scores{justify-content:flex-start;gap:12px;margin:14px 0}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right;flex:1 0 auto}
.scroll{overflow-x:auto;max-width:100%;width:max-content;border-radius:8px;border:1px solid var(--line);background:white}
th,td{padding:5px 15px}thead{background:#f9fbfc;color:var(--muted)}th:first-child{text-align:left}
tbody tr{border-top:1px solid #e3ebee}tbody th{font-weight:600}td:nth-child(2){color:var(--blue)}td:nth-child(3){color:var(--teal)}
#frame{background:#fff;border:1px solid var(--line);border-top:0;border-radius:0 0 13px 13px;overflow:auto}
#plate{display:block;width:100%;height:auto}#frame.full #plate{width:auto;max-width:none}
#frame.full{max-height:86vh}#strips{padding:12px 18px;max-width:100%}#frame.full #strips{width:max-content;max-width:none}
.band{margin:0 auto 17px}.band-title{display:flex;flex-wrap:wrap;align-items:center;gap:6px 16px;margin:4px 0 8px;font-weight:650}
.band-title a{font-size:13px;font-weight:500}.band img{display:block;width:100%;max-width:none}
#frame.full .band img{width:1920px}.window{overflow:hidden;max-width:100%;border-radius:4px}
.single .window{max-width:560px;margin:auto}.single .band img{width:600%}
#frame.full .single .window{width:320px}#frame.full .single .band{width:320px}
.view-title{display:grid;grid-template-columns:repeat(6,1fr);text-align:center;gap:0;color:var(--muted);margin-bottom:5px;font-size:14px}
.view-title span{min-width:0}.single .view-title{display:block}#frame.full .view-title{width:1920px}#frame.full .single .view-title{width:auto}
#notice{padding:20px;background:white;border-radius:10px}footer{gap:8px 23px}footer a{font-size:15px;overflow-wrap:anywhere}
@media(max-width:730px){main{padding:14px 10px 30px}.bar,.row{gap:6px}header{margin-bottom:12px}.toolbar,nav{padding:11px}.legend{font-size:14px;gap:3px 14px}
button,select,.button{font-size:14px;padding:7px 10px}th,td{padding:5px 8px}table{font-size:13px}.scores{gap:6px}
#strips{padding:7px}.view-title{font-size:12px}.view-title span small{display:none}#object{min-width:145px}}
</style></head>
<body><main>
<header><div><div class="kicker">第三章　/　单图多视图生成</div><h1>共享深度与最终 3DGS 对照</h1></div>
<div class="count">@@objects@@ 件物体　·　@@count@@ / @@total@@ 组配对</div></header>
<p class="legend"><b class="a">A　无引导</b><b class="f">F　固定深度引导 0.75</b><span>两组共用输入、扩散种子和重建流程。GT 只用于评估。</span></p>
@@highlights@@
@@note@@
<p id="notice" hidden>完整配对图尚未回传。</p>
<section id="review">
<div class="toolbar">
 <div class="bar"><label>物体<select id="object"></select></label><label>种子<select id="seed"></select></label></div>
 <div class="bar"><button id="prev">← 上一组</button><span id="counter" aria-live="polite"></span><button id="next">下一组 →</button></div>
</div>
<nav aria-label="图像切换">
 <div class="row"><button data-tab="plate">完整对照</button><button data-tab="field">新机位渲染</button><button data-tab="masks">生成图前景</button><button data-tab="alpha">重建透明度</button></div>
 <div class="row"><label id="cameraLabel">机位<select id="camera"></select></label>
 <button id="zoom" aria-pressed="false">原尺寸</button><a id="open" class="button" target="_blank" rel="noopener">打开配对图</a>
 <a id="detail" class="button" target="_blank" rel="noopener" hidden>本组红框放大图</a></div>
</nav>
<div class="note" id="caption"></div>
<div id="frame"><img id="plate" alt=""><div id="strips" hidden></div></div>
<div id="scores" class="scores"></div>
<p class="note">当前物体与种子的六机位均值。差值按 F 减 A 计算。生成、分割与重建新机位分别统计。缺失的评分不展示。可用键盘左右方向键切换配对。</p>
</section>
<footer>@@links@@</footer></main>
<script>
const records=@@rows@@, novel=@@new@@, generation=@@old@@;
const el=id=>document.getElementById(id);
const titles={plate:'完整对照',field:'新机位渲染',masks:'生成图前景',alpha:'重建透明度'};
const captions={
  plate:'上半部为生成的 V1 至 V6，下半部为最终三维高斯从 N1 至 N6 渲染的图像。两排相机不同。红框只标出原生成图中的观察区域。',
  field:'从 A 和 F 各自重建的三维高斯渲染六个新机位。下拉选择单个机位，可以核查同一视角的结构差异。',
  masks:'U²-Net 在生成的 V1 至 V6 上提取前景。白色为前景，黑色为背景，灰色为过渡区域。',
  alpha:'最终三维高斯在 N1 至 N6 的累积不透明度。越亮越不透明。GT 为同机位的物体前景。'
};
const tabs=[...document.querySelectorAll('[data-tab]')], ids=[...new Set(records.map(r=>r.id))];
let cursor=0, mode='plate', camera=-1;
function textNode(tag,value,cls){
  const node=document.createElement(tag);node.textContent=value;if(cls)node.className=cls;return node;
}
function scores(item){
  el('scores').replaceChildren();
  for(const stage of ['生成','分割','重建']){
    const rows=item.scores.filter(r=>r[0]===stage);
    if(!rows.length)continue;
    const table=document.createElement('table'),head=table.createTHead().insertRow(),body=table.createTBody();
    for(const t of [{生成:'生成六视图',分割:'分割前后',重建:'重建新机位'}[stage],'A','F','F − A'])head.append(textNode('th',t));
    for(const row of rows){
      const tr=body.insertRow();
      tr.append(textNode('th',row[1]));for(const cell of row.slice(2))tr.append(textNode('td',cell));
    }
    const s=textNode('div','','scroll');s.append(table);el('scores').append(s);
  }
}
function zoom(on){
  el('frame').classList.toggle('full',on);
  el('zoom').setAttribute('aria-pressed',String(on));el('zoom').textContent=on?'适应宽度':'原尺寸';
}
function render(){
  const r=records[cursor],isPlate=mode==='plate',pictures=el('strips'),prefix=mode==='masks'?'V':'N',
        angles=mode==='masks'?generation:novel,description=r.id+' '+r.name+' · 种子 '+r.seed;
  el('caption').textContent=description+'　/　'+captions[mode];
  el('cameraLabel').hidden=isPlate;
  el('camera').replaceChildren(new Option('全部机位','-1'),...angles.map(([a,e],i)=>new Option(prefix+(i+1)+'　'+a+'° / '+e+'°',String(i))));
  el('camera').value=String(camera);
  el('plate').hidden=!isPlate;pictures.hidden=isPlate;pictures.replaceChildren();
  el('open').href=r.plate;
  el('detail').hidden=!r.detail;
  if(r.detail)el('detail').href=r.detail;else el('detail').removeAttribute('href');
  for(const b of tabs){
    b.disabled=b.dataset.tab!=='plate' && !r.images[b.dataset.tab];
    b.setAttribute('aria-pressed',String(b.dataset.tab===mode));
  }
  if(isPlate){
    el('plate').alt=description+'　完整对照';
    if(el('plate').getAttribute('src')!==r.plate)el('plate').src=r.plate;
  }else{
    pictures.classList.toggle('single',camera!==-1);
    const axis=textNode('div','','view-title');
    angles.forEach(([a,e],i)=>{
      if(camera===-1 || i===camera){
        const cell=textNode('span',prefix+(i+1));cell.append(textNode('small','　'+a+'° / '+e+'°'));axis.append(cell);
      }
    });
    pictures.append(axis);
    for(const band of r.images[mode]){
      const part=textNode('div','','band'),title=textNode('div',band.label,'band-title'),win=textNode('div','','window');
      const source=textNode('a','打开六机位原图');source.href=band.path;source.target='_blank';source.rel='noopener';
      const img=new Image();img.src=band.path;img.alt=description+' '+band.label;
      if(camera!==-1)img.style.transform='translateX('+(-100*camera/6)+'%)';
      title.append(source);win.append(img);part.append(title,win);pictures.append(part);
    }
  }
  el('frame').scrollTo(0,0);
}
function select(index){
  cursor=(index+records.length)%records.length;
  const r=records[cursor];
  el('object').value=r.id;
  el('seed').replaceChildren(...records.filter(s=>s.id===r.id).map(s=>new Option(s.seed,s.seed)));
  el('seed').value=r.seed;
  if(mode!=='plate'&&!r.images[mode]){mode='plate';camera=-1;}
  el('counter').textContent=(cursor+1)+' / '+records.length;
  scores(r);render();
}
if(!records.length){
  el('notice').hidden=false;el('review').hidden=true;
}else{
  for(const id of ids)el('object').add(new Option(id+'　'+records.find(r=>r.id===id).name,id));
  el('object').onchange=()=>{
    const i=records.findIndex(r=>r.id===el('object').value&&r.seed===el('seed').value);
    select(i>=0?i:records.findIndex(r=>r.id===el('object').value));
  };
  el('seed').onchange=()=>select(records.findIndex(r=>r.id===el('object').value&&r.seed===el('seed').value));
  el('prev').onclick=()=>select(cursor-1);el('next').onclick=()=>select(cursor+1);
  el('prev').disabled=el('next').disabled=records.length===1;
  el('zoom').onclick=()=>zoom(!el('frame').classList.contains('full'));
  el('camera').onchange=()=>{camera=Number(el('camera').value);render()};
  for(const b of tabs)b.onclick=()=>{
    if((mode==='masks')!==(b.dataset.tab==='masks'))camera=-1;
    mode=b.dataset.tab;zoom(false);render();
  };
  document.addEventListener('keydown',e=>{
    if(e.target.tagName==='SELECT'||e.altKey||e.ctrlKey||e.metaKey)return;
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();select(cursor+(e.key==='ArrowRight'?1:-1))}
  });
  select(0);
}
</script></body></html>
"""

if __name__=="__main__":
    main()
