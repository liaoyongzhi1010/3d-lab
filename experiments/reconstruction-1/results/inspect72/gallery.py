"""Static lab notebook with a six-view board per object and full per-object data."""
from pathlib import Path
import csv,json,html
here=Path(__file__).resolve().parent
rows=list(csv.DictReader((here/'geometry.csv').open(encoding='utf-8-sig')))
assert len(rows)==26
scores=list(csv.DictReader((here/'geometry-summary.csv').open(encoding='utf-8-sig')))
figs=here/'figures'
for r in rows:
    assert (figs/(r['id']+'.jpg')).is_file()
    r['rgb']=[p.name for p in sorted(figs.glob(r['id']+'-*.jpg'))]
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第三章 · 高斯校正实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f7fa;color:#17354a;font:15px/1.55 system-ui,sans-serif}main{max-width:1340px;margin:auto;padding:27px 3vw}h1{font-size:clamp(24px,3.5vw,40px);letter-spacing:-1px}h1,h2,p{margin:6px 0 14px}h2{font-size:21px}small,footer{color:#536d7f}section{background:white;border:1px solid #d8e1e9;border-radius:12px;margin:18px 0;padding:18px;overflow:auto}table{width:100%;min-width:650px;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:right}td,th{border-bottom:1px solid #e0e7ee;padding:9px 10px;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#f1f5f9}tr.p{color:#007361;font-weight:700}a{color:#14659c}button,select{padding:8px 12px;color:#153c57;border:1px solid #b1c3d0;background:white;border-radius:6px;font:inherit;cursor:pointer}button:hover{background:#e6f1f7}nav{display:flex;gap:7px;flex-wrap:wrap;align-items:center}#pic{display:block;max-width:100%;margin:auto}#frame{max-height:78vh;overflow:auto;border:1px solid #d6e2ee}#info{font-variant-numeric:tabular-nums;margin:12px 0}#pic.large{max-width:none}small{font-size:14px}.good{color:#027860}.bad{color:#a33e16}.link{border:0;padding:0;color:#145b8f}footer{margin-bottom:20px}.plot{display:inline-block;width:116px;text-align:left;position:relative;vertical-align:middle;height:12px;background:linear-gradient(90deg,transparent 49.6%,#9ba8ae 49.6%,#9ba8ae 50.4%,transparent 50.4%)}.plot i{position:absolute;top:1px;height:10px}
</style>
<main><small>第三章　/　工作点二　/　26 件开发物体 · 156 个目标机位</small>
<h1>单图几何校正能改善其他视角吗？</h1>
<p>输入视角的深度误差有所下降。六个目标视角中，完整校正的误差在 15 件上降低，9 件上升，2 件不变。暂时保留 F。红框只提示变化，跨视图矛盾需要对照完整 RGB 图并排除正常遮挡。</p>
<section><h2>消融只切换两项设计</h2><table><thead><tr><th>几何条件</th><th>局部冲突筛选</th><th>视角自适应上限</th><th>源 MAE ↓</th><th>目标 MAE ↓</th><th>轮廓 IoU ↑</th></tr></thead><tbody id="avg"></tbody></table><p><small>F 是原始 TGS。其余四组共用 MoGe 和相同的移动规则。表中指标只衡量几何。MAE 使用所有组共同覆盖的真值前景，目标平均覆盖率为 81.33%。</small></p></section>
<section id="viewer"><nav><button id="prev">上一件</button><select id="which" aria-label="选择物体"></select><button id="next">下一件</button><select id="mode" aria-label="图像类型"></select><button id="zoom">切换原尺寸</button><a id="open" target="_blank">单独打开大图</a></nav><p id="info"></p><div id="frame"><img id="pic" alt="输入图、各组完整六视图与真值"></div></section>
<section><h2>逐件对照</h2><p>点物体名查看全部机位。条形表示 P 减 F 的目标深度误差，左侧绿色表示降低，右侧棕色表示升高。</p>
<table><thead><tr><th>物体</th><th>原始 F</th><th>基础 G</th><th>仅筛选 B</th><th>仅自适应 U</th><th>完整 P</th><th>目标误差变化</th><th>IoU 变化</th></tr></thead><tbody id="items"></tbody></table></section>
<footer><a href="geometry.csv">逐物体数据</a>　·　<a href="geometry-summary.csv">配对区间</a>　·　<a href="README.md">实验说明</a>　·　<a href="prepare.py">校正代码</a></footer></main>
<script>
let data=DATA, arms=['F','G','B','U','P'], $=i=>document.getElementById(i), fmt=v=>Number(v).toFixed(6), mean=k=>data.reduce((s,r)=>s+Number(r[k]),0)/data.length;
let delta=r=>r.P_target_mae-r.F_target_mae,limit=Math.max(...data.map(r=>Math.abs(delta(r))));
arms.forEach((a,i)=>{$('avg').insertAdjacentHTML('beforeend','<tr class="'+(a==='P'?'p':'')+'"><td>'+a+'　'+['原始 TGS','基础校正','仅局部筛选','仅视角自适应','完整校正'][i]+'</td><td>'+['—','关','开','关','开'][i]+'</td><td>'+['—','关','关','开','开'][i]+'</td>'+['source_mae','target_mae','iou'].map(k=>'<td>'+fmt(mean(a+'_'+k))+'</td>').join('')+'</tr>')});
data.forEach((r,i)=>{let d=delta(r),w=50*Math.abs(d)/limit; $('which').add(new Option(r.id+'　'+r.label,i));$('items').insertAdjacentHTML('beforeend','<tr><td><button class="link" onclick="selectItem('+i+');document.getElementById(\'viewer\').scrollIntoView()">'+r.id+' '+r.label+'</button></td>'+arms.map(a=>'<td>'+fmt(r[a+'_target_mae'])+'</td>').join('')+'<td><span class="plot"><i style="left:'+(d<0?50-w:50)+'%;width:'+w+'%;background:'+(d<0?'#22947e':'#c06947')+'"></i></span> '+fmt(d)+'</td><td>'+fmt(r.P_iou-r.F_iou)+'</td></tr>')});
function show(){let r=data[+$('which').value],file='figures/'+$('mode').value;$('pic').src=file;$('open').href=file;$('frame').scrollTop=0;$('frame').scrollLeft=0;$('info').textContent=r.id+'　'+r.label+'　｜　P 移动 '+r.P_moved+' 个高斯　｜　目标 MAE　'+fmt(r.F_target_mae)+' → '+fmt(r.P_target_mae)+'　｜　IoU　'+fmt(r.F_iou)+' → '+fmt(r.P_iou)}
function selectItem(i){let r=data[(i+data.length)%data.length];$('which').value=data.indexOf(r);$('mode').innerHTML='';$('mode').add(new Option('几何与深度',r.id+'.jpg'));r.rgb.forEach(file=>$('mode').add(new Option('RGB 种子 '+file.split('-')[1].split('.')[0],file)));show()}
$('mode').onchange=show;$('which').onchange=()=>selectItem(+$('which').value);$('prev').onclick=()=>selectItem(+$('which').value-1);$('next').onclick=()=>selectItem(+$('which').value+1);$('zoom').onclick=()=>$('pic').classList.toggle('large');selectItem(data.findIndex(r=>r.id==='H05'))
</script></html>"""
if (here/'review.html').exists():
    page=page.replace('</h1>','</h1><p><a href="review.html">查看六件物体的完整六视图、红框、MEt3R 与 LPIPS</a></p>',1)
page=page.replace("document.getElementById('viewer').scrollIntoView()", "document.getElementById(&quot;viewer&quot;).scrollIntoView()")
(here/'index.html').write_text(page.replace('DATA',json.dumps(rows,ensure_ascii=False)))
