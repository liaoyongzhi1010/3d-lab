"""Build an offline gallery with no network dependencies."""
import json,csv
from pathlib import Path
p=Path(__file__).resolve().parents[1]
def rows(key):return list(csv.DictReader((p/'tables'/(key+'.csv')).open(encoding='utf-8-sig')))
data=rows('cases')
info=json.loads((p/'interpretation.json').read_text())
items={}
for r in data:
    i=r['id'];k=i.split('s')[0]
    if i not in items:
        opts=[i]
        if (p/'figures'/(k+'-focus.png')).exists() and i==k:opts.append(k+'-focus')
        if (p/'figures'/(k+'-seeds.png')).exists():opts.append(k+'-seeds')
        if i=='H05s123':opts.append('janus')
        title,views,kind,note=info[k]
        if 's' in i:
            note='重复采样，单独核对无引导时的问题是否仍存在。'
            if i=='H05s123':note='V4、V5 背侧出现眼睛。注意举手恢复与朝向错误可能同时发生。'
        items[i]=dict(title=title,views=views,kind=kind,note=note,seed=r['seed'],opts=opts,arms={})
    items[i]['arms'][r['arm']]=[round(float(r[a]),5) for a in ['met3r','lpips','crop','overlap']]
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · 六视图复核</title><style>
body{background:#f3f6f8;color:#153449;margin:0 auto;padding:22px;max-width:1520px;font:16px/1.6 -apple-system,'PingFang SC',sans-serif}
a{color:#046b65} h1{font-size:26px;margin:0} p{margin:9px 0} #tools{position:sticky;top:0;background:white;padding:10px 0;z-index:1;display:flex;flex-wrap:wrap;gap:7px}
button,select{font:inherit;border:1px solid #b6c8d0;background:white;color:#1d475c;border-radius:7px;padding:5px 12px;cursor:pointer}button.on{color:white;background:#056b64}img{width:100%;display:block}section{background:white;padding:14px;margin:12px 0;border-radius:10px;overflow:auto}table{font:15px/1.85 -apple-system,sans-serif;font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%;min-width:510px;text-align:right}th,td{padding:4px 12px;border-bottom:1px solid #e1eaef}th:first-child,td:first-child{text-align:left}small{color:#436075}nav{padding:12px 0}nav a{margin-right:20px}
</style><h1>六视图复核 · 固定深度与轮廓保护</h1>
<p>14 个主样本中，0.75 下轮廓保护有 7 个样本两项同时改善。平均 MEt3R 略升，LPIPS 略降。没有稳定超过固定引导。</p>
<nav><a href="figures/gallery.png">关键部件</a><a href="figures/links.png">数量和连接</a><a href="figures/hard.png">未修复</a><a href="figures/janus.png">新增冲突</a><a href="figures/effects.png">逐例差值</a><a href="figures/strength.png">强度扫描</a><a href="figures/matched.png">分区消融</a><a href="tables/paired.csv">配对统计</a><a href="tables/views.csv">逐视角数据</a><a href="README.md">实验说明</a></nav>
<div id="tools"><button id="back">←</button><select id="sel" aria-label="样本"></select><button id="next">→</button><span id="opts"></span></div>
<p id="caption"></p><a id="open"><img id="sheet" alt="红框机位对照"></a>
<section><strong id="lbl"></strong><small>　点击图像可放大。红框标示检查区域，是否修复需结合其他可见角度。</small><table><thead><tr><th>方法</th><th>MEt3R ↓</th><th>LPIPS ↓</th><th>裁剪 LPIPS ↓</th><th>共见比例</th></tr></thead><tbody id="score"></tbody></table></section>
<script>
const data=__DATA__, names={A:'A 无引导',B:'B 固定 0.50',C:'C 普通自适应',D:'D 轮廓保护 0.50',F:'固定 0.75',Q:'轮廓保护 0.75',M:'分区常数 0.50',L:'固定 0.25',U:'固定 1.00'}
const $=x=>document.getElementById(x),s=$('sel'),ids=Object.keys(data)
ids.forEach(id=>s.add(new Option(data[id].title+' · '+id+' · 种子 '+data[id].seed,id)))
function show(){
 const id=s.value,x=data[id]
 $('caption').textContent=x.kind+'　'+x.views+'　'+x.note
 $('lbl').textContent=id+'　种子 '+x.seed+'　六视角平均'
 $('opts').replaceChildren()
 for(let opt of x.opts){
  const b=document.createElement('button')
  b.textContent=opt===id?'六视图':opt==='janus'?'背面眼睛':opt.endsWith('focus')?'局部对照':'多种子'
  b.onclick=()=>{for(let el of $('opts').children)el.className='';b.className='on';$('open').href=$('sheet').src='figures/'+opt+'.png'}
  $('opts').appendChild(b)
 }
 $('opts').firstChild.click()
 $('score').innerHTML=Object.entries(x.arms).map(([m,vs])=>'<tr><td>'+names[m]+'</td>'+vs.map(v=>'<td>'+v.toFixed(5)+'</td>').join('')+'</tr>').join('')
}
function move(d){s.selectedIndex=(s.selectedIndex+d+ids.length)%ids.length;show()}
s.onchange=show;$('back').onclick=()=>move(-1);$('next').onclick=()=>move(1)
document.onkeydown=e=>{if(e.target!==s&&['ArrowLeft','ArrowRight'].includes(e.key))move(e.key==='ArrowLeft'?-1:1)}
if(ids.includes(location.hash.substring(1)))s.value=location.hash.substring(1)
show()
</script></html>"""
assert len(items)==20
for it in items.values():
    for v in it['opts']:assert (p/'figures'/(v+'.png')).is_file(),v
(p/'index.html').write_text(page.replace('__DATA__',json.dumps(items,ensure_ascii=False)))
