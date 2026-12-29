"""Offline gallery for complete matched sets. No external resources."""
import csv,json,sys
from pathlib import Path
from html import escape
from stats74 import HERE,PILOT,plan

def load(name):
    with (HERE/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

arm=sys.argv[1]
assert arm in 'FGU'
names={'A':'无引导','F':'固定深度引导','G':'基础高斯校正','U':'视角自适应位移上限'}
groups={'repeat':'新增种子 · 6 件 × 2','all3':'完整复核 · 6 件 × 3','extra':'补充物体 · 20 件 × 1','all26':'首种子 · 26 件 × 1'}
rows=load('observations')
boards=[r for r in rows if (HERE/'boards'/f"{r['id']}-{r['seed']}.jpg").exists()]
boards.sort(key=lambda r:PILOT.index(r['id']) if r['id'] in PILOT else 6)
assert len(boards)>0
means=load('means')
stat=load('summary')
base=load('baseline')
desc=(HERE/'decision.txt').read_text()
page='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · 多视图几何一致性</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f6f8;color:#152e45;font:16px/1.65 system-ui,sans-serif}
main{margin:auto;max-width:1370px;padding:30px 3.4vw}
small{color:#547084}h1{margin:9px 0;line-height:1.36;font-size:clamp(25px,3vw,40px)}
h2{font-size:22px;margin:5px 0 10px}p{margin:4px 0 14px}a{color:#145d98;text-underline-offset:4px}
section{background:white;border:1px solid #cfdee5;border-radius:12px;margin:22px 0;padding:19px}
nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap}img{display:block;max-width:100%;margin:auto}
table{font-size:15px;border-collapse:collapse;min-width:690px;width:100%;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:7px 13px;border-bottom:1px solid #dae5eb;white-space:nowrap}th{background:#f0f6f9}
td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}
tr.chosen{color:#00695f;background:#edfaf8;font-weight:600}
.scroll{overflow:auto}select,button{font:inherit;border-radius:6px;border:1px solid #aac2ce;background:white;padding:6px 10px;color:#173d54;cursor:pointer}
#frame{overflow:auto;max-height:86vh}#frame.full img{max-width:none}
#detail{margin:14px 0;font-size:15px;font-variant-numeric:tabular-nums;display:flex;gap:17px;flex-wrap:wrap}
#detail b{color:#0c665c}#detail strong{color:#a14217}
</style></head><body><main><small>第三章　/　单图生成六视图　/　A6000</small>
<h1>最终流程　·　ARM</h1><p>DESC</p>
<nav><a href="#viewer">逐件查看</a><a href="#results">配对结果</a><a href="pipeline-KEY.svg">矢量图</a><a href="pipeline-KEY.pdf">PDF</a><a href="README.md">方法说明</a></nav>
<section><a href="pipeline-KEY.png"><img src="pipeline-KEY.png" alt="单图多视图生成流程"></a></section>
<section id="viewer"><h2>逐件核对六视图</h2>
<nav><select id="object" aria-label="选择物体"></select><select id="seed" aria-label="选择种子"></select>
<button id="prev">上一组</button><button id="next">下一组</button><button id="zoom">切换原尺寸</button><a id="open">完整图</a><a id="parts">三个种子的局部对照</a></nav>
<div id="detail"></div><div id="frame"><img id="plot" alt="输入原图和六视图对照"></div>
<small>红框沿用预先选定的结构区域，无预设区域时保留完整视图。GT 仅用于评价。每个物体的首种子按历史记录确定。</small></section>
<section id="results"><h2>同输入、同种子的配对结果</h2>
<p>MEt3R 比较六个相邻视角对的特征差异，LPIPS 逐视图比较生成图与真值。两项均越低越好。先按种子和视角在物体内平均，再对物体等权。</p>
<div class="scroll"><table><thead><tr><th>范围</th><th>方法</th><th>MEt3R ↓</th><th>LPIPS ↓</th><th>两项同时优于 F 的配对</th></tr></thead><tbody>'''.replace('ARM',arm+'　'+names[arm]).replace('KEY',arm).replace('DESC',escape(desc))
for g,label in groups.items():
    for row in means:
        if row['group']!=g:continue
        a=row['arm']
        if a in 'GU':
            s=next(x for x in stat if x['group']==g and x['ref']=='F' and x['variant']==a)
            win=s['pair_wins']+' / '+s['pairs']
        else:win='参照' if a=='F' else '—'
        page+=f'''<tr class="{'chosen' if a==arm else ''}"><td>{label if a=='A' else ''}</td><td>{a}　{names[a]}</td><td>{float(row['met3r']):.5f}</td><td>{float(row['lpips']):.5f}</td><td>{win}</td></tr>'''
page+='''</tbody></table></div><p><small>各范围有重叠，不能相加。U 只在原六件上检验。三种子部分共有 18 对，独立物体只有 6 件。26 件物体均来自历史开发集。</small></p>
<a href="seeds.png"><img alt="逐件逐种子的两项变化" src="seeds.png"></a>
<h2>历史无引导和固定引导复核</h2>'''
page+=f"""<p>26 件 × 3 种子中，F 的 MEt3R 为 {float(base[0]['F']):.5f}，A 为 {float(base[0]['A']):.5f}。F 的 LPIPS 为 {float(base[1]['F']):.5f}，A 为 {float(base[1]['A']):.5f}。F 有 52 / 78 对两项同时降低，其中 13 / 26 件在三个种子上都达到。MEt3R 的物体配对区间包含零。</p></section>"""
page+='''<nav><a href="observations.csv">逐种子数据</a><a href="objects.csv">逐物体差值</a><a href="summary.csv">配对区间</a><a href="views.csv">逐视图</a>
<a href="baseline-pairs.csv">历史 78 对</a><a href="protocol.md">实验范围</a></nav></main>
<script>
const rows=DATA, $=id=>document.getElementById(id), ids=[...new Set(rows.map(r=>r.id))];
let pos=0;
for(const id of ids){let r=rows.find(r=>r.id===id);$('object').add(new Option(id+'　'+r.label,id))}
function view(idx){
 pos=(idx+rows.length)%rows.length;let r=rows[pos];$('object').value=r.id;$('seed').innerHTML='';
 rows.forEach((s,j)=>{if(s.id===r.id)$('seed').add(new Option('种子 '+s.seed,j))});$('seed').value=pos;
 let f='boards/'+r.id+'-'+r.seed+'.jpg';$('plot').src=f;$('open').href=f;
 $('parts').hidden=r.subset==='extra';if(!$('parts').hidden)$('parts').href='parts/'+r.id+'.jpg';else $('parts').removeAttribute('href');
 $('frame').scrollTo(0,0);
 $('detail').innerHTML='<span>MEt3R ↓ / LPIPS ↓</span>'+[...'AFGU'].filter(a=>r[a+'_met3r']!=='').map(a=>{
 let p=['met3r','lpips'].map(k=>Number(r[a+'_'+k]).toFixed(5)).join(' / ');
 return '<span><b>'+a+'</b>　'+p+'</span>'}).join('')
}
$('object').onchange=()=>view(rows.findIndex(r=>r.id===$('object').value));
$('seed').onchange=()=>view(+$('seed').value);$('prev').onclick=()=>view(pos-1);$('next').onclick=()=>view(pos+1);
$('zoom').onclick=()=>$('frame').classList.toggle('full');
view(0);
</script></body></html>'''.replace('DATA',json.dumps(boards,ensure_ascii=False))
(HERE/'index.html').write_text(page)
