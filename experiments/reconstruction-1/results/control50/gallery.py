"""Standalone offline browser for all paired six-view sheets."""
import csv,json
from pathlib import Path
def load(name):return list(csv.DictReader(open(name,encoding='utf-8-sig')))
scores=load('scores.csv')
data=load('delta.csv')
for r in data:
    assert (Path('figures')/(r['id']+'.png')).exists()
    r['metrics']={v['arm']:[float(v['met3r']),float(v['lpips'])] for v in scores if v['id']==r['id']}
    assert len(r['metrics'])==4
assert len(data)==26
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>第三章 · 26 例 ControlNet 对照</title>
<style>
*{box-sizing:border-box}body{font:15px/1.6 system-ui,sans-serif;color:#17344e;background:#f4f7fa;margin:0 auto;max-width:1500px;padding:14px}h1{font-size:24px;margin:0}p{margin:7px 0}a{color:#075c84}button,select{font:inherit;cursor:pointer;border:1px solid #c1d3e0;border-radius:5px;background:#fff;padding:4px 10px;color:inherit}nav{display:flex;align-items:center;gap:8px;background:#17344e;padding:9px;border-radius:6px;position:sticky;top:0;flex-wrap:wrap}nav a{color:white;margin-left:6px}nav small{color:#d7edf4}img{display:block;width:100%;height:auto}#data{display:flex;gap:10px;font-variant-numeric:tabular-nums;flex-wrap:wrap;margin:12px 0}#data span{display:block;padding:7px;background:#fff;border-left:3px solid #48769c;flex:1;min-width:210px}#data span:last-child{border-color:#008273}.group{display:flex;flex-wrap:wrap;gap:6px;padding:8px 0}#note{font-size:16px}#list button.on{background:#174663;color:#fff}.good{color:#006555}summary{cursor:pointer;font-weight:600}figure{margin:0;overflow:auto}figure.real img{min-width:1457px}</style>
<h1>ControlNet 局部调节能改善跨视图结构吗？</h1>
<p>26 例中 8 例的两项指标同时优于固定引导。椅背与灯头仍有结构问题。　
<a href="figures/catalog.png">全部输入</a>　<a href="figures/changes.png">逐例差值</a>　<a href="figures/gates.png">控制热图</a>　<a href="summary.csv">均值</a>　<a href="paired.csv">配对统计</a>　<a href="views.csv">逐视角</a></p>
<details><summary>按编号选物体 · 绿色圆点表示两项分数均低于固定引导</summary><div id="list" class="group"></div></details>
<nav><button id="prev">上一个</button><select id="pick" aria-label="选择物体"></select><button id="next">下一个</button><button id="size">放大 / 适应</button><a id="orig" target="_blank">打开大图</a><a id="raw" target="_blank">L 无框原图</a><small>← → 切换物体</small></nav>
<div id="data"></div><p id="note"></p><figure id="fr"><img id="photo" alt="每行六张图的同机位比较"></figure>
<script>
const cases=JSONDATA, id=x=>document.getElementById(x),pick=id('pick');
let notes={X082:'看 V2 与 V5 的立柱。无引导 5 / 4，固定和局部调节 6 / 7，GT 为 6 / 6。',N10:'看 V5 中间灯头。分数下降，但局部调节后仍有粘连。',H05:'比较 V1 与 V5 的举手姿态。固定深度已经恢复抬手。',X162:'V5 仍有与身体断开的脚。全局特征分数不能验证肢体连接。',X216:'在 V5 对照 GT 的两个剪刀指孔。',X217:'与固定引导相比，本例的 MEt3R 退化最大。',H15:'检查相同手臂在多个视角的位置，局部控制下的 MEt3R 明显变差。'};
cases.forEach((r,j)=>{const name=r.id+' '+r.name;pick.add(new Option((j+1)+' / 26  '+name,r.id));let b=document.createElement('button');b.textContent=(+r.better_F_both?'● ':'')+name;b.className=+r.better_F_both?'good':'';b.onclick=()=>{pick.value=r.id;show()};id('list').appendChild(b)});
function show(){let r=cases[pick.selectedIndex],i=r.id;id('photo').src=id('orig').href='figures/'+i+'.png';id('raw').href='raw/'+i+'/L.png';
id('note').textContent=(r.group==='dev'?'诊断':'补充')+'组 · 种子 '+r.seed+'　'+(notes[i]||'先核对同一部件在可见视角下是否相容，再比较 GT。请排除正常遮挡。');
id('data').innerHTML=Object.entries({'A':'无引导','F':'固定深度','M':'等均值','L':'局部调节'}).map(([k,t])=>'<span><b>'+k+' '+t+'</b><br>MEt3R '+r.metrics[k][0].toFixed(5)+' · LPIPS '+r.metrics[k][1].toFixed(5)+'</span>').join('');
Array.from(id('list').children).forEach((b,j)=>b.classList.toggle('on',j===pick.selectedIndex))}
pick.value=cases.some(r=>r.id===location.hash.slice(1))?location.hash.slice(1):'X082';pick.onchange=show;
function move(n){pick.selectedIndex=(pick.selectedIndex+n+cases.length)%cases.length;show()}
id('prev').onclick=()=>move(-1);id('next').onclick=()=>move(1);id('size').onclick=()=>id('fr').classList.toggle('real');document.onkeydown=e=>{if(e.target===pick)return;if(e.key==='ArrowLeft')move(-1);if(e.key==='ArrowRight')move(1)};show()
</script></html>"""
Path('index.html').write_text(html.replace('JSONDATA',json.dumps(data,ensure_ascii=False)))
