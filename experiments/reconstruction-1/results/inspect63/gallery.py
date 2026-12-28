from summary import rows,save
from pathlib import Path
import json,html
meta=json.load(open('labels.json'))
data=rows('primary.csv')
order=['X215-123','X230-0','spatula-42','peg-42','X082-42','N24-42','X106-42','X124-42']
listing=[]
for name in order+sorted(set(meta)-set(order)):
    i,seed=name.split('-')
    pair=[r for r in data if r['id']==i and r['seed']==seed]
    def val(m):
        return ' → '.join(('%.4f'%float(r[m]) if m!='err1' else '%.3f%%'%(100*float(r[m]))) if r[m] else '无 GT' for r in pair)
    listing.append(dict(key=name,name=meta[name][0].split('　')[0],seed=seed,metric=val('met3r'),lpips=val('lpips'),sil=val('err1'),field=Path('figures/recon-'+name+'.png').exists()))
Path('index.html').write_text("""<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · 六视图与最终高斯</title>
<style>
body{max-width:1450px;margin:1.3em auto;padding:0 1em;font:16px/1.65 system-ui;color:#17384e}
h1{font-size:1.5rem} a{color:#006962} img{width:100%;display:block} button,select{font:inherit;padding:.24em .55em;background:#fff;border:1px solid #a6bfc5;color:#145564;border-radius:5px}
header{display:flex;gap:16px;align-items:center;flex-wrap:wrap}header h1{margin-right:auto}nav{display:flex;flex-wrap:wrap;align-items:center;gap:10px}#scores{display:flex;flex-wrap:wrap;gap:1em;background:#f1f6f8;padding:.6em 1em;margin:.9em 0}h2{font-size:1.2em}p{color:#476070}img[hidden]{display:none}a{overflow-wrap:anywhere}
</style>
<header><h1>共享深度怎样影响六视图和最终 3DGS</h1><a href="figures/main-flow.png">流程图</a><a href="manuscript/chapter3.pdf">独立章节</a><a href="ablation.csv">消融数据</a><a href="figures/silhouette.png">实物统计</a></header>
<nav><button id="prev">上一组</button><select id="combo" aria-label="选择物体和种子"></select><button id="next">下一组</button><span id="number"></span><a id="full">查看大图</a></nav>
<div id="scores"></div><img id="plate" alt="无引导与深度引导的六视图对照"><p>先横看同一组的六个机位，再竖看同一机位的方法差异。红框仅标观察位置。实拍组没有同机位真值。</p>
<section id="field"><h2>同一输入的最终三维高斯</h2><img id="render" alt="三维高斯重新渲染的六个新机位"><p>两行分别从一组三维高斯渲染。重建模型独立估计相机，物体大小和姿态可能有偏差。</p></section>
<script>const results="""+json.dumps(listing,ensure_ascii=False)+""",el=id=>document.getElementById(id),s=el('combo');
for(let r of results) s.add(new Option(r.name+'  ·  '+r.key));
function select(p){p=(p+results.length)%results.length;let r=results[p];s.selectedIndex=p;
el('number').textContent=(p+1)+' / '+results.length;
el('plate').src=el('full').href='paired/'+r.key+'.png';
el('scores').innerHTML='<b>无引导 → 共享深度</b><span>轮廓不相容率　'+r.sil+'</span><span>MEt3R　'+r.metric+'</span><span>LPIPS　'+r.lpips+'</span>';
el('field').hidden=!r.field;if(r.field)el('render').src='figures/recon-'+r.key+'.png';
history.replaceState(null,'','#'+r.key)}
el('prev').onclick=()=>select(s.selectedIndex-1);el('next').onclick=()=>select(s.selectedIndex+1);s.onchange=()=>select(s.selectedIndex);
onkeydown=e=>{if(e.target===s)return;if(e.key==='ArrowLeft')el('prev').click();if(e.key==='ArrowRight')el('next').click()};
select(Math.max(0,results.findIndex(r=>r.key===location.hash.slice(1))))</script></html>""")
