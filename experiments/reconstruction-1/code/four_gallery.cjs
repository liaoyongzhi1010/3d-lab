// Run after four_figures.cjs. Produce one fully offline gallery.
const fs=require('node:fs'),path=require('node:path')
const dir=process.argv[2]||'.'
const pictures={}, data={}, seeds=[42,123,2026]
for(const prefix of ['','s','r','a'])for(const i of [0,1,2,3])for(const s of seeds){
 const k=prefix+'case-'+i+'-'+s+'-mesh'
 pictures[k]=fs.readFileSync(path.join(dir,k+'.png')).toString('base64')
}
const rows=fs.readFileSync(path.join(dir,'four-scores.csv'),'utf8').trim().split('\n').slice(1)
if(rows.length!==96)throw Error('incomplete scores')
for(const line of rows){
 const [i,s,arm,loo,iou,cd,f,disagree,coverage,common,l1]=line.split(',')
 data[[i,s,arm].join('-')]=[loo,iou,cd,f,disagree,coverage,l1].map(x=>Number(x).toFixed(4))
}
const page=`<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>跨视图一致性 · A6000 小样本复测</title>
<style>
*{box-sizing:border-box}body{background:#eff3f5;color:#153047;margin:0;font:15px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}main{max-width:1490px;margin:auto;padding:20px}header,nav{display:flex;gap:14px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}h1{font-size:26px;margin:0}small{color:#567;font-size:14px}nav{margin:14px 0}select,button{font:inherit;border:1px solid #bdd0d6;background:white;color:#173949;padding:7px 11px;border-radius:7px;cursor:pointer}button:hover{background:#d8efe9}section{overflow:auto;border-radius:10px;background:white}img{display:block;width:100%;min-width:910px;cursor:zoom-in}img.big{width:1842px;cursor:zoom-out}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:8px 14px;border-bottom:1px solid #e0eced}td:first-child,th:first-child{text-align:left}tbody tr:nth-child(3){background:#dcf3ec;color:#005849;font-weight:bold}p{margin:12px 0}
</style><main><header><h1>同一物体的六个视角</h1><small>RTX A6000 · 4 个物体 · 3 个种子 · 4 版融合</small></header>
<nav><label>物体 <select id="obj"><option>杯子</option><option>螺旋桨飞机</option><option selected>玩具龟车</option><option>卧室模型</option></select></label>
<label>随机种子 <select id="seed"><option>42</option><option>123</option><option>2026</option></select></label>
<label>统一三维 <select id="version"><option>① 体素融合</option><option>② 表面融合</option><option>③ 遮挡检查</option><option selected>④ 输入轮廓约束</option></select></label>
<button id="prev">上一组</button><button id="next">下一组</button><small>点击图像可放大查看</small></nav>
<section><img alt="输入、六视图及最终网格" id="panel"></section>
<p>逐列看同一机位，横向看同一部件。最下方是扫描参考。真实深度组使用目标几何，仅用于诊断。</p>
<section><table><thead><tr><th>条件</th><th>留一轮廓 IoU ↑</th><th>真值 IoU ↑</th><th>CD ↓</th><th>网格 F@0.02 ↑</th><th>共见点前景分歧 ↓</th><th>共见覆盖 ↑</th><th>颜色差 ↓</th></tr></thead><tbody id="stats"></tbody></table></section>
<p><small>单次结果。轮廓相容不保证部件正确。后 3 项依赖扫描参考，受生成位姿、遮挡和前景分割影响。四个版本沿用同一批独立深度与随机种子。</small></p></main>
<script>
const pics=${JSON.stringify(pictures)},scores=${JSON.stringify(data)}
const el=id=>document.getElementById(id), p=el('panel')
function draw(){
 const i=el('obj').selectedIndex, s=el('seed').value, v=el('version').selectedIndex
 p.src='data:image/png;base64,'+pics[['','s','r','a'][v]+'case-'+i+'-'+s+'-mesh']
 el('stats').innerHTML=['A','perview1','fused'+(v+1),'C'].map((a,j)=>'<tr><td>'+['无引导','独立深度','统一三维','真实深度'][j]+'</td><td>'+scores[[i,s,a].join('-')].join('</td><td>')+'</td></tr>').join('')
}
document.querySelectorAll('select').forEach(x=>x.onchange=draw)
function move(n){const i=(el('obj').selectedIndex*3+el('seed').selectedIndex+n+12)%12;el('obj').selectedIndex=Math.floor(i/3);el('seed').selectedIndex=i%3;draw()}
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);p.onclick=()=>p.classList.toggle('big');draw()
</script></html>`
fs.writeFileSync(path.join(dir,'gallery.html'),page)
