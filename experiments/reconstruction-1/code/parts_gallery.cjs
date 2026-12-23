// Run after parts_figures.cjs. Produce one fully offline gallery.
const fs=require('node:fs'),path=require('node:path')
const dir=process.argv[2]||'.'
const pictures={}, data={}
const root=fs.existsSync(path.join(dir,'scores.csv'))?dir:path.join(dir,'..')
for(const name of ['scores.csv','joint.csv']){
 const rows=fs.readFileSync(path.join(root,name),'utf8').trim().split('\n').slice(1)
 if(rows.length!==(name==='scores.csv'?66:11))throw Error('incomplete scores')
 for(const line of rows){
  const [i,s,arm,seen,precision,recall,disagree,coverage,loo,iou,cd,f,rr,ar]=line.split(',')
  const key=i+'-'+s
  if(!pictures[key])pictures[key]=fs.readFileSync(path.join(dir,'case-'+key+'-mesh.png')).toString('base64')
  data[key+'-'+arm]=[seen,precision,loo,iou,cd,f,disagree,coverage].map(x=>Number(x).toFixed(4))
 }
}
if(Object.keys(pictures).length!==22||Object.keys(data).length!==77)throw Error('pair count')
const page=`<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>跨视图一致性 · A6000 小样本复测</title>
<style>
*{box-sizing:border-box}body{background:#eff3f5;color:#153047;margin:0;font:15px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}main{max-width:1490px;margin:auto;padding:20px}header,nav{display:flex;gap:14px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}h1{font-size:26px;margin:0}small{color:#567;font-size:14px}nav{margin:14px 0}select,button{font:inherit;border:1px solid #bdd0d6;background:white;color:#173949;padding:7px 11px;border-radius:7px;cursor:pointer}button:hover{background:#d8efe9}section{overflow:auto;border-radius:10px;background:white}img{display:block;width:100%;min-width:910px;cursor:zoom-in}img.big{width:1842px;cursor:zoom-out}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:8px 14px;border-bottom:1px solid #e0eced}td:first-child,th:first-child{text-align:left}tbody tr:nth-child(3){background:#dcf3ec;color:#005849;font-weight:bold}p{margin:12px 0}
</style><main><header><h1>三维引导能否保住可见部件？</h1><small>RTX A6000 · 10 个物体 · 22 组配对 · 77 条结果</small></header>
<nav><label>物体 <select id="obj"><option >平衡仙人掌</option><option >木制小狗</option><option >几何插柱板</option><option >捞网玩具</option><option selected>小鸡车</option><option >海岸救援艇</option><option >兔子车</option><option >粉笔盒</option><option >木偶家庭</option><option >玩具马</option></select></label>
<label>种子 <select id="seed"></select></label>
<button id="prev">上一组</button><button id="next">下一组</button><small>点击图像可放大查看</small></nav>
<section><img alt="输入、六视图及最终网格" id="panel"></section>
<p>逐列看同一机位，横向看同一部件。末行为扫描真值。保留约束使用输入图中的可见前景。相邻支持是追加测试，覆盖六个新物体的已选种子和玩具马种子 2026。</p>
<section><table><thead><tr><th>条件</th><th>可见召回 ↑</th><th>前景精确率 ↑</th><th>留一轮廓 IoU ↑</th><th>真值 IoU ↑</th><th>CD ↓</th><th>网格 F@0.02 ↑</th><th>共见点前景分歧 ↓</th><th>共见覆盖 ↑</th></tr></thead><tbody id="stats"></tbody></table></section>
<p><small>单次结果。轮廓相容不保证部件正确。共见分歧和覆盖用扫描参考定义的共见点计算。可见召回表示在扫描参考中，输入与目标共同可见的像素有多少在生成图中仍属于前景。</small></p></main>
<script>
const pics=${JSON.stringify(pictures)},scores=${JSON.stringify(data)}
const el=id=>document.getElementById(id), p=el('panel')
const keys=Object.keys(pics).sort((a,b)=>{let [i,j]=a.split('-').map(Number),[u,v]=b.split('-').map(Number);return i-u||j-v})
function draw(){
 const key=el('obj').selectedIndex+'-'+el('seed').value
 p.src='data:image/png;base64,'+pics[key]
 el('stats').innerHTML=['A','repairG','keepRays','jointRays'].filter(a=>scores[key+'-'+a]).map((a,j)=>'<tr><td>'+['无引导','全局引导','保留约束','相邻支持'][j]+'</td><td>'+scores[key+'-'+a].join('</td><td>')+'</td></tr>').join('')
}
function update(s){
 const i=el('obj').selectedIndex
 const seeds=keys.filter(k=>k.startsWith(i+'-')).map(k=>k.split('-')[1])
 el('seed').innerHTML=seeds.map(t=>'<option>'+t+'</option>').join('')
 el('seed').value=seeds.includes(s)?s:seeds[0]
 draw()
}
el('obj').onchange=()=>update(el('seed').value);el('seed').onchange=draw
function move(n){const k=keys.indexOf(el('obj').selectedIndex+'-'+el('seed').value),[i,s]=keys[(k+n+keys.length)%keys.length].split('-');el('obj').selectedIndex=+i;update(s)}
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);p.onclick=()=>p.classList.toggle('big');update('42')
</script></html>`
fs.writeFileSync(path.join(dir,'gallery.html'),page)
