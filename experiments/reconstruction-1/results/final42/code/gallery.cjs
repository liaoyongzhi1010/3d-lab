// Run from the result directory after python3 code/tables.py.
const fs=require('fs'), cases=require('../review.json')
const get=(id,name)=>JSON.parse(fs.readFileSync('raw/'+id+'/'+name+'.json'))
const ids=Object.keys(cases),methods=['A','B','N','C']
const variants=[...ids,'H05s123','H05s2026','H14s123','H14s2026']
const labels={A:'无引导',B:'固定深度',N:'自适应',C:'自适应＋交换'}
const scores=Object.fromEntries(variants.map(id=>[id,Object.fromEntries(methods.map(m=>[m,get(id,'measure_'+m).means]))]))
const fmt=x=>x.toFixed(4)
const mean=(m,k)=>ids.reduce((s,i)=>s+scores[i][m][k],0)/ids.length
const delta=(i,k)=>scores[i].C[k]-scores[i].B[k]
const color=x=>x<=0?'#007967':'#b5492e'
const title='第三章实验记录 · 六视图的局部几何冲突'
let svg='<svg xmlns="http://www.w3.org/2000/svg" width="1130" height="708" font-family="Hiragino Sans GB, sans-serif"><rect width="1130" height="708" fill="#f6f9fb"/>'
function txt(x,y,s,n=16,c='#14334a',anc='start'){svg+='<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="'+n+'" text-anchor="'+anc+'">'+s+'</text>'}
txt(32,41,'完整方法与固定深度的逐例比较',25)
txt(32,74,'每行代表一个主样本。两列均为完整方法减去固定引导，左侧绿色表示降低，右侧橙色表示上升。',16)
for (const [j,k,span] of [[0,'met3r',.06],[1,'lpips',.06]]){
 const x=414+425*j
 txt(x,118,j?'LPIPS 变化    ↓':'MEt3R 变化    ↓',18,'#15344c','middle')
 for (let i=-1;i<=1;i++){let u=x+140*i;svg+='<path d="M'+u+' 154v481" stroke="'+(i?'#dfe6ec':'#879eb1')+'"/>';txt(u,144,(i*span).toFixed(2),13,'#506377','middle')}
 ids.forEach((id,n)=>{
    const y=177+n*34,v=delta(id,k),w=Math.abs(v)*140/span
    if(!j) {txt(28,y,id);txt(91,y,cases[id][0])}
    svg+='<rect x="'+(v<0?x-w:x)+'" y="'+(y-13)+'" width="'+Math.max(.6,w)+'" height="15" rx="1.7" fill="'+color(v)+'"/>'
    txt(x+158,y,(v>=0?'+':'')+fmt(v),15,color(v))
 })
 const d=mean('C',k)-mean('B',k)
 txt(x,677,'平均 '+(d>=0?'+':'')+fmt(d)+'    ·    '+ids.filter(i=>delta(i,k)<0).length+' / 14 下降',17,color(d),'middle')
}
svg+='</svg>'
fs.writeFileSync('figures/effects.svg',svg)
const head=`<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${title}</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff3f5;color:#142f43;font:16px/1.7 -apple-system,"PingFang SC",sans-serif}header{background:#102e44;color:white;padding:32px max(20px,calc((100% - 1240px)/2))}h1{font-size:clamp(23px,4vw,35px);margin:9px 0}h2{font-size:23px;margin:0 0 10px}h3{font-size:18px}main{max-width:1280px;padding:0 18px;margin:auto}section{margin:20px 0;padding:clamp(12px,2vw,25px);background:white;border:1px solid #d9e3e8;border-radius:13px}p{margin:7px 0 12px}a{color:#006f68;text-underline-offset:4px}header a{color:#b2f1de}nav{display:flex;gap:8px 20px;flex-wrap:wrap}img{display:block;width:100%;height:auto;margin:12px auto;border-radius:6px}small{color:#b6d2dc;letter-spacing:1px}button,select{font:inherit;cursor:pointer;border:1px solid #b7c8d2;background:white;color:#123449;padding:6px 12px;border-radius:6px}button:focus,button:hover,button.on{background:#126a64;color:white}select{max-width:100%}.row{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin:12px 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:7px 12px;border-bottom:1px solid #e3ecf0;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#eff6f7}.scroll{overflow:auto}summary{cursor:pointer;color:#006f68}figure{margin:0;text-align:center;font-size:14px}.lenses{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:5px}.lens{background-size:200% 300%;aspect-ratio:1;margin-bottom:4px}.fig{max-width:1100px}strong{color:#087465}.tip{border-left:4px solid #168377;padding:7px 16px;background:#ecf6f3}.note{font-size:14px;color:#486375}code{overflow-wrap:anywhere}@media(max-width:740px){.lenses{grid-template-columns:repeat(2,minmax(0,1fr))}table{white-space:nowrap;font-size:14px}}
</style><header><small>第三章　/　RTX A6000　·　ZERO123++ V1.1</small><h1>转到背面，举起的手还在吗？</h1><p>14 组诊断输入　·　4 组额外种子　·　72 组六视图　·　2 次独立复跑</p><nav><a href="#cases">逐例核对</a><a href="#depth">共享几何</a><a href="#metrics">指标与消融</a><a href="#seeds">重复与失败</a><a href="#data">原始数据</a><a href="README.md">实验记录</a></nav></header><main>
<section><h2>同一物体能否解释所有可见部件</h2><p>先对照无引导的两个方向，再看固定深度、完整方法和真值。前两组展示姿态冲突和后腿消失，最后一组展示多个视角共同断裂。红框仅用于观察。</p><a href="figures/compare.png"><img src="figures/compare.png" alt="三组局部比较"></a><p class="tip">深度有助于保留部分结构。完整方法在 14 个输入中有 4 个同时改善了固定深度的 MEt3R 与 LPIPS，整体优势尚不稳定。</p></section>
<section id="cases"><h2>逐例检查六个相机</h2><div class="row"><button id="prev">上一组</button><select id="sel" aria-label="输入样本">${ids.map((i,n)=>'<option value="'+i+'">'+(n+1)+' / 14　'+i+'　'+cases[i][0]+' · '+cases[i][1]+'</option>').join('')}</select><button id="next">下一组</button></div>
<p id="desc"></p><div class="row" id="angles"></div><div class="lenses" id="lenses"></div><div class="row" id="files"></div><details open><summary>展开或收起完整六视图对照，点击大图可查看原始尺寸</summary><a id="plate"><img id="board" alt="输入、六视角深度、四组生成与真值"></a></details><div class="scroll"><table id="details"></table></div></section>
<section id="depth"><h2>一张图预测共享三维，再渲染六张深度</h2><p>单图及前景 → TGS 预测 16,384 个高斯 → 输入轮廓校正 → 按相机渲染深度和置信度 → Depth ControlNet 调节去噪 → 同一高斯只接收其他视图的信息 → 六张 RGB。</p><p>原图同时给 Zero123++ 作外观参考。真值只用于评估。深度图逐视角归一化，置信度反映可见支持，控制权重额外保留边界信息。</p><a href="figures/prior.png"><img class="fig" loading="lazy" src="figures/prior.png" alt="六相机的深度与置信度"></a></section>
<section id="metrics"><h2>整体趋势和逐例增量</h2><p>主表按输入等权。MEt3R 看相邻视角的共见特征差异，LPIPS 看相同相机下与真值的感知距离，两者越低越好。重叠率表示 MEt3R 估计的共见范围。</p><div class="scroll"><table><tr><th>方法</th><th>MEt3R ↓</th><th>LPIPS ↓</th><th>重叠率</th></tr>${methods.map(m=>'<tr><td>'+labels[m]+'</td><td>'+fmt(mean(m,'met3r'))+'</td><td>'+fmt(mean(m,'lpips'))+'</td><td>'+fmt(mean(m,'overlap'))+'</td></tr>').join('')}</table></div><p>相对无引导，固定引导在 10 组的 MEt3R 和 14 组的 LPIPS 上改善。单独加入去噪交换后，相比自适应引导，MEt3R 平均下降 0.00584，LPIPS 上升 0.00033。仅有 1 组两项同时改善。</p><img class="fig" src="figures/effects.svg" alt="每组配对差值"></section>
<section id="seeds"><h2>复测与失败分析</h2><p>H05 的举手在 3 个种子下都得到改善。123 仍有手掌重复和背面生眼。H14 的悬空手掌仅出现在 42，不能算成三次修复。</p>${[['H05-seeds','H05 举手'],['H14-seeds','H14 连接'],['H19','H19 反例 · 背面仍有眼睛'],['recheck','H05 重新估计三维先验']].map(([id,t])=>'<details '+(id==='H05-seeds'?'open':'')+'><summary>'+t+'</summary><a href="figures/'+id+'.png"><img loading="lazy" src="figures/'+id+'.png" alt="'+t+'"></a></details>').join('')}<p>归档三维条件下 H05 四种方法的六视图逐字节复现。重新估计 TGS 仍能恢复举手，完整方法 LPIPS 从 0.1013 变为 0.1505。</p></section>
<section id="data"><h2>原始图像与复现文件</h2><div class="row">${Object.entries({summary:'主表与分组',cases:'逐例指标',views:'逐视角',geometry:'高斯与校正',arms:'手臂可见区域',review:'局部判读',ablation:'配对增量',trace:'去噪记录',seeds:'种子与校验值'}).map(([k,v])=>'<a href="tables/'+k+'.csv">'+v+'</a>').join('　')} <a href="replay.sh">复现脚本</a> <a href="recheck/replay.txt">复核记录</a></div><div class="scroll"><table><tr><th>案例</th><th>种子</th><th>输入</th><th>深度</th><th>无引导</th><th>固定</th><th>自适应</th><th>完整</th><th>真值</th></tr>${variants.map(i=>'<tr><td>'+i+'</td><td>'+get(i,'source').seed+'</td>'+['input','opt','A','B','N','C','GT'].map(m=>'<td><a href="raw/'+i+'/'+m+'.png">'+m+'</a></td>').join('')+'</tr>').join('')}</table></div></section></main>`
function browser(cases,scores,labels){
 const $=id=>document.getElementById(id),sel=$('sel'),names=Object.keys(labels)
 let view=1
 function angle(j){
  view=j
  document.querySelectorAll('#angles button').forEach((b,i)=>b.classList.toggle('on',i+1===view))
  $('lenses').innerHTML=[...names,'GT'].map(k=>'<figure><div class="lens" style="background-image:url(raw/'+sel.value+'/'+k+'.png);background-position:'+((view-1)%2*100)+'% '+(Math.floor((view-1)/2)*50)+'%"></div>'+ (labels[k]||'真值')+'</figure>').join('')
 }
 for(let j=1;j<=6;j++){const b=document.createElement('button');b.textContent='V'+j;b.onclick=()=>angle(j);$('angles').append(b)}
 function show(){
  const id=sel.value,[name,kind,a,b,v]=cases[id],im='figures/'+id+'.png'
  $('desc').textContent=a+' '+b
  $('plate').href=im;$('board').src=im
  $('files').innerHTML=Object.entries({input:'输入原图',reference:'模型裁剪',raw:'原始深度',opt:'校正深度','opt-conf':'置信度','opt-weight':'空间权重','gt-mask':'真值轮廓'}).map(([k,v])=>'<a href="raw/'+id+'/'+k+'.png">'+v+'</a>').join('　')+'　<a href="raw/'+id+'/C.json">交换记录</a>'
  $('details').innerHTML='<tr><th>方法</th><th>MEt3R ↓</th><th>LPIPS ↓</th><th>重叠率</th></tr>'+names.map(k=>'<tr><td>'+labels[k]+'</td>'+['met3r','lpips','overlap'].map(q=>'<td>'+scores[id][k][q].toFixed(4)+'</td>').join('')+'</tr>').join('')
  angle(v[0]||1)
 }
 sel.onchange=show;for(const [key,j] of [['prev',-1],['next',1]])$(key).onclick=()=>{sel.selectedIndex=(sel.selectedIndex+j+sel.length)%sel.length;show()}
 show()
}
fs.writeFileSync('index.html',head+'<script>('+browser.toString()+')('+[cases,scores,labels].map(o=>JSON.stringify(o)).join(',')+')</script></html>\n')
