"""Build a static local inspection page from the verified paired CSV. No network calls."""
import json,html,os
from tables import root,tab,get,rows
labels=get(root/'labels.json')
pair={r['id']+'-'+r['seed']:r for r in rows(tab/'pairs.csv')} if (tab/'pairs.csv').is_file() else {}
for r in rows(tab/'gesture.csv'):
    q=pair.setdefault('H17-'+r['seed'],dict(collection='补充'))
    for m in ['met3r','lpips']:q[m+'_'+r['arm']]=r[m]
keys=[k for k in labels if (root/'figures'/(k+'.png')).is_file()]
keys.sort(key=lambda k:(['X106','X082','N24','X215','X124','X230','X112','spatula','rotor','plane','peg','g08','g07','g06','H17'].index(k.split('-')[0]),{'42':0,'123':1}.get(k.split('-')[1],2)))
data=[]
for key in keys:
    i,n=key.split('-');sup=i=='H17';base='supplement/' if sup else ''
    table=pair.get(key,{})
    title,caption,marks=labels[key]
    path=base+'runs/'+key+'/'
    images={'原图':base+'data/'+i+'/input.png','六视角深度':base+'data/'+i+'/raw.png'}
    for a in 'AFJK':
        if (root/path/(a+'.png')).is_file():images[a]=path+a+'.png'
    gt=base+'truth/'+i+'/GT.png'
    if (root/gt).is_file():images['GT']=gt
    data.append(dict(key=key,id=i,seed=n,name=title.split('　')[0],caption=caption,imgs=images,scores=table,marked=list(marks)))
assert data
out="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第三章 · 六视图对照</title>
<style>
*{box-sizing:border-box}body{background:#f2f6f8;color:#122e46;max-width:1500px;margin:auto;padding:20px;font:16px/1.6 system-ui,"PingFang SC",sans-serif}header,nav,.row{display:flex;align-items:center;flex-wrap:wrap;gap:9px}header{justify-content:space-between}h1{font-size:26px;margin:5px 0}a{color:#00685c;text-underline-offset:4px}nav{position:sticky;top:0;background:#f2f6f8;z-index:1;padding:10px 0}button,select{border:1px solid #bdd1dc;background:white;font:inherit;border-radius:7px;color:#15354a;padding:5px 10px;cursor:pointer}button:hover,button.active{background:#006a60;color:white}main,section{border-radius:9px;padding:14px;background:white;margin:9px 0}#plate{display:block;width:100%}#raw{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:5px}#raw div{text-align:center;font-weight:600}.crop{aspect-ratio:1;background-color:#808080;background-size:200% 300%;background-repeat:no-repeat}table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin:10px 0;width:100%}td,th{text-align:right;padding:5px;border-bottom:1px solid #e0e7ea}th:first-child,td:first-child{text-align:left}small{color:#47627a}p{margin:10px 0}#numbers{overflow:auto}hr{border:none;border-bottom:1px solid #dce6e9}#status{margin-left:auto}#raw:empty{display:none} @media(max-width:680px){body{padding:6px}#raw{grid-template-columns:1fr 1fr}nav{position:static}main{padding:3px}h1{font-size:21px}button,select{padding:4px;font-size:14px}}
</style>
<header><h1>第三章　六视图中的部件冲突</h1><div class="row"><a href="figures/steps.png">方法过程</a>　<a href="figures/parts.png">三例细节</a>　<a href="tables/pairs.csv">配对数据</a>　<a href="tables/paired.csv">置信区间</a>　<a href="README.md">实验说明</a></div></header>
<nav><select id="obj" aria-label="物体"></select><select id="seed" aria-label="种子"></select><button id="prev">← 上一组</button><button id="next">下一组 →</button><span id="status"></span></nav>
<main><a id="open"><img id="plate" alt="红框六视图对比"></a></main>
<section><div class="row"><b>逐机位查看原始输出</b>　<span class="row" id="views"></span></div>
<p id="cap"></p><div id="raw"></div><div id="links" class="row"></div><hr><div id="numbers"></div>
<small>MEt3R 比较环形相邻机位。LPIPS 比较同机位真值。二者越低越好。实拍没有配对真值，留空。图上红框供目视核对，不参与生成。举臂玩偶沿用既有三组方法，单列展示。使用键盘左右键可以切换样本。</small></section>
<script>
const set=DATASET,el=id=>document.getElementById(id),names={A:'A 无引导',F:'F 固定',J:'J 单视图',K:'K 跨视图复核',GT:'GT 真值','六视角深度':'TGS 深度'},ids=[...new Set(set.map(q=>q.id))];
el('obj').innerHTML=ids.map(id=>'<option value="'+id+'">'+set.find(q=>q.id===id).name+' · '+id+'</option>').join('');
let idx=0,view=0
function show(index,keep=false){
 idx=(index+set.length)%set.length;let q=set[idx],r=q.scores
 if(!keep)view=+q.marked[0]||1
 el('obj').value=q.id;el('seed').innerHTML=set.filter(x=>x.id===q.id).map(x=>'<option value="'+x.seed+'">种子 '+x.seed+'</option>').join('');el('seed').value=q.seed
 el('plate').src=el('open').href='figures/'+q.key+'.png';el('cap').textContent=q.caption;
 el('status').textContent=(idx+1)+' / '+set.length+'　'+(r.collection||'')
 el('links').innerHTML=Object.entries(q.imgs).map(([a,p])=>'<a href="'+p+'">'+(names[a]||a)+'</a>').join('　')
 let body=['A','F','J','K'].filter(a=>q.imgs[a]).map(a=>'<tr><td>'+names[a]+'</td>'+['met3r','lpips','overlap','err1'].map(k=>'<td>'+(r[k+'_'+a]?Number(r[k+'_'+a]).toFixed(5):'—')+'</td>').join('')+'</tr>').join('')
 el('numbers').innerHTML='<table><tr><th>组别</th><th>MEt3R ↓</th><th>LPIPS ↓</th><th>重叠比例</th><th>轮廓不支持率 ↓</th></tr>'+body+'</table>'
 el('views').innerHTML='';for(let j=1;j<=6;j++){let b=document.createElement('button');b.textContent='V'+j;b.className=j===view?'active':'';b.onclick=()=>{view=j;show(idx,true)};el('views').append(b)}
 el('raw').innerHTML=Object.entries(q.imgs).filter(([a])=>a!=='原图').map(([a,p])=>'<div><div class="crop" style="background-image:url('+p+');background-position:'+((view-1)%2*100)+'% '+(Math.floor((view-1)/2)*50)+'%"></div>'+names[a]+'</div>').join('')
 history.replaceState(null,'','#'+q.key)
}
el('prev').onclick=()=>show(idx-1);el('next').onclick=()=>show(idx+1)
el('obj').onchange=()=>show(set.findIndex(q=>q.id===el('obj').value))
el('seed').onchange=()=>show(set.findIndex(q=>q.id===el('obj').value&&q.seed===el('seed').value),true)
document.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;if(e.key==='ArrowLeft')show(idx-1);if(e.key==='ArrowRight')show(idx+1)})
show(Math.max(0,set.findIndex(q=>q.key===location.hash.slice(1))))
</script></html>"""
(root/'index.html').write_text(out.replace('DATASET',json.dumps(data,ensure_ascii=False)))
print(len(data),'plates')
