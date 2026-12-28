"""Offline, provenance-aware full-resolution viewer. All plots use original file pixels."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
items=read(root/'atlas.json')
labeled={x['id'] for x in items}
items += [dict(id=i,name='拓展输入',v=[],notes='保留原图供复核，不按成功例计数。') for i in read(root/'ids.json') if i not in labeled]
for x in items:
    d=root/'cases'/x['id']
    s=read(d/'source.json')
    x.update(scale=s['scale'],seed=s['seed'],arms=[m for m in ['D','A','F','K','prior','supported','robust','GT'] if (d/(m+'.png')).is_file()])
    x['score']={}
    for m in x['arms']:
        if (d/(m+'-score.json')).exists():
            r=read(d/(m+'-score.json'))
            x['score'][m]=' · '.join(f"{k} {sum(r[k])/6:.4f}" for k in ['met3r','lpips'])
page="""<!doctype html><html lang=zh-CN><meta charset=utf-8><title>第三章 · 六视图核对</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#173847;font:16px/1.5 system-ui,sans-serif}
main{max-width:1650px;margin:auto;padding:20px 25px}h1{font-size:24px}p{margin:6px 0}a{color:#086c67}
header{position:sticky;top:0;z-index:3;background:#113547;color:white;padding:12px 20px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header a{color:#cfebe0} select,button{background:white;border:1px solid #dfedec;padding:7px 10px;border-radius:5px;font:inherit;color:#103948}
button,select{cursor:pointer}.top{display:flex;gap:20px;align-items:center;background:white;padding:12px}
#thumb{background:#808080;width:135px}#deck{margin:14px 0;overflow:auto}.line{display:grid;grid-template-columns:172px repeat(6,minmax(100px,1fr));gap:4px;margin-bottom:4px;align-items:center}
.label{font-weight:650;font-size:15px}.label span{display:block;font-size:12px;font-weight:400;color:#345}.tile{position:relative;background:#808080;aspect-ratio:1;overflow:hidden}
.tile img{position:absolute;width:200%;height:300%}.box{position:absolute;border:2px dashed #f21b2e;box-shadow:0 0 0 1px #fffa}
#t{margin:0 0 8px;font-size:22px}.camera{text-align:center;font-weight:bold}.link{color:#08776f}.note{font-size:14px;color:#4a6370}
</style><header><strong>第三章　六视图核对</strong><button id=prev>←</button><select id=sel></select><button id=next>→</button><label><input type=checkbox checked id=marks> 红框</label><label><input type=checkbox checked id=more> 查看重渲染</label><a href="atlas.pdf">30 例对照图册</a></header>
<main><div class=top><a id=src><img id=thumb></a><div><h1 id=t></h1><p id=desc></p><p class=note id=meta></p><p class=note>红框表示核对区域。单击任一图像打开无标记原图。按左右键依次查看。</p></div></div>
<div id=deck></div><p>前 30 项有人工判读。49 个输入按图像文件去重，同设计不同朝向可重复出现。</p>
<p class=note>直接生成由 Zero123++ 完成。共享几何探索使用 TRELLIS 高斯和独立的重渲染器，几何种子固定为 42。数值均按六视图平均，越小越好。未评测的列不填分数。</p></main>
<script>const items=DATA_JSON;
const el=s=>document.getElementById(s),sel=el('sel'),names={A:'无引导',F:'固定深度',K:'跨视图复核',D:'TGS 深度条件',GT:'同机位真值',prior:'高斯直接渲染',supported:'轮廓复核重渲染',robust:'轮廓与颜色重渲染'}
sel.innerHTML=items.map((x,i)=>'<option value="'+i+'">'+(i+1)+' / '+items.length+'　'+x.id+'　'+x.name+'</option>').join('')
function show(){
 const i=+sel.value,x=items[i],dir='cases/'+x.id+'/'
 el('thumb').src=el('src').href=dir+'input.png'
 el('t').textContent=x.name+' · '+x.id
 el('meta').textContent='扩散种子 '+x.seed+'　固定引导 '+x.scale+'　36 步'
 el('desc').textContent=x.notes
 let html='<div class=line><b>原始机位</b>'+[1,2,3,4,5,6].map(j=>'<div class=camera style="color:'+(x.v.includes(j)?'#bd362f':'#254451')+'">V'+j+'</div>').join('')+'</div>'
 for(const a of x.arms){
   if(!el('more').checked&&['prior','robust','supported'].includes(a))continue
   html+='<div class=line><div class=label>'+names[a]+'<span>'+(x.desc?.[{A:0,F:1,K:2,GT:3}[a]]||'')+'</span><span>'+(x.score[a]||'')+'</span></div>'
   for(let j=0;j<6;j++){
    const file=dir+a+'.png',b=x.boxes?.[x.v.indexOf(j+1)]
    html+='<a class=tile href="'+file+'" target="_blank"><img alt="'+a+' V'+(j+1)+'" style="top:'+(-100*Math.floor(j/2))+'%;left:'+(-100*(j%2))+'%" src="'+file+'">'
    if(b&&el('marks').checked)html+='<div class=box style="left:'+b[0]/3.2+'%;top:'+b[1]/3.2+'%;width:'+b[2]/3.2+'%;height:'+b[3]/3.2+'%"></div>'
    html+='</a>'
   }html+='</div>'
 }el('deck').innerHTML=html
 location.hash=x.id
}
function change(d){sel.value=(+sel.value+d+items.length)%items.length;show()}
el('prev').onclick=()=>change(-1);el('next').onclick=()=>change(1)
onkeydown=e=>{if(e.key=='ArrowRight'||e.key=='ArrowLeft'){e.preventDefault();change(e.key=='ArrowRight'?1:-1)}}
sel.onchange=el('more').onchange=el('marks').onchange=show
sel.value=Math.max(0,items.findIndex(i=>i.id==location.hash.slice(1)));show()
</script></html>"""
(root/'index.html').write_text(page.replace('DATA_JSON',json.dumps(items,ensure_ascii=False))+'\n')
