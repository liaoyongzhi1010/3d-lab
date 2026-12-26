"""Build the offline six-camera contact sheets. Only the 07 and 09 directories are needed."""
import csv, json
from pathlib import Path
base=Path('../chapter47') if Path('../chapter47').exists() else Path('../07-第三章实验总览与补充验证')
s=json.loads((base/'samples.json').read_text())
boxes=json.loads(Path('regions.json').read_text())
cases=(s['dev']+' '+s['scans']+' '+s['synth']).split()
prior=['X082','N10','N18','H05']
ids=prior+[i for i in cases if i not in prior]
scores={i:{} for i in ids}
for x in csv.DictReader(open('generated.csv',encoding='utf-8-sig')):
    scores[x['id']][x['arm']]=[float(x['met3r']),float(x['lpips']),int(x['seed'])]
for i in ids:
    assert set(scores[i])==set('AFOR'+('UG' if i in prior else ''))
    for arm in ['input','raw','GT','A','F','O','R','R_d','O_d']+(['U','G'] if i in prior else []):
        assert ((base/'raw' if arm in ('input','raw','GT','A','F') else Path('outputs'))/i/(arm+'.png')).is_file()
data=json.dumps(dict(names=s['names'],scores=scores,boxes=boxes,ids=ids),ensure_ascii=False)
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · 高斯校正六视图</title>
<style>body{margin:0 auto;max-width:1530px;background:#f2f5f8;color:#142e46;font:15px/1.5 system-ui,sans-serif}header{padding:12px 20px}h1{font-size:24px;margin:4px 0}p{margin:6px 0}nav{position:sticky;top:0;z-index:2;padding:10px 20px;background:#16344e;color:white;display:flex;gap:12px;align-items:center;flex-wrap:wrap}button,select{font:inherit;padding:4px 8px;border-radius:5px;border:0;color:#142e46;background:white}a{color:#06639d}.row{display:grid;gap:3px;grid-template-columns:145px repeat(6,minmax(0,1fr));margin:4px 0;align-items:center}.cell{position:relative;display:block;aspect-ratio:1;background-color:#162e44;background-size:200% 300%;background-repeat:no-repeat}.cell i{position:absolute;border:2px solid #fc1d31;outline:1px solid white;box-sizing:border-box}.hide i{display:none}b,small{display:block}small{font-size:13px;font-variant-numeric:tabular-nums;color:#415a72}main{overflow:auto;padding:0 12px 26px}.sheet{min-width:900px}.label{padding:4px}.cols{color:#627991;text-align:center}.original{width:110px;float:left;background:#808080;margin:0 18px 0 0}section{padding:14px 22px;min-height:112px;background:white}.zoom .sheet{width:2085px}</style>
<header><h1>同一张输入，六个视角能否相互解释？</h1>
<p>26 例高斯不透明度校正　/　4 例 ControlNet 试验　 ·　 <a href="summary.csv">均值表</a>　<a href="paired.csv">配对结果</a>　<a href="figures/zoom.png">局部放大</a>　<a href="figures/control.png">控制层对照</a></p></header>
<nav><button id="prev">上一个</button><select id="pick"></select><button id="next">下一个</button>
<label><input type="checkbox" id="rects" checked> 核查红框</label><label><input id="depth" type="checkbox"> 展开三组深度</label><label><input id="zoom" type="checkbox"> 原始尺寸</label></nav>
<section id="detail"></section><main id="gallery"></main>
<script>
const {ids,names,scores,boxes}=DATASET, el=id=>document.getElementById(id), select=el('pick');
const base=decodeURIComponent(location.pathname).includes('/09-三维高斯校正-26例对比/')?'../07-第三章实验总览与补充验证/raw/':'../chapter47/raw/';
const methods={raw:'TGS 深度',O_d:'衰减后深度',R_d:'优化后深度',A:'无引导 A',F:'固定深度 F',O:'直接衰减 O',R:'轮廓约束 R',U:'均匀减弱 U',G:'局部减弱 G',GT:'真实值 GT'};
ids.forEach((id,j)=>select.add(new Option((j+1)+' / 26　'+id+' · '+names[id],id)));
if(ids.includes(location.hash.slice(1)))select.value=location.hash.slice(1);
const notes={X082:'看 V2 和 V5 的整排立柱。A 为 5 / 4，F、O、U、G 均为 6 / 7，GT 为 6 / 6。R 还有分叉。',N10:'V5 的无引导图可以辨出五个灯头，引导后中间仍粘连。分数下降未必代表缝隙恢复。',H05:'比较 V1 与 V5 中手的位置。固定深度已经恢复举手。',N18:'重点看 V1 和 V5，检查相邻立柱是否接触。',N15:'O 触发轮廓保护，保留了原高斯和 F 输出。',X214:'注意 V2 蹄部的遮挡与融合。',X162:'O 相对 F 的 MEt3R 改善最大，仍不及 A。'};
function show(){
const id=select.value, v=scores[id], root=base+id+'/';
el('detail').innerHTML='<a href="'+root+'input.png"><img class="original" alt="输入" src="'+root+'input.png"></a><b>'+names[id]+' · '+id+'　种子 '+v.A[2]+'</b><p>'+(notes[id]||'先判断是否存在可见性冲突，再对照同机位真值。')+'</p><small>红框仅标注核查区域。指标为物体六视图均值，均越低越好。点击任一小图查看原始六图。</small>';
let h='<div class="sheet"><div class="row cols"><b>方法</b>'+[1,2,3,4,5,6].map(k=>'<b>V'+k+'</b>').join('')+'</div>';
for(let [k,name] of Object.entries(methods)){
const dep=k==='raw'||k.endsWith('_d');
if(dep&&!el('depth').checked||!dep&&!v[k]&&k!=='GT')continue;
const url=(['raw','A','F','GT'].includes(k)?root:'outputs/'+id+'/')+k+'.png';
h+='<div class="row"><div class="label"><b>'+name+'</b>'+(v[k]?'<small>MEt3R '+v[k][0].toFixed(5)+'<br>LPIPS '+v[k][1].toFixed(5)+'</small>':'')+'</div>';
for(let j=0;j<6;j++){
let b=boxes[id]?.[j+1];
h+='<a aria-label="'+id+' '+name+' V'+(j+1)+'" class="cell" target="_blank" href="'+url+'" style="background-image:url('+url+');background-position:'+j%2*100+'% '+Math.floor(j/2)*50+'%">'+(b?'<i style="left:'+b[0]/3.2+'%;top:'+b[1]/3.2+'%;width:'+b[2]/3.2+'%;height:'+b[3]/3.2+'%"></i>':'')+'</a>'}
h+='</div>'}
el('gallery').innerHTML=h+'</div>';
el('gallery').className=(el('rects').checked?'':'hide ')+(el('zoom').checked?'zoom':'');
}
select.onchange=show;
for(const k of ['rects','depth','zoom'])el(k).onchange=show;
for(const [id,n] of [['prev',-1],['next',1]])el(id).onclick=()=>{select.selectedIndex=(select.selectedIndex+n+ids.length)%ids.length;show()};
show();
</script></html>"""
Path('index.html').write_text(html.replace('DATASET',data))
