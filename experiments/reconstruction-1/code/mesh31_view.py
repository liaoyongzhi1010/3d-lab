"""Package synchronized turns of real, fixed meshes. Run after mesh31_check.py."""
import base64, json, sys
from pathlib import Path
D=Path(sys.argv[1])
template="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 3.1 · 网格结构对照</title>
<style>
*{box-sizing:border-box}body{margin:auto;background:#f4f7fa;color:#122c43;font:16px/1.6 -apple-system,"PingFang SC",sans-serif;max-width:1280px;padding:3vw}
header{display:flex;gap:18px;align-items:center;justify-content:space-between}h1{font-size:clamp(24px,3.2vw,40px);margin:4px 0 8px}
small,p,footer{color:#465c71}small{letter-spacing:.08em}nav{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 20px}
button{border:1px solid #ccd6df;cursor:pointer;background:white;color:inherit;border-radius:9px;font:inherit;padding:6px 14px}
button:hover,button[aria-pressed=true]{background:#153e59;border-color:#153e59;color:white}
section{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
figure{background:white;border:1px solid #dbe3e9;border-radius:15px;overflow:hidden;margin:0;text-align:center}
figcaption{font-size:clamp(12px,1.65vw,20px);font-weight:600;padding:13px 4px}
canvas{display:block;width:100%;touch-action:pan-y;cursor:ew-resize;background:#f7f7f7}
#box article{position:relative}.result{color:#b1263e}.ctrl{color:#036654}
#box{border:1px solid #d9e1eb;border-radius:19px;background:white;padding:16px 20px}
input{min-width:50px;flex:1;accent-color:#1e6984;cursor:ew-resize}
aside{display:flex;gap:12px;align-items:center;margin:14px 0 4px;flex-wrap:wrap}
output{font-variant-numeric:tabular-nums;min-width:43px}h2{margin:0;font-size:22px}p{margin:.4em 0 .9em}footer{font-size:13px;margin-top:14px}
@media(max-width:650px){body{padding:14px}section{gap:4px}figure{border-radius:7px}figcaption{min-height:51px}#box{padding:10px}button{padding:4px 8px;font-size:14px}aside{gap:5px}nav{gap:4px}header{display:block}}
</style><body><header><div><small>第三章　/　3.1　多视图生成与几何重建</small><h1>换个角度看重建网格</h1></div>
<small>24 个方位 · 2 个高度 · 离线对照</small></header>
<nav id="nav"></nav><div id="box"><article><h2 id="title"></h2><p id="detail"></p></article>
<section><figure><figcaption id="a"></figcaption><canvas width="320" height="320"></canvas></figure><figure>
<figcaption class="result" id="b"></figcaption><canvas width="320" height="320"></canvas></figure><figure>
<figcaption class="ctrl" id="c"></figcaption><canvas width="320" height="320"></canvas></figure></section>
<aside><button id="prev" aria-label="上一角度">←</button><input aria-label="同步调整方位角" id="turn" min="0" max="23" step="1" type="range" value="14">
<button id="next" aria-label="下一角度">→</button><output id="deg">210°</output><button id="tilt">换高度</button><button id="reset">复位</button></aside></div>
<footer id="note"></footer>
<script>
const specs=[
 ['S10','三脚凳','三条腿变成四条','观察凳底。种子 42 的无引导结果出现第四条腿。用参考六视图重建时得到三条腿。',14,0],
 ['S36','三脚盆架','盆架下多出一根支撑','避开两条腿重叠的方向，比较三维模型实际的支撑数量。',14,0],
 ['S11','五脚凳','五条腿变成六条','从下方看每条腿的落点。腿数恢复不保证位置和整体形状都正确。',18,1],
 ['G72','形状配对板','四组积木缺了两组','输入侧面只看得清两组，原始扫描有四组。参考六视图能恢复组数，底板仍有破损。',18,1],
 ['G61','环形底座','中心孔被填平','对比中心是否贯通。参考视图重建保留开孔，圆环外形仍有变形。',18,1],
 ['G71','敲桩玩具','分离的木槌和底板连在一起','原始扫描里的木槌放在底板旁。无引导重建只剩一个连通分量，底板上还有破洞。',18,1],
 ['G10','玩具马','从侧面看腿和头部','调整角度，区分被挡住的腿和网格中已经缺失或粘在一起的部分。',6,0],
 ['S10','受控实验','同一条额外的腿，只改变出现的视角','三组都由人为控制的六张渲染图重建。比较仰视图和俯视图携带错误时，网格保留了多少额外结构。',14,0]]
const files=__PAYLOAD__,el=id=>document.getElementById(id),can=[...document.querySelectorAll('canvas')]
let item=0,angle=14,high=0,image=null,drag=null
function draw(){
 el('turn').value=angle;el('deg').textContent=angle*15+'°'
 if(!image||!image.complete||!image.naturalWidth)return
 const rows=item===7?[2,3,4]:[0,1,2]
 can.forEach((c,i)=>c.getContext('2d').drawImage(image,angle*320,rows[i]*320,320,320,0,0,320,320))
}
function reload(){
 const code=specs[item][0], key=code+'-'+high
 el('tilt').textContent=high?'切到斜视':(code[0]==='S'?'看凳底':'从上方看')
 can.forEach(c=>c.getContext('2d').clearRect(0,0,320,320))
 image=new Image();image.onload=draw;image.onerror=()=>el('detail').textContent='这组网格渲染无法加载。'; image.src='data:image/jpeg;base64,'+files[key]
}
function select(i){
 item=i;const s=specs[item];angle=s[4];high=s[5]
 el('title').textContent=s[2];el('detail').textContent=s[3]
 const keys=item===7?['均为三腿','仅仰视图多一腿','仅俯视图多一腿']:['GT 原始网格','无引导重建','GT 六视图重建']
 ;['a','b','c'].forEach((k,i)=>el(k).textContent=keys[i])
 ;[...el('nav').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===item)))
 el('note').textContent='拖动网格或使用方向键同步旋转。画面来自实际三角网格的固定机位渲染。'+(item===7?'这组用于单独观察冲突的影响，未使用扩散模型。':'后两列都由 FreeSplatter-O-2DGS 重建，最右列只用于定位误差。')+(s[0][0]==='G'?' 扫描数据来自 Google Scanned Objects，CC BY 4.0。':'')
 reload()
}
specs.forEach((s,i)=>{const b=document.createElement('button');b.textContent=s[1];b.onclick=()=>select(i);el('nav').append(b)})
function go(a){angle=(a%24+24)%24;draw()}
el('prev').onclick=()=>go(angle-1);el('next').onclick=()=>go(angle+1);el('tilt').onclick=()=>{high=1-high;reload()}
el('turn').oninput=e=>go(+e.target.value);el('reset').onclick=()=>select(item)
document.onkeydown=e=>{if(e.target===el('turn'))return;if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();go(angle+(e.key==='ArrowRight'?1:-1))}}
for(const c of can){
 c.onpointerdown=e=>{drag=[e.clientX,angle];c.setPointerCapture(e.pointerId)}
 c.onpointermove=e=>{if(drag)go(drag[1]+Math.round((e.clientX-drag[0])/15))}
 c.onlostpointercapture=()=>drag=null
}
select(0)
</script></body></html>"""
data={}
for c in ['S10','S36','S11','G72','G61','G71','G10']:
    for i in [0,1]:
        key=f'{c}-{i}'
        f=D/('orbit-'+key+'.jpg')
        data[key]=base64.b64encode(f.read_bytes()).decode('ascii')
(D/'viewer.html').write_text(template.replace('__PAYLOAD__',json.dumps(data)))
