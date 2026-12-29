"""Self-contained local comparison; raw pixels stay out of the Git repository."""
from choice_eval import *
from choice_panel import TITLES
from PIL import Image
import base64,io,sys

def uri(arr):
    f=io.BytesIO()
    Image.fromarray(arr).save(f,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()

def run(methods):
    out=BASE/'tables'/'_'.join(methods)
    payload={'methods':methods,'items':{},'titles':TITLES,'rows':list(csv.DictReader((out/'scenes.csv').open())),
             'means':list(csv.DictReader((out/'means.csv').open()))}
    frozen=json.loads((dest/'frozen.json').read_text())['records']
    meta={r['name']:r for r in frozen if r['tag']=='high'}
    manifest=json.loads((out/'manifest.json').read_text())
    for i,t in enumerate(islice(trials(),6)):
        name=t['name']
        frames,masks,ids=load_scene(t,meta[name],methods)
        assert ids['sha256']==manifest['scenes'][i]['sha256']
        images={k:uri(img[VALID]) for k,img in frames.items()}
        cls=np.zeros((310,512,4),dtype='uint8')
        for k,p in [('visible',[54,178,149,73]),('edge',[232,144,20,145]),('new',[139,93,237,130])]:
            cls[masks[k]]=p
        images['mask']=uri(cls)
        title,desc,x,y=FOCUS[name]
        payload['items'][name]=dict(title=title,desc=desc,x=x,y=y-TOP,angle=round(t['angle'],2),images=images)
    (out/'compare.html').write_text(HTML.replace('PAYLOAD',json.dumps(payload,ensure_ascii=False)))

HTML="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>20° 新视角 · 六景生成质量核验</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1190px;background:#f3f5f9;color:#15354a;font:15px/1.6 system-ui,sans-serif;padding:22px}
h1{font-size:clamp(22px,3vw,30px);margin:6px 0}h2{font-size:19px;margin:12px 0}p{margin:5px 0 10px;color:#546d80}
small{letter-spacing:.1em;color:#106c60;font-weight:700}section{background:white;border:1px solid #dce5ec;border-radius:12px;padding:15px;margin:12px 0}
button,select{font:inherit;color:inherit;background:white;border:1px solid #c8d5df;border-radius:7px;padding:6px 11px;cursor:pointer}
nav,header{display:flex;align-items:center;gap:7px;flex-wrap:wrap}nav{margin-top:14px}button[aria-pressed=true]{background:#15354a;color:white;border-color:#15354a}
header{justify-content:space-between}#compare{margin:auto;position:relative;overflow:hidden;max-width:1024px;background:#e3eaf3;aspect-ratio:512/310;touch-action:none;cursor:ew-resize}
#compare img,#ring,#vline{position:absolute;inset:0;width:100%;height:100%;user-select:none;pointer-events:none}
#ring{border:2px solid #f12236}#vline{width:2px;background:#fff;box-shadow:0 0 4px #15354a}
input{accent-color:#12695f}#slider{width:min(100%,1024px);display:block;margin:10px auto}
#zooms{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(185px,100%),1fr));gap:8px;text-align:center;font-weight:600}
canvas{margin-top:4px;width:100%;display:block}table{width:100%;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:right}
td,th{padding:7px 11px;border-bottom:1px solid #e6edf1}th:first-child,td:first-child{text-align:left}th{color:#567086;font-weight:500}
b{color:#076958}#sc{overflow:auto}@media(max-width:620px){body{padding:9px}section{padding:9px}#zooms{grid-template-columns:1fr 1fr}nav button{font-size:13px}}
</style>
<small>第四章　 /　生成监督核验　 /　开发集</small><h1>转过 20° 后，缺失的结构补出来了吗？</h1>
<p>单张真实首帧输入 · 同机位共同视野 512 × 310 · 生成结果直接比较 · 尚未优化高斯</p>
<nav id="nav"></nav><section>
<header><h2 id="title"></h2><div><label>左侧 <select id="left"></select></label>　<label>右侧 <select id="right"></select></label></div></header>
<div id="compare"><img id="rightImg" alt="右图"><img id="leftImg" alt="左图"><img id="tint" hidden alt="区域分布"><div id="ring"></div><div id="vline"></div></div>
<input type="range" id="slider" min="0" max="100" value="50" aria-label="调整左右画面比例">
<header><label><input id="show" type="checkbox" checked> 红框位置</label><label><input id="msk" type="checkbox"> 叠加区域　<span style="color:#007961">可见</span> / <span style="color:#986000">边界</span> / <span style="color:#8046cc">新显露</span></label></header>
<h2 id="focus"></h2><div id="zooms"></div></section>
<section><header><h2>区域指标</h2><div><select id="set"><option value="one">当前场景</option><option value="all">六景均值</option></select>
<select id="reg"><option value="new">新显露内部</option><option value="visible">可见内部</option><option value="edge">边界</option><option value="all">全图</option></select></div></header><div id="sc"></div>
<p>统计覆盖整个选定区域。红框只用于观察细节。新显露内部的召回率统计实拍中被 Flash3D 漏掉的轮廓，有多少被生成图新增轮廓匹配。容差 2 像素，明暗方向差不超过 30°。LPIPS 按区域汇总空间响应，邻域信息会跨越边界。</p></section>
<script>
const data=PAYLOAD;
const el=k=>document.getElementById(k),keys=Object.keys(data.items),methods=data.methods;
let which=keys.includes('030')?'030':keys[0];
for(let n of ['102','123','038','030','078','013']){let b=document.createElement('button'); b.textContent=n+' '+data.items[n].title;b.dataset.id=n;b.onclick=()=>{which=n;scene()};el('nav').append(b)}
for(let id of ['left','right'])for(let m of [...methods,'gt'])el(id).add(new Option(data.titles[m],m));
el('left').value=methods.at(-1);el('right').value='gt';
function refresh(){let i=data.items[which];for(let k of ['left','right'])el(k+'Img').src=i.images[el(k).value];el('tint').src=i.images.mask;el('tint').hidden=!el('msk').checked;el('ring').hidden=!el('show').checked}
function slide(){let s=el('slider').value;el('leftImg').style.clipPath='inset(0 '+(100-s)+'% 0 0)';el('vline').style.left=s+'%'}
function move(e){let r=el('compare').getBoundingClientRect();el('slider').value=100*(e.clientX-r.left)/r.width;slide()}
el('compare').onpointerdown=e=>{e.preventDefault();el('compare').setPointerCapture(e.pointerId);move(e)};
el('compare').onpointermove=e=>{if(el('compare').hasPointerCapture(e.pointerId))move(e)};el('slider').oninput=slide;
for(let k of ['left','right','msk','show'])el(k).onchange=refresh;
function stats(){const r=el('reg').value,bulk=el('set').value=='all';
let rows=(bulk?data.means:data.rows).filter(x=>x.region==r&&(bulk||x.name==which));
let fs=['psnr','ssim','lpips'];if(r=='new')fs.push('recall');
let content='<table><tr><th>方法</th><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS ↓</th>'+(r=='new'?'<th>缺失轮廓召回 ↑</th>':'')+'</tr>';
for(let row of rows){content+='<tr><td>'+data.titles[row.method]+'</td>';for(let f of fs){
let v=Number(row[f]),best=(f=='lpips'?Math.min:Math.max)(...rows.map(k=>Number(k[f])));
let s=f=='recall'?(100*v).toFixed(2)+'%':v.toFixed(f=='psnr'?2:4);
content+='<td>'+(v==best?'<b>'+s+'</b>':s)+'</td>'}content+='</tr>'}
el('sc').innerHTML=content+'</table>'}
function scene(){
let i=data.items[which];for(let b of el('nav').children)b.setAttribute('aria-pressed',b.dataset.id==which);
el('title').textContent=i.title+'　'+i.angle+'°';el('focus').textContent=i.desc+'　/　同位置放大';
Object.assign(el('ring').style,{left:i.x/512*100+'%',top:i.y/310*100+'%',width:200/512*100+'%',height:124/310*100+'%'});
el('zooms').replaceChildren();for(let k of [...methods,'gt']){
let fig=document.createElement('div'),c=document.createElement('canvas'),img=new Image();
c.width=400;c.height=248;img.onload=()=>c.getContext('2d').drawImage(img,i.x,i.y,200,124,0,0,400,248);img.src=i.images[k];
fig.textContent=data.titles[k];fig.append(c);el('zooms').append(fig)}
refresh();slide();stats()}
el('reg').onchange=stats;el('set').onchange=stats;scene();
</script></html>"""
if __name__=='__main__':run(sys.argv[1:])
