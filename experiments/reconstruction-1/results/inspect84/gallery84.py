"""Create gallery/index.html with a local, lossless A/F comparison library.

Run python3 -B inspect84/gallery84.py from the archive machine. This builder
needs examples84.py and Pillow with WebP support. The result needs no server,
no package installation and no connection. Copy the whole gallery directory.
"""
import hashlib
import json
from pathlib import Path
from PIL import Image
import examples84 as ex

ROOT = Path(__file__).resolve().parent / 'gallery'
IMAGES = ROOT / 'images'
FIELDS = {'V': ('met3r', 'lpips', 'iou'), 'N': ('iou', 'lpips', 'psnr')}


def save_strip(frames, name):
    assert len(frames) == 6 and all(f.size == (320, 320) and f.mode == 'RGB' for f in frames)
    strip = Image.new('RGB', (1920, 320))
    for i, frame in enumerate(frames):
        strip.paste(frame, (320*i, 0))
    out = IMAGES / (name + '.webp')
    raw = strip.tobytes()
    if not out.exists() or Image.open(out).convert('RGB').tobytes() != raw:
        strip.save(out, lossless=True, method=3)
    with Image.open(out) as saved:
        if saved.size != strip.size or saved.convert('RGB').tobytes() != raw:
            raise ValueError('Lossless round trip failed for ' + name)
    return hashlib.sha256(raw).hexdigest()


def build_assets():
    IMAGES.mkdir(parents=True, exist_ok=True)
    tables = {'V': ex.scores('rgb'), 'N': ex.scores('geo')}
    keys = sorted({k for k, arm in tables['V']}, key=lambda k: (k.split('-')[0], int(k.split('-')[1])))
    assert len(keys) == 78 and len({k.split('-')[0] for k in keys}) == 26
    assert all(set(t) == {(k, a) for k in keys for a in ('A', 'F')} for t in tables.values())
    cases, obj_sources, file_hashes = [], {}, {}
    for key in keys:
        oid, seed = key.split('-')
        base = tables['V'][key, 'A']
        src = ex.DATA / 'compare' / key / 'input.png'
        identity = (ex.sha(src), ex.sha(src.with_name('GT.png')))
        if oid in obj_sources:
            assert obj_sources[oid] == identity
        else:
            obj_sources[oid] = identity
            out = IMAGES / f'{oid}.png'
            out.write_bytes(src.read_bytes())
            assert ex.sha(out) == identity[0]
        row = dict(id=oid, key=key, seed=int(seed), name=base['label'], group=base['group'], input_sha256=identity[0])
        for stage, table in tables.items():
            _, grids, source = ex.sources(key, stage == 'N', table)
            row[stage] = {'sources': source}
            for index, arm in enumerate(ex.ARMS):
                name = f'{oid if arm == "GT" else key}-{stage}-{arm}'
                if arm != 'GT':
                    record = table[key, arm]
                    assert record['id'] == oid and record['group'] == base['group'] and record['label'] == base['label']
                    row[stage][arm] = [float(record[field]) for field in FIELDS[stage]]
                if name not in file_hashes:
                    file_hashes[name] = save_strip(grids[index], name)
        cases.append(row)
    assert len(file_hashes) == 364
    manifest = dict(fields=FIELDS, pairs=cases, strip_rgb_sha256=file_hashes)
    (ROOT/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print(f'Validated {len(cases)} pairs, {len(obj_sources)} original inputs, {len(file_hashes)} lossless strips.')
    return cases


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' file: data:; base-uri 'none'; connect-src 'none'">
<title>第三章 · 无引导与固定深度引导对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#19354b;font:15px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1510px;margin:auto;padding:23px clamp(10px,2.6vw,40px) 48px}
header,nav,.line,.top,.tabs{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
header{margin-bottom:16px}h1,h2,h3,p{margin:0}h1{font-size:clamp(21px,2.3vw,32px);letter-spacing:.015em}
h2{font-size:22px}h3{font-size:18px}small,.note,.sub,label{font-size:13px;color:#536b79}b{font-weight:650}
.prefix{font-size:13px;letter-spacing:.08em;color:#076b62;font-weight:700}
button,select{cursor:pointer;font:inherit;height:38px;background:white;color:#14344c;border:1px solid #bfcfd8;border-radius:7px;padding:0 11px;min-width:0}
button:disabled{opacity:.4;cursor:default}button:not(:disabled):hover,select:hover{border-color:#188379;background:#f5faf9}
button:focus-visible,select:focus-visible{outline:3px solid #16877f;outline-offset:2px}
.card{background:white;border-radius:13px;border:1px solid #d9e3e8;padding:16px 19px;margin:0 0 14px}
.filters{display:grid;grid-template-columns:1.4fr .78fr 1.25fr 1fr 1fr auto;gap:12px;align-items:end}
select{display:block;width:100%;font-size:15px;margin-top:4px}
nav{margin-top:14px;padding-top:14px;border-top:1px solid #e2ebee;display:grid;grid-template-columns:auto 1fr auto auto auto}
nav select{margin:0;background:#f6f9fa}#counter{font-weight:650;white-space:nowrap;color:#006d62}
.primary,.primary:hover:not(:disabled){background:#086b61;border-color:#086b61;color:white}
.primary:hover:not(:disabled){background:#00554c}
.top{justify-content:flex-start;margin-bottom:12px}
.overview{display:grid;grid-template-columns:149px minmax(0,1fr);gap:20px;align-items:center}
.input{padding:0;background:#e9f0f3;border:0;width:100%;height:auto;display:block;position:relative;overflow:hidden}
.input img{display:block;width:100%;height:auto}
.input span{position:absolute;bottom:0;left:0;background:#ffffffdb;font-size:12px;padding:2px 7px;color:#19354b}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;min-width:650px}
th,td{text-align:right;padding:5px 9px;white-space:nowrap;border-bottom:1px solid #e1ebef;line-height:1.42}
th{font-size:13px;font-weight:600;background:#f0f4f7}th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:0}.good{color:#006554}.loss{color:#984606}.v{color:#244f98}.n{color:#006b5d}
th.head{text-align:center;color:#214b83;background:#eaf1fb}th.head.n{color:#006b5d;background:#e6f4f1}
.note{margin-top:9px}.sub b{color:#30495e}
.strip{display:grid;grid-template-columns:92px minmax(0,1fr);align-items:stretch;gap:4px;margin-top:4px}
.frames{display:grid;grid-template-columns:repeat(6,1fr);gap:3px}
.angle{font-size:13px;color:#526d7c;text-align:center;font-weight:600}
.rowname{display:flex;flex-direction:column;align-items:center;justify-content:center;border-radius:5px;background:#edf4fc;color:#214b83;font-size:14px}
.rowname.F{background:#e5f5f1;color:#00665a}.rowname.GT{background:#f0f4f7;color:#40596a}.rowname b{font-size:21px}
.tile{border:none;padding:0;width:100%;height:auto;aspect-ratio:1;position:relative;display:block;border-radius:0;overflow:hidden;cursor:zoom-in;background:#7f7f7f}
.tile img,.frame img{width:600%;height:100%;display:block;max-width:none;position:absolute;top:0}
.tile:hover{outline:3px solid #ffdd8c;outline-offset:-3px;z-index:1}
.tile:focus-visible{z-index:1}.line{margin-bottom:7px}.line button{height:33px;font-size:14px}
.chips{display:flex;gap:6px}.chips button{font-size:14px;height:31px}
.on{background:#18374c;color:white;border-color:#18374c}
.on:hover:not(:disabled){background:#1d4d69;color:white;border-color:#1d4d69}
.tag{padding:3px 10px;border-radius:6px;font-weight:650;font-size:13px;color:#3d5b6c;background:#ecf1f4}
dialog{padding:19px;border:none;border-radius:14px;width:min(96vw,1220px);color:inherit;max-height:96vh}
dialog::backdrop{background:#0a2032c9}
.detail{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;text-align:center}
.frame{overflow:hidden;position:relative;width:100%;aspect-ratio:1;margin-top:6px}
.full{width:min(640px,100%);display:block;background:#e7eef1;margin:auto}
footer{margin-top:13px;line-height:1.9}a{color:#00665a}
#empty{padding:36px;text-align:center}*[hidden]{display:none!important}
@media(max-width:1030px){.filters{grid-template-columns:1fr 1fr 1fr}.overview{grid-template-columns:120px minmax(0,1fr);gap:12px}.strip{grid-template-columns:68px minmax(0,1fr)}}
@media(max-width:760px){
main{padding-top:14px}.card{padding:12px 10px}.filters{grid-template-columns:1fr 1fr;gap:8px}
nav{grid-template-columns:auto 1fr auto auto;gap:8px}nav select{grid-row:1;grid-column:1/-1}nav .sub{display:none}
#counter{grid-column:1/3}.overview{grid-template-columns:1fr}.input{width:136px}
.strip{grid-template-columns:38px minmax(0,1fr);gap:2px}.frames{gap:2px}.rowname b{font-size:15px}.rowname span{display:none}
.detail{grid-template-columns:repeat(3,minmax(0,1fr));font-size:12px}.line{gap:6px}.sub{font-size:12px}
}
@media(max-width:610px){.detail{grid-template-columns:1fr}.frame{max-width:265px;margin:2px auto 8px}}
</style>
</head>
<body>
<main>
<header><div><p class="prefix">第三章　/　实验图像核验</p><h1>无引导与固定深度引导对照</h1></div>
<p class="sub"><b>26</b> 个物体　<b>78</b> 对结果　每对使用相同的输入和种子</p></header>
<noscript>请在浏览器中启用 JavaScript，保留 images 目录与本页的相对位置。</noscript>
<section class="card">
<div class="filters">
<label>物体<select id="obj"><option value="">全部物体</option><option value="GSO">GSO 扫描物体</option><option value="synthetic">合成物体</option></select></label>
<label>随机种子<select id="seed"><option value="">全部种子</option></select></label>
<label>比较指标<select id="metric"></select></label>
<label>按指标筛选<select id="judge"><option value="">全部结果</option><option value="better">F 更好</option><option value="worse">F 更差</option><option value="tie">两者相同</option></select></label>
<label>排序<select id="sort"><option value="">物体编号</option><option value="more">改善最大优先</option><option value="less">退化最大优先</option><option value="a">A 最差优先</option><option value="f">F 最差优先</option></select></label>
<button id="reset">重置</button>
</div>
<nav><span id="counter" aria-live="polite"></span><select id="pick" aria-label="选择当前结果"></select><span class="sub">← → 切换</span><button id="prev">上一组</button><button class="primary" id="next">下一组</button></nav>
</section>
<div id="empty" class="card" hidden>没有符合条件的结果。可放宽筛选条件，或点击“重置”。</div>
<section id="viewer">
<div class="card">
<div class="line"><div class="top" style="margin:0"><h2 id="title"></h2><span class="tag" id="tag"></span><span class="tag" id="num"></span></div>
<div class="chips"><button id="both" class="on">全流程</button><button id="onlyV">仅生成</button><button id="onlyN">仅重建</button></div></div>
<div class="overview"><button class="input" id="input"><img id="original" alt="输入原图"><span>查看原图</span></button>
<div class="scroll"><table><thead><tr><th></th><th class="head" colspan="3">生成六视图</th><th class="head n" colspan="3">GeoLRM 新机位</th></tr>
<tr><th>方法</th><th>MEt3R ↓</th><th>LPIPS ↓</th><th>IoU ↑</th><th>IoU ↑</th><th>LPIPS ↓</th><th>PSNR ↑ · dB</th></tr></thead><tbody id="numbers"></tbody></table></div></div>
<p class="note">表中差值为 F − A。<b class="good">绿色表示改善</b>，<b class="loss">棕色表示退化</b>。筛选和排序使用未舍入数值。MEt3R 衡量视图间一致性，其他指标对照同机位真值。局部结构仍需结合图像判断。</p>
</div>
<section id="V" class="card"></section>
<section id="N" class="card"></section>
</section>
<footer class="sub">
<p>A 使用 Zero123++ 无深度引导，F 加入 TGS 预测的共享几何和强度 0.75 的深度控制。两组均用 GeoLRM 重建。GT 仅用于评价。</p>
<p>V1 至 V6 与 N1 至 N6 是两组不同的机位。点击任意视图放大同列的 A、F 和 GT。原始输入为 640 × 640，每格保留完整的 320 × 320 像素。X174 的三个种子为 123、2026、2718，其余物体为 42、123、2026。</p>
<a href="manifest.json" download>下载逐项数值和图像校验记录</a>
</footer></main>
<dialog id="modal" aria-labelledby="detailTitle">
<div class="line"><h3 id="detailTitle"></h3><div class="chips"><button id="left">上一视角</button><button id="right">下一视角</button><button id="close">关闭</button></div></div>
<div id="zoom"></div></dialog>
<script>
const rows=__RECORDS__;
const $=id=>document.getElementById(id);
const names=['生成 · MEt3R ↓','生成 · LPIPS ↓','生成 · IoU ↑','重建 · IoU ↑','重建 · LPIPS ↓','重建 · PSNR ↑'];
const directions=[-1,-1,1,1,-1,1];
const methods=['A','F','GT'], labels=['无引导','固定深度','同机位真值'];
const stageName={V:'生成六视图',N:'GeoLRM 新机位'};
const metrics=(r,a)=>r.V[a].concat(r.N[a]);
const difference=(r,k)=>(metrics(r,'F')[k]-metrics(r,'A')[k])*directions[k];
const add=(id,v,s)=>$(id).add(new Option(s,v));
const cat=r=>r.group==='GSO'?'GSO 扫描物体':'合成物体';
let current=null, choices=[], index=-1, stage='V', angle=0;
for(const r of new Map(rows.map(r=>[r.id,r])).values())add('obj',r.id,r.id+' · '+r.name);
for(const seed of Array.from(new Set(rows.map(r=>r.seed))).sort((a,b)=>a-b))add('seed',seed,seed);
names.forEach((s,k)=>add('metric',k,s));
function filter(wish){
 const obj=$('obj').value, seed=$('seed').value, k=Number($('metric').value), test=$('judge').value, sort=$('sort').value;
 choices=rows.filter(r=>{
   if(obj && r.id!==obj && r.group!==obj)return false;
   if(seed && Number(seed)!==r.seed)return false;
   const gain=difference(r,k);
   return !test || (test==='better'?gain>0:test==='worse'?gain<0:gain===0);
 });
 if(sort==='more'||sort==='less')choices.sort((a,b)=>(difference(a,k)-difference(b,k))*(sort==='more'?-1:1));
 if(sort==='a'||sort==='f'){
   const m=sort.toUpperCase();
   choices.sort((a,b)=>(metrics(a,m)[k]-metrics(b,m)[k])*directions[k]);
 }
 $('pick').replaceChildren();
 choices.forEach((r,i)=>add('pick',i,r.id+'  ·  '+r.name+'   /   种子 '+r.seed+'   /   '+names[k]+'    '+metrics(r,'A')[k].toFixed(4)+' → '+metrics(r,'F')[k].toFixed(4)));
 select(Math.max(0,choices.findIndex(r=>r.key===wish)));
}
function select(i){
 index=choices.length?Math.max(0,Math.min(i,choices.length-1)):-1;
 current=choices[index]||null;
 $('empty').hidden=!!current; $('viewer').hidden=!current;
 $('counter').textContent=(index+1)+' / '+choices.length+' 组';
 $('pick').disabled=!current; $('prev').disabled=index<1; $('next').disabled=index+1>=choices.length;
 if(!current)return;
 $('pick').selectedIndex=index;
 $('title').textContent=current.id+'　'+current.name;
 $('tag').textContent=cat(current); $('num').textContent='种子 '+current.seed;
 $('original').src='images/'+current.id+'.png';
 const A=metrics(current,'A'),F=metrics(current,'F');
 $('numbers').innerHTML=[A,F,F.map((v,i)=>v-A[i])].map((arr,j)=>
   '<tr><td>'+['<b class="v">A　无引导</b>','<b class="n">F　固定深度</b>','F − A'][j]+'</td>'+arr.map((v,k)=>{
    const good=v*directions[k],cl=j!==2?'':good>0?'good':good<0?'loss':'';
    return '<td class="'+cl+'" title="'+v+'">'+(j===2&&v>0?'+':'')+v.toFixed(k===5?2:4)+'</td>';
   }).join('')+'</tr>').join('');
 for(const s of ['V','N'])drawStage(s);
 try{ history.replaceState(null,'','#'+current.key); }catch(e){ /* file URLs can block history writes */ }
}
function crop(s,m,i){
 const prefix=m==='GT'?current.id:current.key;
 return '<img draggable="false" alt="'+m+' '+s+(i+1)+'" src="images/'+prefix+'-'+s+'-'+m+'.webp" style="left:'+(-100*i)+'%">';
}
function drawStage(s){
 const nums=[0,1,2,3,4,5];
 const buttons=methods.map((m,j)=>'<div class="strip"><div class="rowname '+m+'"><b>'+m+'</b><span>'+labels[j]+'</span></div><div class="frames">'+
   nums.map(i=>'<button class="tile" data-idx="'+i+'" aria-label="放大 '+m+' '+s+(i+1)+'">'+crop(s,m,i)+'</button>').join('')+'</div></div>').join('');
 $(s).innerHTML='<div class="line"><h3>'+stageName[s]+'</h3><span class="sub">'+(s==='V'?'Zero123++　·　六张联合生成':'GeoLRM　·　六个新机位渲染')+'　/　点击任意一格放大同一机位</span></div>'+
   '<div class="strip"><div></div><div class="frames">'+nums.map(i=>'<span class="angle">'+s+(i+1)+'</span>').join('')+'</div></div>'+buttons;
}
function zoom(s,i){
 stage=s; angle=(i+6)%6;
 $('left').hidden=$('right').hidden=!s;
 $('detailTitle').textContent=current.key+'　'+(s?stageName[s]+'　'+s+(angle+1):'输入原图');
 $('zoom').innerHTML=s?'<div class="detail">'+methods.map((m,j)=>'<div><b>'+m+'　'+labels[j]+'</b><div class="frame">'+crop(s,m,angle)+'</div></div>').join('')+'</div>':'<img class="full" src="images/'+current.id+'.png" alt="输入原图">';
 if(!$('modal').open)$('modal').showModal();
}
for(const id of ['obj','seed','metric','judge','sort'])$(id).onchange=()=>filter(null);
$('reset').onclick=()=>{for(const id of ['obj','seed','metric','judge','sort'])$(id).selectedIndex=0;filter(null)};
$('pick').onchange=()=>select(Number($('pick').value));
$('prev').onclick=()=>select(index-1); $('next').onclick=()=>select(index+1);
for(const s of ['V','N'])$(s).onclick=e=>{const tile=e.target.closest('button.tile');if(tile)zoom(s,Number(tile.dataset.idx));};
for(const id of ['both','onlyV','onlyN'])$(id).onclick=()=>{
 $('V').hidden=id==='onlyN';$('N').hidden=id==='onlyV';
 for(const key of ['both','onlyV','onlyN'])$(key).classList.toggle('on',key===id);
};
$('input').onclick=()=>zoom('',0);
$('left').onclick=()=>zoom(stage,angle-1);$('right').onclick=()=>zoom(stage,angle+1);
$('close').onclick=()=>$('modal').close();
document.addEventListener('keydown',e=>{
 if(e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==='SELECT'||!current)return;
 const step=e.key==='ArrowLeft'?-1:e.key==='ArrowRight'?1:0;
 if(!step)return;
 e.preventDefault();
 if($('modal').open){ if(stage)zoom(stage,angle+step); }
 else select(index+step);
});
filter(location.hash.slice(1));
</script></body></html>"""


def write_page(cases):
    public = []
    for row in cases:
        out = {k: row[k] for k in ('key', 'id', 'group', 'name', 'seed')}
        out.update({s: {a: row[s][a] for a in ('A', 'F')} for s in FIELDS})
        public.append(out)
    js = json.dumps(public, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    (ROOT/'index.html').write_text(PAGE.replace('__RECORDS__', js), encoding='utf8')


if __name__ == '__main__':
    write_page(build_assets())
