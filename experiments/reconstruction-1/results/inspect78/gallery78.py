"""Compile an offline viewer from plate78.py output; no remote images or external JS."""
import argparse
from html import escape
import json
import re
from plate78 import ROOT, GROUPS, ARMS, MODELS, LAYOUT, NOVEL, GEN, metadata, require

def data(strict=False):
    records = []
    used = set()
    for p in sorted((ROOT/"plates").glob("*.jpg")):
        try:
            r = metadata(p)
        except ValueError:
            # Never show two-backend plates leftover during an incremental rebuild.
            from PIL import Image
            with Image.open(p) as im:
                old = json.loads(im.info["comment"].decode("utf-8"))
            if strict or old.get("schema") != "backend78-v1":
                raise
            continue
        group, oid, seed, arm = (r[k] for k in ("group","id","seed","arm"))
        key = (group,oid,seed,arm)
        require(group in GROUPS and arm in ARMS and key not in used, p)
        require(re.fullmatch(r"[A-Z][0-9]+",oid) and seed.isdigit(), p)
        require(r["path"] == f"plates/{group}-{oid}-{seed}-{arm}.jpg",p)
        if strict:
            require(len(r["scores"]) == 3 and all(v and len(v) == 6 for v in r["scores"]),p)
        used.add(key)
        records.append({k:r[k] for k in ("group","id","seed","arm","title","path","scores")})
    records.sort(key=lambda q:(list(GROUPS).index(q["group"]),q["id"],int(q["seed"]),q["arm"]!="F"))
    if strict:
        for g,n in (("main",78),("transfer",6),("side",6)):
            tags = [{(oid,seed) for group,oid,seed,a in used if group==g and a==arm} for arm in "AF"]
            require(len(tags[0]) == n and tags[0] == tags[1],g)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Require 180 fully scored three-way figures")
    rows = data(parser.parse_args().strict)
    links = []
    resources = {"selected.png":"精选重建","comparison.png":"后端比较","limits.png":"局部失真","overview.png":"指标概览","README.md":"实验说明",
                 "stats78.md":"统计方法","protocol.md":"实验协议"}
    for tag,name in [('H14-2026','玩偶'),('H04-42','机器人'),('X174-2718','玩具车'),('X211-42','飞机')]:
        resources['selected/'+tag+'.jpg']='完整六视图 · '+name
    for name in ("summary","wins","pairs","objects","views","poses","failures","pending"):
        resources['conditioned/backend-'+name+'.csv']='机位条件 · '+name
    for p in sorted(ROOT.glob("*.csv")):
        resources[p.name] = p.stem
    for link,name in resources.items():
        if (ROOT/link).is_file():
            links.append(f'<a href="{escape(link)}">{escape(name)}</a>')
    note = ROOT/"decision.txt"
    text = note.read_text(encoding="utf-8-sig").strip() if note.is_file() else ""
    info = dict(records=rows,groups=GROUPS,arms=ARMS,layout=LAYOUT,novel=NOVEL,gen=GEN,models=MODELS)
    substitutions = dict(data=json.dumps(info,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c"),
                         links="".join(links),note=("<p id='note'>"+escape(text)+"</p>") if text else "")
    html = re.sub(r"@@(\w+)@@",lambda m:substitutions[m.group(1)],TEMPLATE)
    tmp = ROOT/"index.tmp"
    tmp.write_text(html,encoding="utf-8")
    tmp.replace(ROOT/"index.html")
    print(f"Gallery includes {len(rows)} figures, {sum(None not in r['scores'] for r in rows)} with all three scores")


TEMPLATE = """<!doctype html>
<html lang="zh-Hans"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · 六视图重建后端比较</title>
<style>
:root{--ink:#142e41;--slate:#476176;--line:#d7e1e6;--sea:#00685d;--blue:#21539a}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f0f5f7;font:16px/1.65 system-ui,"PingFang SC",sans-serif}
main{max-width:1620px;margin:auto;padding:22px clamp(12px,3vw,48px) 40px}
h1{font-size:clamp(23px,3vw,36px);line-height:1.36;margin:2px 0}
p{margin:5px 0}
b{font-weight:670}
a{color:var(--blue);text-underline-offset:3px}
[hidden]{display:none!important}
.sub{color:var(--sea);font-size:14px;font-weight:670;letter-spacing:.04em}
header,nav,.row,footer{display:flex;align-items:center;flex-wrap:wrap;gap:9px;min-width:0}
header,nav{justify-content:space-between}
header{margin-bottom:9px}
#count,.muted,small{color:var(--slate)}
#note{margin-top:10px;padding:9px 14px;background:white;border-left:4px solid var(--sea);white-space:pre-wrap}
#viewer{background:white;border:1px solid var(--line);border-radius:12px;margin:17px 0;overflow:hidden}
nav{padding:12px 18px;border-bottom:1px solid var(--line)}
nav.mode{background:#f8fafb}
nav label{display:flex;align-items:center;gap:6px;color:var(--slate);font-size:14px;min-width:0}
button,select,.button{font:inherit;font-size:15px;background:white;border-radius:7px;color:var(--ink);padding:6px 12px;
border:1px solid #bfced8;cursor:pointer;max-width:100%;min-width:0;text-decoration:none}
button:hover:not(:disabled),select:hover,.button:hover{background:#edf7f4}
button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:3px solid #d26724;outline-offset:1px}
button[aria-pressed=true],button[aria-pressed=true]:hover{color:white;background:var(--sea);border-color:var(--sea)}
.arm button[aria-pressed=true]{background:var(--blue);border-color:var(--blue)}
#position{font-variant-numeric:tabular-nums;font-weight:600;font-size:14px}
#caption{font-size:14px;padding:9px 18px;color:var(--slate);margin:0}
#frame{overflow:auto}
#plate{display:block;width:100%;height:auto}
#frame.full{max-height:84vh}
#frame.full #plate{width:auto;max-width:none}
#detail{padding:12px 18px}
#detail h2{margin:0;font-size:20px}
#detail .ref{margin-left:auto;display:flex;align-items:center;gap:8px;font-size:13px;color:var(--slate)}
#detail .ref .crop{width:92px;border-radius:6px}
.grid{display:grid;gap:10px;grid-template-columns:repeat(4,minmax(0,1fr));max-width:1500px;margin:12px auto}
.grid.v{grid-template-columns:repeat(2,minmax(0,1fr));max-width:904px}
.grid article{min-width:0}
.grid h3{font-size:clamp(13px,1.4vw,19px);margin:0 0 6px;overflow-wrap:anywhere}
.grid article:nth-child(1),td:nth-child(2){color:var(--blue)}
.grid article:nth-child(2):not(:last-child),td:nth-child(3){color:#85491e}
.grid article:nth-child(3),td:nth-child(4){color:var(--sea)}
.crop{display:block;position:relative;overflow:hidden;aspect-ratio:1;background:#eceff2}
.crop img{display:block;position:absolute;height:auto;max-width:none}
#score{overflow:auto;padding:10px 18px 18px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
th,td{border-bottom:1px solid var(--line);padding:6px 12px;font-size:14px}
thead th{color:var(--slate);background:#f4f7f9}
th:first-child{text-align:left}
td.win{font-weight:750;background:#ebf6f3}
footer{margin-top:14px;gap:8px 21px}
footer a{font-size:14px;overflow-wrap:anywhere}
#empty{padding:12px;background:white}
@media(max-width:750px){
 main{padding:14px 9px 30px}nav{padding:11px 9px}nav label{flex-wrap:wrap}
 button,select,.button{font-size:14px;padding:5px 9px}
 #caption,#score,#detail{padding:9px}
 .grid,.grid.v{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
 th,td{font-size:13px;padding:6px}
 #detail h2{font-size:17px}
 .muted, #count{font-size:14px}
}
</style></head><body><main>
<header><div><div class="sub">第三章　/　单图多视图生成</div><h1>同一组六视图，三组 3DGS 重建</h1></div><b id="count"></b></header>
<p class="muted">比较 FreeSplatter-O、DA3-Giant-1.1 自估机位和 DA3-Giant-1.1 给定机位条件。后者使用生成视图的预设相机参数。GT 只用于评估。</p>
<p class="muted">A 和 F 切换生成条件。每张图固定同一组六视图和前景，逐列比较 N1 至 N6。</p>
<div class="row" id="keyLinks"></div>
@@note@@
<p id="empty" hidden>当前没有完整的三组重建对照图。</p>
<section id="viewer">
<nav aria-label="选择实验">
<div class="row">
<label>组别<select id="group"></select></label>
<label>物体<select id="object"></select></label>
<label>种子<select id="seed"></select></label>
</div>
<div class="row arm"><button data-arm="A">A　无引导</button><button data-arm="F">F　固定深度 0.75</button></div>
<div class="row"><button id="prev">← 上一组</button><span id="position" aria-live="polite"></span><button id="next">下一组 →</button></div>
</nav>
<nav class="mode" aria-label="选择视角">
<div class="row"><button data-tab="all">完整对照</button><button data-tab="n">新机位放大</button><button data-tab="v">生成视角放大</button></div>
<div class="row">
<label id="cameraLabel">机位<select id="camera"></select></label>
<button id="zoom">原尺寸</button>
<a class="button" id="open" target="_blank" rel="noopener">打开大图 ↗</a>
</div>
</nav>
<p id="caption"></p>
<div id="frame"><img id="plate" alt="">
<div id="detail" hidden><div class="row"><h2 id="viewTitle"></h2><div class="ref">输入原图<div id="ref"></div></div></div>
<div class="grid" id="grid"></div></div></div>
<div id="score"></div></section>
<p class="muted">可用左右方向键切换当前组别中的物体与种子。角度按相对输入的方位角、仰角排列。新物体两个方向来自同一批扫描模型。</p>
<footer>@@links@@</footer>
</main><script>
const data=@@data@@;
const {records,groups,layout,gen,novel,models,arms}=data;
const el=id=>document.getElementById(id),all=q=>Array.from(document.querySelectorAll(q));
for(const a of all('footer a')){
 if(['selected.png','overview.png','comparison.png','limits.png','README.md'].includes(a.getAttribute('href'))){
   const copy=a.cloneNode(true);copy.className='button';copy.target='_blank';copy.rel='noopener';
   el('keyLinks').append(copy);
 }
}
const uniq=xs=>[...new Set(xs)], armButtons=all('[data-arm]'), tabs=all('[data-tab]');
const make=(tag,text='')=>{const node=document.createElement(tag);node.textContent=text;return node};
let group='',samples=[],pos=0,arm='F',mode='all',cam={n:0,v:0};
function setOptions(select,items,value){
 select.replaceChildren(...items.map(([name,key])=>new Option(name,key)));
 select.value=String(value);
}
function item(){return samples[pos].find(r=>r.arm===arm)}
function move(n){
 pos=(n+samples.length)%samples.length;
 if(!item())arm=samples[pos][0].arm;
 const r=item(), rows=samples.map(v=>v[0]);
 const obj=uniq(rows.map(s=>s.id));
 setOptions(el('object'),obj.map(id=>[id+'　'+rows.find(s=>s.id===id).title,id]),r.id);
 setOptions(el('seed'),rows.filter(s=>s.id===r.id).map(s=>[s.seed,s.seed]),r.seed);
 el('position').textContent=(pos+1)+' / '+samples.length;
 el('prev').disabled=el('next').disabled=samples.length===1;
 render();
}
function choose(id,seed){
 let i=samples.findIndex(v=>v[0].id===id&&v[0].seed===seed);
 if(i<0)i=samples.findIndex(v=>v[0].id===id);
 move(Math.max(0,i));
}
function setGroup(g){
 const r=samples.length?item():null;
 group=g;el('group').value=g;
 const rows=records.filter(q=>q.group===g);
 const buckets=new Map();
 for(const s of rows){
   const key=s.id+'-'+s.seed;
   if(!buckets.has(key))buckets.set(key,[]);
   buckets.get(key).push(s);
 }
 samples=[...buckets.values()];
 choose(r?.id,r?.seed);
}
function crop(src,x,y,w,alt){
 const box=make('div'),img=new Image();
 box.className='crop';img.alt=alt;img.src=src;img.style.width=(100*layout.width/w)+'%';
 img.style.left=(-100*x/w)+'%';img.style.top=(-100*y/w)+'%';
 box.append(img);return box;
}
function details(r){
 const v=mode==='v',i=cam[mode],angles=v?gen:novel;
 const prefix=v?'V':'N';
 setOptions(el('camera'),angles.map(([az,alt],j)=>[prefix+(j+1)+'　'+az+'° / '+alt+'°',j]),i);
 el('viewTitle').textContent=r.title+'　/　'+prefix+(i+1)+'　'+angles[i].join('° / ')+'°';
 el('ref').replaceChildren(crop(r.path,...layout.ref,r.title+' 输入图'));
 const parts=v?['原始生成图 '+r.arm,'GT · 生成机位']:[...models,'GT · 新机位'];
 const grid=el('grid');grid.classList.toggle('v',v);grid.replaceChildren();
 parts.forEach((label,k)=>{
   const card=make('article'),row=v?k:k+2;
   card.append(make('h3',label),crop(r.path,layout.x[i],layout.y[row],layout.tile,label+' '+prefix+(i+1)));
   grid.append(card);
 });
}
function scores(r){
 const box=el('score');box.replaceChildren();
 if(mode==='v'){box.append(make('small','三组重建共享这张生成图。切换到新机位可比较各自重建后的样子。'));return}
 if(!r.scores.every(Boolean)){box.append(make('small','评分待回传。'));return}
 const table=make('table'), head=table.createTHead().insertRow(),body=table.createTBody();
 for(const h of [mode==='all'?'六个新机位均值':'新机位 N'+(cam.n+1),...models,'自估 − FS','条件 − FS','条件 − 自估'])head.append(make('th',h));
 ['IoU ↑','LPIPS ↓','PSNR ↑ (dB)'].forEach((label,k)=>{
   const values=r.scores.map(s=>mode==='all'?s.reduce((t,v)=>t+v[k],0)/s.length:s[cam.n][k]);
   const [a,b,c]=values,row=body.insertRow(),n=k===2?2:5;
   const vals=values.map(x=>make('td',x.toFixed(n)));
   const best=(k===1?Math.min(...values):Math.max(...values)).toFixed(n);
   if(!vals.every(td=>td.textContent===best))for(const td of vals)if(td.textContent===best)td.classList.add('win');
   const diffs=[b-a,c-a,c-b].map(x=>make('td',(Number(x.toFixed(n))>0?'+':'')+x.toFixed(n)));
   row.append(make('th',label),...vals,...diffs);
 });
 box.append(table);
}
function zoom(enabled){
 el('frame').classList.toggle('full',enabled);
 el('zoom').textContent=enabled?'适应宽度':'原尺寸';
 el('zoom').setAttribute('aria-pressed',String(enabled));
}
function render(){
 const r=item(),plate=el('plate'),full=mode==='all';
 for(const b of armButtons){
  b.disabled=!samples[pos].some(q=>q.arm===b.dataset.arm);
  b.setAttribute('aria-pressed',String(b.dataset.arm===r.arm));
 }
 for(const b of tabs)b.setAttribute('aria-pressed',String(b.dataset.tab===mode));
 el('cameraLabel').hidden=full;el('zoom').hidden=!full;plate.hidden=!full;el('detail').hidden=full;
 const text={all:'上方两行看生成视图，下方四行看新机位。V 与 N 同列的角度不同。',v:'仅比较该生成角度与真值。',n:'同一新机位的三组重建结果与真值。'}[mode];
 const title=r.id+'　'+r.title+'　·　种子 '+r.seed+'　·　'+r.arm+' '+arms[r.arm];
 el('caption').textContent=title+'　/　'+text;el('open').href=r.path;
 if(full){
   plate.alt=title;
   if(plate.getAttribute('src')!==r.path)plate.src=r.path;
 }else details(r);
 el('frame').scrollTo(0,0);scores(r);
}
if(!records.length){
 el('viewer').hidden=true;el('empty').hidden=false;
}else{
 const available=Object.keys(groups).filter(g=>records.some(r=>r.group===g));
 setOptions(el('group'),available.map(g=>[groups[g],g]),available[0]);
 el('count').textContent=uniq(records.map(r=>r.group+'-'+r.id+'-'+r.seed)).length+' 组输入与种子　·　'+records.length+' 张对照图';
 el('group').onchange=()=>setGroup(el('group').value);
 el('object').onchange=el('seed').onchange=()=>choose(el('object').value,el('seed').value);
 el('prev').onclick=()=>move(pos-1);el('next').onclick=()=>move(pos+1);
 for(const b of armButtons)b.onclick=()=>{arm=b.dataset.arm;render()};
 for(const b of tabs)b.onclick=()=>{mode=b.dataset.tab;zoom(false);render()};
 el('camera').onchange=()=>{cam[mode]=Number(el('camera').value);render()};
 el('zoom').onclick=()=>zoom(!el('frame').classList.contains('full'));
 document.addEventListener('keydown',e=>{
  if(e.target.tagName==='SELECT'||e.ctrlKey||e.altKey||e.metaKey)return;
  if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();move(pos+(e.key==='ArrowRight'?1:-1))}
 });
 zoom(false);setGroup(available[0]);
}
</script></body></html>"""

if __name__ == "__main__":
    main()
