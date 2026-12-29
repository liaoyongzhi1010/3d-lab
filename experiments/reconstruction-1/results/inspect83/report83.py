"""Regenerate the local 78-case viewer, using only files inside this directory.
Run python3 -B report83.py with Pillow and the same CJK font as final83.py.
The HTML does not make network requests; run it directly from the archive.
"""
from pathlib import Path
from tempfile import NamedTemporaryFile
import json,re
from PIL import Image,ImageDraw,ImageChops
from final83 import HERE,INK,GREEN,SLATE,BLUE,EDGE,tile,outline,input_tile,row_caption
from visual83 import label,read,check,save,digest

def group(key,name):
    folder=HERE/'compare'/key
    run=HERE/'runs'/(key+'-C')
    m=read(run/'meta.json')
    s=read(HERE/'runs'/(key+'-S')/'meta.json')
    images={a:folder/(a+'.png') for a in ('A','F','GT','input')}
    images['C']=run/'rgb.png'
    hashes={a:digest(p) for a,p in images.items()}
    check(m['arm']=='C' and key==m['id']+'-'+str(m['seed']),key+' meta')
    check(m['a_rgb']==hashes['A'] and m['source_rgb']==hashes['F'] and m['rgb']==hashes['C'],key+' A/F/C')
    check(m['s_rgb']==s['rgb'] and m['rgb'] in (s['rgb'],hashes['F']),key+' source')
    check(digest(run/'change.png')==m['modified'],key+' mask')
    msk=Image.open(run/'change.png').convert('L')
    imgs={a:Image.open(p).convert('RGB') for a,p in images.items() if a!='input'}
    check(all(im.size==(640,960) for im in [msk,*imgs.values()]),key+' shape')
    r,g,b=ImageChops.difference(imgs['C'],imgs['F']).split()
    diff=ImageChops.lighter(ImageChops.lighter(r,g),b).point(lambda x:255 if x else 0)
    check(not ImageChops.subtract(diff,msk).getbbox(),key+' mask coverage')
    boxes={str(v):b for v in range(1,7) if (b:=tile(diff,v).getbbox())}
    if key=='H05-123':
        check(set(boxes)=={'4','5'} and hashes['C']==s['rgb'],'H05 result changed, re-evaluate the figure caption')
        detail(imgs,images['input'],boxes,hashes)
    return dict(key=key,name=name,pixels=diff.histogram()[255],boxes=boxes)

def detail(imgs,ref,boxes,hashes):
    im=Image.new('RGB',(1754,1313),'white');d=ImageDraw.Draw(im)
    input_tile(im,ref)
    label(d,304,53,'举手玩偶的正面与背面',42,INK,True,'lm')
    label(d,1730,55,'H05   /   种子 123',30,SLATE,True,'rm')
    label(d,304,123,'V2 的正面眼睛完整保留。V4、V5 背面重复的深色眼斑消失，头部仍有轻微色差。',26,INK,False,'lm')
    d.line((304,161,1730,161),EDGE,2)
    for i,(v,name) in enumerate([(2,'正面   ·   保留眼睛'),(4,'背面   ·   去除重复眼斑'),(5,'背面   ·   去除重复眼斑')]):
        x=304+i*478
        label(d,x+234,207,'V'+str(v)+'   '+name,27,GREEN if v!=2 else BLUE,True)
    for r,arm in enumerate(('F','C','GT')):
        y=250+r*332
        if arm=='C':
            d.rounded_rectangle((20,y,284,y+323),10,fill='#e4f4ef')
            label(d,152,y+102,'C',43,GREEN,True)
            label(d,152,y+167,'无引导对照校正',28,GREEN,True,width=242)
            label(d,152,y+218,'探索性变体',23,SLATE)
        else:
            row_caption(d,arm,y,324)
        for j,v in enumerate((2,4,5)):
            x=304+478*j
            thumb=tile(imgs[arm],v).crop((78,56,234,164)).resize((468,324),Image.Resampling.LANCZOS)
            im.paste(thumb,(x,y))
            if arm in ('F','C') and str(v) in boxes:
                outline(d,boxes[str(v)],x,y,3,78,56)
    label(d,24,1277,'同机位按相同坐标放大 3 倍。红框标示 F 到 C 实际发生变化的范围。真值图仅用于对照。',24,SLATE,False,'lm')
    save(im,HERE/'compare-H05.png',dict(key='H05-123',sources=hashes,boxes=boxes,arms=['F','C','GT']))

def main():
    src=(HERE/'final/index.html').read_text(encoding='utf-8')
    names={r['key']:r['name'] for r in json.loads(re.search(r'const data=(.*?),get=id',src).group(1))}
    rows=[group(k,n) for k,n in names.items()]
    check(len(rows)==78 and len({r['key'].split('-')[0] for r in rows})==26,'sample manifest')
    rows.sort(key=lambda r:(r['key']!='H05-123',not r['pixels'],r['key']))
    check(sum(bool(x['pixels']) for x in rows)==4,'Check C summary')
    check((HERE/'review/counterexamples.jpg').is_file(),'missing counterexamples')
    html=PAGE.replace('__DATA__',json.dumps(rows,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c'))
    with NamedTemporaryFile(dir=HERE,mode='w',encoding='utf8',delete=False) as tmp:
        tmp.write(html)
    Path(tmp.name).replace(HERE/'report.html')
    print('Checked',len(rows),'sets, changed:',[x['key'] for x in rows if x['pixels']])

PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · 跨表面重复细节校正</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f7f9;color:#122e46;font:16px/1.52 -apple-system,BlinkMacSystemFont,'PingFang SC',Arial,sans-serif}
header,main{max-width:1690px;margin:auto;padding:15px 3vw 0}main{padding-bottom:30px}h1{font-size:clamp(22px,3vw,31px);margin:2px 0;font-weight:680}p{margin:5px 0;color:#485f70}
strong{color:#00685d}.links,nav,.top,.tools{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:6px 0}.top{justify-content:space-between}.links{gap:17px}
button,select{font:inherit;border:1px solid #b7cad7;background:white;color:#204764;border-radius:8px;padding:4px 12px;cursor:pointer;min-height:36px;max-width:100%}
button:hover,button[aria-pressed=true]{color:white;background:#00675e;border-color:#00675e}button:disabled{opacity:.55;cursor:default}
a{color:#1d5482;text-decoration:underline;text-underline-offset:4px}a:hover{color:#00776c}a:focus-visible,button:focus-visible,select:focus-visible{outline:3px solid #df8516}
#where{font-variant-numeric:tabular-nums;color:#45647a;margin-right:auto}#status{color:#00675e;font-weight:600}
#origin{width:100px;height:100px;background:#dce8ef;border-radius:8px;object-fit:contain}#head{display:flex;gap:19px;align-items:center;border-block:1px solid #d4dfe5;padding:9px 0}
#head section{flex:1;min-width:0}#name{font-size:21px;font-weight:670;margin-right:14px}
#originals{font-size:15px}.hint{font-size:14px}.table{overflow-x:auto;background:white;border-radius:8px;border:1px solid #d5dfe6}
#grid{display:grid;grid-template-columns:minmax(115px,0.87fr) repeat(6,1fr);gap:5px;min-width:760px;padding:8px}
#grid canvas{display:block;width:100%;height:auto;cursor:zoom-in}
#grid.zoom{grid-template-columns:175px repeat(6,320px)}#grid.zoom canvas{cursor:zoom-out}
.axis{font-size:14px;align-self:center;justify-self:center;white-space:nowrap;color:#3d586e}
.axis b{color:#112f42;margin-right:8px}.row{display:grid;align-content:center;justify-items:center;text-align:center;border-radius:6px;background:#eef3f6;padding:4px;gap:3px;color:#415b70;font-size:clamp(13px,1.04vw,17px)}
.row b{font-size:clamp(20px,1.6vw,26px)}.row.f{color:#225996;background:#ebf2fc}.row.c{color:#00675e;background:#e4f4ef}
.row small{font-size:13px}.row small,.hint{color:#465d6e}#title{display:flex;flex-wrap:wrap;align-items:center}
@media(max-width:990px){.axis{font-size:12px}.axis b{margin-right:3px}#grid{gap:3px}.row small{font-size:12px}}
@media(max-width:650px){body{font-size:14px}header,main{padding:9px}button,select{padding:5px 8px}#origin{width:77px;height:77px}#head{gap:10px}.links{gap:6px 14px}#name{font-size:17px}#originals{font-size:14px}#case{flex:1}#where{margin-right:0}#grid{min-width:972px}}
</style>
<header><div class="top"><h1>第三章 · 跨表面重复细节校正</h1>
<div class="links"><a href="compare-H05.png" target="_blank" rel="noopener">举手玩偶特写</a><a href="final/index.html" target="_blank" rel="noopener">S 组完整对照</a><a href="review/counterexamples.jpg" target="_blank" rel="noopener">S 误删示例</a></div></div>
<p><strong>默认方案为固定深度引导 F。C 是探索性变体。</strong> C 使用无引导图 A 复核局部校正 S。只有至少两个视角出现候选区域且全部候选都有支持时，才采用 S 的结果。</p>
<p id="summary"></p>
<nav aria-label="案例导航"><select id="filter" aria-label="按变化筛选"><option value="all">全部 78 组</option><option value="changed">仅看变化的 4 组</option><option value="same">保留原图的 74 组</option></select>
<select id="case" aria-label="物体与种子"></select>
<button id="prev">← 上一组</button><button id="next">下一组 →</button><span id="where"></span>
<button id="boxes" aria-pressed="true">隐藏红框</button><button id="zoom" aria-pressed="false">原尺寸</button></nav></header>
<main><div id="head"><a id="input" target="_blank" rel="noopener"><img id="origin" alt="输入原图"></a>
<section><div id="title"><span id="name"></span><span id="status" role="status"></span></div>
<div class="links" id="originals"><span>查看原图</span></div></section></div>
<div class="table" id="table"><div id="grid"></div></div>
<p class="hint">角度依次为方位角与仰角。红框标出 F 和 C 之间发生变化的区域。点击图格切换原尺寸，左右方向键切换案例。真值图只参与评估。</p>
<noscript>请启用 JavaScript 查看图册，或打开 compare 和 runs 文件夹查阅原始图像。</noscript></main>
<script>
const all=__DATA__,get=id=>document.getElementById(id),menu=get('case'),grid=get('grid');
const desc={A:['无深度引导','Zero123++'],F:['固定深度引导','默认方案'],C:['无引导对照校正','探索性变体'],GT:['真值图','仅用于评估']};
let rows=all,marks=true,ticket=0,loaded=null;
const changed=all.filter(x=>x.pixels>0),objects=new Set(changed.map(x=>x.key.split('-')[0]));
get('summary').textContent='26 件物体各 3 个种子。'+changed.length+' 组发生像素变化，涉及 '+objects.size+' 件物体。其余 '+(all.length-changed.length)+' 组完全保留 F。变化本身不代表改善。';
const labels=['机位','30° / 30°','90° / −20°','150° / 30°','210° / −20°','270° / 30°','330° / −20°'];
for(let i=0;i<7;i++){
 const h=document.createElement('div');h.className='axis';h.innerHTML=(i?'<b>V'+i+'</b>':'')+labels[i];grid.append(h);
}
for(const a of Object.keys(desc)){
 const h=document.createElement('div');h.className='row '+a.toLowerCase();
 h.innerHTML='<b>'+a+'</b>'+desc[a][0]+'<small>'+desc[a][1]+'</small>';grid.append(h);
 for(let v=1;v<=6;v++){
   const c=document.createElement('canvas');c.width=c.height=320;c.id=a+v;c.setAttribute('role','img');c.setAttribute('aria-label',a+' 视角 '+v);grid.append(c);
 }
}
for(const [k,name] of Object.entries({input:'输入',A:'A 无引导',F:'F 固定引导',C:'C 探索性变体',GT:'真值',mask:'变化掩码'})){
 const a=document.createElement('a');a.target='_blank';a.rel='noopener';a.id='link-'+k;a.textContent=name;get('originals').append(a);
}
function load(url){return new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src=url})}
function paint(){
 if(!loaded)return;
 for(const a of Object.keys(desc))for(let i=0;i<6;i++){
  const ctx=get(a+(i+1)).getContext('2d');ctx.drawImage(loaded.images[a],(i%2)*320,Math.floor(i/2)*320,320,320,0,0,320,320);
  const b=loaded.row.boxes[i+1];
  if(!marks||!b||!['C','F'].includes(a))continue;
  const x=Math.max(3,b[0]-7),y=Math.max(3,b[1]-7),r=Math.min(317,b[2]+7),h=Math.min(317,b[3]+7);
  ctx.save();ctx.setLineDash([9,5]);
  for(const [color,width] of [['white',5],['#d01022',3]]){
   ctx.strokeStyle=color;ctx.lineWidth=width;ctx.strokeRect(x,y,r-x,h-y);
  }ctx.restore();
 }
}
async function render(n){
 const rid=++ticket;const i=(n+rows.length)%rows.length,row=rows[i];menu.selectedIndex=i;loaded=null;
 const prefix='compare/'+row.key+'/',run='runs/'+row.key+'-C/';
 const paths={input:prefix+'input.png',A:prefix+'A.png',F:prefix+'F.png',C:run+'rgb.png',GT:prefix+'GT.png',mask:run+'change.png'};
 for(const k in paths)get('link-'+k).href=paths[k];
 get('input').href=get('origin').src=paths.input;
 get('where').textContent=(i+1)+' / '+rows.length;
 get('name').textContent=row.name+'　'+row.key.split('-')[0]+'　种子 '+row.key.split('-')[1];
 get('status').textContent='正在加载…';get('boxes').disabled=!row.pixels;
 grid.style.visibility='hidden';
 try{
  const entries=await Promise.all(Object.keys(desc).map(async a=>[a,await load(paths[a])]));
  if(ticket!==rid)return;
  loaded={row,images:Object.fromEntries(entries)};paint();grid.style.visibility='visible';
  get('status').textContent=row.pixels?'变化机位 '+Object.keys(row.boxes).map(k=>'V'+k).join('、')+' · '+row.pixels.toLocaleString()+' 个像素改变':'F 与 C 在六个视图中逐像素相同';
 }catch(e){if(ticket===rid)get('status').textContent='请检查本地 compare 和 runs 目录中的原图。'}
}
function filter(){
 const mode=get('filter').value;
 rows=all.filter(d=>mode==='all'||Boolean(d.pixels)===(mode==='changed'));
 menu.replaceChildren();rows.forEach((d,i)=>menu.add(new Option(d.name+'　'+d.key+(d.pixels?'　· 有变化':''),String(i))));
 render(0);
}
get('boxes').onclick=()=>{marks=!marks;get('boxes').setAttribute('aria-pressed',String(marks));get('boxes').textContent=marks?'隐藏红框':'显示红框';paint()};
function zoom(ev){
 const on=grid.classList.toggle('zoom');
 get('zoom').textContent=on?'适应宽度':'原尺寸';get('zoom').setAttribute('aria-pressed',String(on));
 const table=get('table');
 const cell=ev.target.tagName==='CANVAS'?ev.target:get('F3');
 table.scrollLeft=on?cell.getBoundingClientRect().left-table.getBoundingClientRect().left+table.scrollLeft+cell.clientWidth/2-table.clientWidth/2:0;
}
get('zoom').onclick=zoom;grid.onclick=e=>{if(e.target.tagName==='CANVAS')zoom(e)};
menu.onchange=()=>render(menu.selectedIndex);get('filter').onchange=filter;
get('prev').onclick=()=>render(menu.selectedIndex-1);get('next').onclick=()=>render(menu.selectedIndex+1);
window.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT'||e.altKey||e.ctrlKey||e.metaKey)return;if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();render(menu.selectedIndex+(e.key==='ArrowRight'?1:-1))}});
filter();
</script></html>"""
if __name__=='__main__':main()
