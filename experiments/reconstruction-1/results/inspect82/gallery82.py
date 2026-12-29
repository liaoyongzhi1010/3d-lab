"""Portable offline camera-registration comparison. Requires Pillow.

python -B gallery82.py                      # all available calibrated strips
python -B gallery82.py --strict             # require 26 objects x 3 seeds
python -B gallery82.py --cases cases.json   # add comparison.png and shortcuts

cases.json is an ordered array of records. For example:
[{"key":"X210-42","view":4,"crop":[0,0,320,320],
  "boxes":[[65,74,240,163]],"note":"观察桌面倾角"}]
Only key and view are required. All coordinates are original image pixels,
[left,top,right,bottom]. Crop right and bottom are exclusive. The same crop
and same boxes apply to all four methods. Raw six-view plates have no overlays.
The offline viewer only needs index.html, plates/ and optional comparison.png.
"""
from pathlib import Path
from tempfile import NamedTemporaryFile
from functools import lru_cache
from hashlib import sha256
import argparse
import csv
import json
import os
import re
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

ROOT = Path(__file__).resolve().parent
BASE = Path(os.getenv("CH3_BASELINE", ROOT.parent / "inspect77"))
GEO = Path(os.getenv("CH3_GEO", ROOT.parent / "inspect80"))
FONT = os.getenv("CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")
ANGLES = [[90, 0], [270, 0], [115, 12], [190, 15], [305, 0], [40, 0]]
TILE = 320
X = [360 + i*327 for i in range(6)]
Y = [148 + i*327 for i in range(4)]
W, H = X[-1]+TILE+24, Y[-1]+TILE+78
INK, SUB, LINE, GREEN = "#122f44", "#496378", "#cbd9df", "#00665e"
METHODS = ["FreeSplatter-O", "FreeSplatter-O", "GeoLRM", "真值 GT"]
SUBTEXT = ["原始配准", "新配准", "参考后端", "仅用于评估"]
COLOR = ["#285596", GREEN, "#684e83", "#496378"]
PANEL = ["#ecf3ff", "#e3f4f0", "#f1edf8", "#edf3f6"]
PLAN_SHA = "4497c7d5bf7a76ddcf2c4956b8ed3eb4cf5bf2846db60d1ca4980b8ef98c04b4"


def check(b, text):
    if not b:
        raise ValueError(str(text))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def available():
    with (BASE/"stage-objects.csv").open(encoding="utf-8-sig", newline="") as f:
        labels = {r["id"]:r["label"] for r in csv.DictReader(f)}
    labels["H19"] = "反向举臂玩偶"
    plan = BASE/"plan.json"
    check(digest(plan) == PLAN_SHA, "Unexpected plan.json")
    info = {}
    for e in read(plan):
        k = f"{e['id']}-{e['seed']}"
        check(k not in info and re.fullmatch(r"[A-Z]\d+-\d+", k), k)
        info[k] = dict(key=k, oid=e["id"], seed=int(e["seed"]), label=labels[e["id"]], source=e["F"][1])
    check(len(info)==78 and len(labels)==26, "Unexpected sample manifest")
    return info


def selections(path, info):
    cases = read(path) if path.is_file() else []
    check(isinstance(cases, list), path)
    def rectangle(rect):
        check(len(rect)==4 and all(type(x) is int for x in rect), rect)
        x,y,r,b = rect
        check(0<=x<r<=TILE and 0<=y<b<=TILE, rect)
    for c in cases:
        check(c["key"] in info and type(c["view"]) is int and 1<=c["view"]<=6, c)
        crop = c.setdefault("crop",[0,0,TILE,TILE])
        rectangle(crop)
        for box in c.setdefault("boxes", []):
            rectangle(box)
            check(box[0]>=crop[0] and box[1]>=crop[1] and box[2]<=crop[2] and box[3]<=crop[3],
                  f"Box is outside crop: {c}")
        check(isinstance(c.setdefault("note",""),str), c)
    return cases


def sources(r, strict):
    k = r["key"]
    old = BASE/"fields"/k
    new = ROOT/"fields"/k
    truth = BASE/"gt"/r["oid"]
    ref = GEO/"geo"/k
    f, g, t = old/"F-field.png", new/"F-field.png", truth/"novel.png"
    if not g.is_file():
        check(not strict, f"Missing calibrated render {g}")
        return
    geo = [ref/f"N{i}.png" for i in range(1,7)]
    paths = [f,g,*geo,t]
    hashes = [digest(p) for p in paths]
    m, b, a = read(old/"F-field.json"), read(ref/"record.json"), read(truth/"meta.json")
    check(a["id"]==r["oid"]==b["id"] and b["model"]=="geo" and
          int(b["seed"])==r["seed"] and a["source_verified"] and m["arm"]=="F", k)
    check(m["angles"]==a["angles"]==b["angles"]==ANGLES and
          m["source"]==b["source"]==r["source"] and b["mask"]==digest(old/"F-masks.png"), k)
    check(hashes[0]==m["render"] and hashes[2:8]==b["render"] and hashes[8]==a["rgb"], k)
    if strict or (new/"F-field.json").is_file():
        extra = read(new/"F-field.json")
        for field, expected in [("source",r["source"]), ("angles",ANGLES), ("render",hashes[1]),
                                ("ply",m["ply"]), ("variant","full"), ("input_poses",digest(old/"F-poses.npz"))]:
            if strict or field in extra:
                check(extra[field]==expected, (k,field))
        if strict or (new/"F-alpha.png").is_file():
            alpha=new/"F-alpha.png"
            with Image.open(alpha) as im:
                check(im.mode=="L" and im.size==(TILE*6,TILE), (k,"alpha"))
            if strict or "alpha" in extra:
                check(digest(alpha)==extra["alpha"],(k,"alpha hash"))
    meta = dict(**r, hashes=hashes, script=digest(Path(__file__)), font=FONT,
                group="扫描" if a["asset"]["source"]=="GSO" else "合成")
    return paths, meta


@lru_cache(None)
def font(size, bold):
    try:
        return ImageFont.truetype(FONT,size,index=int(bold))
    except OSError:
        return ImageFont.truetype(FONT,size)


def label(d, at, text, size, color=INK, bold=False, anchor="mm", limit=None):
    while limit and d.textlength(text,font=font(size,bold))>limit and size>12:
        size -= 1
    d.text(at,text,font=font(size,bold),fill=color,anchor=anchor,
           stroke_width=int(bold),stroke_fill=color)


def rgb(p, size):
    with Image.open(p) as im:
        check(im.mode=="RGB" and im.size==size, (p,im.mode,im.size))
        return im.copy()


def write(im, path, meta=None):
    info = PngImagePlugin.PngInfo()
    if meta:
        info.add_itxt("comparison82",json.dumps(meta,ensure_ascii=False))
    with NamedTemporaryFile(dir=path.parent,delete=False) as fp:
        im.save(fp,format="PNG",compress_level=4,pnginfo=info)
    Path(fp.name).replace(path)


def plate(paths, m, dest, force):
    if dest.is_file() and not force:
        try:
            with Image.open(dest) as im:
                if im.size==(W,H) and json.loads(im.info["comparison82"])==m:
                    return
        except (KeyError,OSError,ValueError):
            pass
    im=Image.new("RGB",(W,H),"white")
    d=ImageDraw.Draw(im)
    label(d,(24,46),m["label"]+"   /   "+m["oid"],40,INK,True,"lm")
    label(d,(W-24,46),f"{m['group']}物体    ·    种子 {m['seed']}    ·    3DGS 新机位对照",29,GREEN,True,"rm")
    d.line((24,88,W-24,88),fill=LINE,width=2)
    label(d,(24,119),"重建与配准",25,SUB,True,"lm")
    for i,(az,el) in enumerate(ANGLES):
        label(d,(X[i]+TILE//2,119),f"N{i+1}     {az}° / {el}°",25,SUB,True)
    for row,y in enumerate(Y):
        d.rounded_rectangle((24,y,X[0]-10,y+TILE-1),radius=10,fill=PANEL[row])
        label(d,(187,y+125),METHODS[row],32,COLOR[row],True,limit=305)
        label(d,(187,y+187),SUBTEXT[row],34,COLOR[row],True)
        strip=rgb(paths[[0,1,2,8][row]],(TILE*6,TILE)) if row!=2 else None
        for col,x in enumerate(X):
            tile=rgb(paths[col+2],(TILE,TILE)) if row==2 else strip.crop((col*TILE,0,(col+1)*TILE,TILE))
            im.paste(tile,(x,y))
    label(d,(24,H-38),"前两行共用同一份 3DGS，只改变相机配准。每列对应同一个新机位，角度为方位角 / 仰角。",23,SUB,False,"lm")
    label(d,(W-24,H-38),"单格 320 × 320 像素",23,SUB,False,"rm")
    write(im,dest,m)


def overview(cases, info, dest):
    width=1842
    left,col=320,376
    top=187
    heights=[]
    for c in cases:
        x,y,r,b=c["crop"]
        heights.append(max(180,min(410,round((col-12)*(b-y)/(r-x)))))
    im=Image.new("RGB",(width,top+sum(h+21 for h in heights)+65),"white")
    d=ImageDraw.Draw(im)
    label(d,(30,43),"同一组三维高斯的相机配准对照",40,INK,True,"lm")
    label(d,(30,96),"前两列使用同一份 FreeSplatter-O 高斯。每行共用相同的新机位、裁切范围与显示比例。",24,SUB,False,"lm")
    for i,s in enumerate(["原始配准","新配准","GeoLRM 参考","真值 GT"]):
        label(d,(left+col*i+(col-12)//2,148),s,31,COLOR[i],True)
    d.line((25,173,width-25,173),fill=LINE,width=2)
    for case,h in zip(cases,heights):
        k=case["key"]
        r=info[k]
        view=case["view"]
        x0,y0,x1,y1=case["crop"]
        a,b=x1-x0,y1-y0
        s=min((col-12)/a,h/b)
        w2,h2=round(a*s),round(b*s)
        label(d,(32,top+h//2-43),r["label"]+f"   N{view}",30,INK,True,"lm",260)
        label(d,(32,top+h//2+4),f"{r['oid']}   /   种子 {r['seed']}",24,SUB,False,"lm",260)
        label(d,(32,top+h//2+51),case["note"],23,GREEN,True,"lm",260)
        with Image.open(dest/"plates"/(k+".png")) as sheet:
            for i,y in enumerate(Y):
                x=X[view-1]
                src=sheet.crop((x+x0,y+y0,x+x1,y+y1))
                origin=left+col*i+(col-12-w2)//2,top+(h-h2)//2
                im.paste(src.resize((w2,h2),Image.Resampling.LANCZOS),origin)
                for u,v,rgt,btm in case["boxes"]:
                    rect=(origin[0]+round((u-x0)*w2/a),origin[1]+round((v-y0)*h2/b),
                          origin[0]+min(w2-1,round((rgt-x0)*w2/a)),origin[1]+min(h2-1,round((btm-y0)*h2/b)))
                    d.rectangle(rect,outline="white",width=4)
                    d.rectangle(rect,outline="#e11c2e",width=3)
        top+=h+21
        d.line((25,top-11,width-25,top-11),fill=LINE,width=1)
    msg="真值仅用于检查与评分。"
    if any(c["boxes"] for c in cases):
        msg+="红框标出人工选定的观察区域，不参与配准或评分。"
    label(d,(30,top+22),msg,23,SUB,False,"lm")
    write(im,dest/"comparison.png",dict(cases=cases))


PAGE="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FreeSplatter-O 相机配准对照</title>
<style>
*{box-sizing:border-box}body{font:15px/1.5 system-ui,sans-serif;background:#f0f4f7;color:#122f44;margin:0}
main{max-width:1540px;margin:auto;padding:16px}header,nav,.line{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
header{justify-content:space-between}h1{font-size:clamp(21px,2.1vw,29px);margin:0}small,p,#status{color:#496378}
.line{margin:11px 0}nav{position:sticky;top:0;background:#f0f4f7f5;padding:9px 0;z-index:3}
button,select,a{font:inherit;color:inherit;text-decoration:none;background:white;border:1px solid #bfced5;border-radius:7px;cursor:pointer;padding:6px 10px}
button[aria-pressed=true]{background:#00665e;border-color:#00665e;color:white}button:hover,a:hover,select:hover{border-color:#00665e}
#status{margin-left:auto}#sheet{display:block;width:100%;height:auto;cursor:zoom-in;border-radius:10px}
#row{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-bottom:12px}
figure{min-width:0;margin:0;text-align:center;overflow:hidden;background:white;border-radius:8px}
figcaption{padding:7px;font-weight:650}canvas{display:block;width:100%;height:auto}
[hidden]{display:none!important}#tip{color:#00665e}#alert{color:#a31c2e}
@media(max-width:730px){main{padding:9px}nav{position:static}#row{grid-template-columns:repeat(2,minmax(0,1fr))}#status{margin-left:0}}
</style>
<main>
<header><h1>FreeSplatter-O 相机配准对照</h1><span id="total"></span></header>
<div id="examples" class="line" hidden><strong>重点观察</strong><a href="comparison.png">并排总图</a></div>
<nav><button id="prev" title="上一组">←</button><select id="object" aria-label="物体"></select><select id="seed" aria-label="随机种子"></select><button id="next" title="下一组">→</button><span id="status"></span><a id="raw" target="_blank" rel="noopener">原尺寸六视图</a></nav>
<div class="line" id="angles"><strong>查看机位</strong></div>
<div id="tip" class="line"></div><div id="alert" role="alert"></div>
<div id="row" hidden></div>
<img id="sheet" alt="">
<p>前两行使用同一份三维高斯，第三行是 GeoLRM 参考。点击任意图格可放大该列，按数字 1 至 6 切换机位，按 0 返回全图，左右键切换样本。显示比例与裁切范围对四种结果同步生效。</p>
<noscript>启用 JavaScript 查看交互页面，或直接打开 plates 文件夹。</noscript>
</main>
<script>
const {rows,angles,x,y,cases}=__DATA__, $=i=>document.getElementById(i);
const obj=$('object'), seed=$('seed'), sheet=$('sheet'), row=$('row'), tip=$('tip');
const ids=[...new Set(rows.map(r=>r.oid))], options=[], canvases=[];
let pos=0, view=0, factor=1, loaded=false, req=0, detail=false;
const make=(type,text)=>{const e=document.createElement(type);e.textContent=text;return e};
function button(parent,text,fn){const b=make('button',text);b.onclick=fn;parent.append(b);return b}
$('total').textContent=ids.length+' 件物体　·　'+rows.length+' 组　·　'+rows.length*6+' 个新视角';
ids.forEach(oid=>obj.add(new Option(oid+'  '+rows.find(r=>r.oid===oid).label,oid)));
['FreeSplatter-O · 原始配准','FreeSplatter-O · 新配准','GeoLRM · 参考','真值 GT'].forEach((name,i)=>{
 const f=make('figure',''),cap=make('figcaption',name),c=make('canvas','');
 cap.style.color=['#285596','#00665e','#684e83','#496378'][i];c.width=c.height=320;f.append(cap,c);row.append(f);canvases.push(c)
});
for(let i=0;i<=6;i++)options.push(button($('angles'),i?'N'+i:'全部',()=>{view=i;factor=1;detail=false;update()}));
const z=button($('angles'),'中心放大 1.6 倍',()=>{factor=factor===1?1.6:1;detail=false;update()});
const focusBox=button($('angles'),'标记区域',()=>{factor=1;detail=!detail;update()});
if(cases.length){
 $('examples').hidden=false;
 cases.forEach(c=>{const i=rows.findIndex(r=>r.key===c.key);
 button($('examples'),rows[i].label+' N'+c.view,()=>{view=c.view;factor=1;show(i,true)})})
}
function update(){
 z.hidden=!view;z.setAttribute('aria-pressed',factor!==1);
 options.forEach((b,i)=>b.setAttribute('aria-pressed',view===i));
 row.hidden=!view||!loaded;
 const item=rows[pos],angle=angles[view-1],cas=cases.find(c=>c.key===item.key&&c.view===view);
 focusBox.hidden=!cas;focusBox.setAttribute('aria-pressed',detail);
 tip.textContent=view?'N'+view+'　方位角 '+angle[0]+'°　仰角 '+angle[1]+'°'+(cas&&cas.note?'　·　'+cas.note:''):'';
 if(loaded&&view){
  const s=Math.round(320/factor),offset=(320-s)/2;
  const cut=detail&&cas, [a,b,r,t]=cut?cas.crop:[offset,offset,offset+s,offset+s];
  const ratio=320/Math.max(r-a,t-b), w=Math.round((r-a)*ratio), h=Math.round((t-b)*ratio);
  canvases.forEach((c,i)=>{
   c.width=w;c.height=h;
   const ctx=c.getContext('2d');ctx.drawImage(sheet,x[view-1]+a,y[i]+b,r-a,t-b,0,0,w,h);
   if(cut)for(const [l,u,j,v] of cas.boxes){
    ctx.strokeStyle='#e11c2e';ctx.lineWidth=2;
    ctx.strokeRect((l-a)*w/(r-a),(u-b)*h/(t-b),(j-l)*w/(r-a),(v-u)*h/(t-b))
   }
  })
 }
 const hash='#'+item.key+(view?'/N'+view:'');if(location.hash!==hash)location.replace(hash);
}
function show(i,highlight=false){
 detail=highlight;
 pos=(i+rows.length)%rows.length;const r=rows[pos];obj.value=r.oid;
 seed.replaceChildren();rows.forEach((it,j)=>{if(it.oid===r.oid)seed.add(new Option('种子 '+it.seed,j))});seed.value=pos;
 $('status').textContent=(pos+1)+' / '+rows.length+'　'+r.group+'物体';
 const url='plates/'+r.key+'.png';$('raw').href=url;sheet.alt=r.label+' 六个新机位';
 loaded=false;const request=++req;
 $('alert').textContent='';sheet.onload=()=>{if(request===req){loaded=true;update()}};
 sheet.onerror=()=>{$('alert').textContent='无法读取 '+url};sheet.src=url;update()
}
sheet.onclick=e=>{
 if(!loaded)return;
 const box=sheet.getBoundingClientRect(), u=(e.clientX-box.left)*sheet.naturalWidth/box.width, v=(e.clientY-box.top)*sheet.naturalHeight/box.height;
 const i=x.findIndex(k=>u>=k&&u<k+320);
 if(i<0||!y.some(k=>v>=k&&v<k+320))return;
 view=i+1;factor=1;detail=false;update();$('angles').scrollIntoView({block:'center'});
};
obj.onchange=()=>{let i=rows.findIndex(r=>r.oid===obj.value&&r.seed===rows[pos].seed);show(i<0?rows.findIndex(r=>r.oid===obj.value):i)};
seed.onchange=()=>show(+seed.value);
$('prev').onclick=()=>show(pos-1);$('next').onclick=()=>show(pos+1);
document.addEventListener('keydown',e=>{
 if(e.target.tagName==='SELECT'||e.altKey||e.ctrlKey||e.metaKey)return;
 if(e.key==='ArrowLeft')show(pos-1);if(e.key==='ArrowRight')show(pos+1);
 if(/^[0-6]$/.test(e.key)){view=+e.key;factor=1;detail=false;update()}
});
function fromHash(){
 const [k,s]=location.hash.slice(1).split('/'), i=rows.findIndex(r=>r.key===k);
 const v=/^N[1-6]$/.test(s)?+s[1]:0;
 if(i===pos&&v===view&&sheet.getAttribute('src'))return;
 view=v;factor=1;show(i>=0?i:0)
}
window.addEventListener('hashchange',fromHash);fromHash()
</script></html>"""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strict",action="store_true")
    p.add_argument("--force",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--cases",type=Path,default=ROOT/"cases.json")
    args=p.parse_args()
    info=available()
    cases=selections(args.cases,info)
    dst=args.out/"plates"
    dst.mkdir(parents=True,exist_ok=True)
    rows=[]
    for k,r in sorted(info.items(),key=lambda item:(item[1]["oid"],item[1]["seed"])):
        found=sources(r,args.strict)
        if found is None:
            continue
        paths,m=found
        plate(paths,m,dst/(k+".png"),args.force)
        rows.append(dict(**r,group=m["group"]))
    if not rows:
        print("No complete calibrated render yet.")
        return
    ready={r["key"] for r in rows}
    selected=[c for c in cases if c["key"] in ready]
    if selected:
        overview(selected,info,args.out)
    data=dict(rows=rows,angles=ANGLES,x=X,y=Y,cases=selected)
    page=PAGE.replace("__DATA__",json.dumps(data,ensure_ascii=False).replace("<","\\u003c"))
    with NamedTemporaryFile(mode="w",encoding="utf8",delete=False,dir=args.out) as fp:
        fp.write(page)
    Path(fp.name).replace(args.out/"index.html")
    print(f"{len(rows)} complete samples, {6*len(rows)} held-out angles, {len(selected)} selected examples")


if __name__=="__main__":
    main()
