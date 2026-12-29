"""Build self-contained 6-view report plates and an offline index from present files.

    python3 -B visual83.py --probe
    python3 -B visual83.py --probe --strict --out /tmp/visible83

The probe adds H05-123 V2/V4/V5 crops. The regular plates use complete 320 px
tiles. Missing arms are omitted. --strict rejects incomplete B/O comparisons.
No archive or experiment file is edited. Requires Pillow and a CJK font.
"""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv('CH3_PROJECT', HERE.parent))
BASE = Path(os.getenv('CH3_BASELINE',ROOT/'inspect77'))
ARCH = Path(os.getenv('CH3_ARCHIVE',ROOT/'inspect69/archive'))
REGIONS = Path(os.getenv('CH3_REGIONS',HERE/'regions.json' if (HERE/'regions.json').exists() else ROOT/'inspect75/regions.json'))
FONT = os.getenv('CJK_FONT','/System/Library/Fonts/Hiragino Sans GB.ttc')
INK, SLATE, GREEN, BLUE, WINE = '#122E46','#455F74','#006B5E','#235599','#8A3B25'
PANEL, EDGE, LIGHT = '#EEF4F7','#C4D4DF','#F5F8FB'
ANGLES = [(30,30),(90,-20),(150,30),(210,-20),(270,30),(330,-20)]
NAMES = {
 'A': ('无深度引导','Zero123++',SLATE,'#F2F5F7'),
 'F': ('固定深度引导','完整参考细节',BLUE,'#EAF2FC'),
 'E': ('参考眼区消融','仅作诊断',WINE,'#FCF0EB'),
 'D': ('等面积对照','仅作诊断',WINE,'#FCF0EB'),
 'B': ('全局弱化细节','所有位置',SLATE,'#EFF2F9'),
 'O': ('局部弱化细节','仅在明确遮挡处',GREEN,'#E5F5F1'),
 'GT': ('真值图','仅用于评估',SLATE,'#EFF2F5'),
}
def check(ok, message):
    if not ok:
        raise ValueError(str(message))
def read(p):
    return json.loads(p.read_text(encoding='utf-8'))
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def findfile(s):
    for base in (ARCH,ROOT):
        p=base/s
        if p.is_file():
            return p
    raise FileNotFoundError(str(s))
def archive(row,arm):
    s,h=row[arm]
    p=findfile(s)
    check(digest(p)==h,p)
    return p
def generated(runs,k,row,arm):
    folder=runs/(k+'-'+arm)
    p=folder/'rgb.png'
    if not p.is_file():
        return None
    meta=folder/'meta.json'
    if meta.is_file():
        m=read(meta)
        check(m.get('id',row['id'])==row['id'] and int(m.get('seed',row['seed']))==int(row['seed']),meta)
        check(m.get('arm',arm)==arm,meta)
        if 'rgb' in m:
            check(m['rgb']==digest(p),p)
    return p
@lru_cache(maxsize=None)
def font(size,bold=False):
    try:
        return ImageFont.truetype(FONT,size,index=int(bold))
    except OSError:
        return ImageFont.truetype(FONT,size)
def label(draw,x,y,s,px,color=INK,bold=False,at='mm',width=None):
    while width and px>11 and draw.textlength(s,font=font(px,bold))>width:
        px-=1
    draw.text((x,y),s,font=font(px,bold),anchor=at,fill=color,
              stroke_width=int(bold),stroke_fill=color)
def dashed(draw,rect):
    a,b,c,d=rect
    for ink,weight in [('white',5),('#DA1224',3)]:
        for i in range(a,c,14):
            for j in (b,d):
                draw.line((i,j,min(i+9,c),j),ink,weight)
        for j in range(b,d,14):
            for i in (a,c):
                draw.line((i,j,i,min(j+9,d)),ink,weight)
def save(img,p,info):
    data=PngImagePlugin.PngInfo()
    data.add_text('sources',json.dumps(info,sort_keys=True))
    with NamedTemporaryFile(dir=p.parent,delete=False) as f:
        img.save(f,'PNG',pnginfo=data)
    Path(f.name).replace(p)
def plate(dest,key,name,files,ref,boxes,probe,force):
    order=list(files)
    views=[2,4,5] if probe else list(range(1,7))
    window=(53,41,267,180) if probe else (0,0,320,320)
    dw,dh=(428,278) if probe else (320,320)
    meta=dict(key=key,name=name,views=views,window=window,arm=order,
              files={a:digest(p) for a,p in files.items()},ref=digest(ref),boxes=boxes,
              code=digest(Path(__file__)),font=FONT)
    if not force and dest.is_file():
        with Image.open(dest) as old:
            if old.info.get('sources')==json.dumps(meta,sort_keys=True):
                return
    left,top,pad,gap=300,264,24,8
    w=left+(dw+gap)*len(views)-gap+pad
    yend=top+(dh+gap)*len(order)-gap
    canvas=Image.new('RGB',(w,yend+79),'white')
    draw=ImageDraw.Draw(canvas)
    draw.rounded_rectangle((pad,18,left-12,top-13),16,fill=PANEL)
    with Image.open(ref) as raw:
        rgba=raw.convert('RGBA')
        crop=rgba.getchannel('A').getbbox()
        check(crop,ref)
        obj=rgba.crop(crop)
        obj.thumbnail((228,166),Image.Resampling.LANCZOS)
        canvas.paste(obj,((pad+left-12-obj.width)//2,(226-obj.height)//2),obj)
    label(draw,(pad+left-12)//2,224,'输入原图',23,INK,True)
    heading='参考图局部细节与背面五官' if probe else '参考细节引导的六视图对照'
    label(draw,left+4,50,heading,40,INK,True,'lm')
    label(draw,w-pad,51,name+'    /    '+key.rsplit('-',1)[0]+'    /    种子 '+key.rsplit('-',1)[1],28,GREEN,True,'rm',w-left-650)
    desc=('V2 观察正面五官，V4、V5 观察背面。各行按相同坐标裁切，放大至原图的两倍。' if probe
          else '每列为同一生成机位，单格保留完整的 320 × 320 像素。下方角度依次为方位角与仰角。')
    label(draw,left+4,119,desc,25,SLATE,False,'lm',w-left-40)
    draw.line((left,168,w-pad,168),fill=EDGE,width=2)
    for col,v in enumerate(views):
        x=left+(dw+gap)*col+dw//2
        az,el=ANGLES[v-1]
        label(draw,x,216,f'V{v}     {az}°  /  {el}°',26,INK,True)
    for r,arm in enumerate(order):
        top0=top+r*(dh+gap)
        ttl,sub,color,tint=NAMES[arm]
        draw.rounded_rectangle((pad,top0,left-10,top0+dh-1),10,fill=tint)
        x=(pad+left-10)//2
        label(draw,x,top0+dh//2-61,arm,42,color,True)
        label(draw,x,top0+dh//2+7,ttl,29,color,True)
        label(draw,x,top0+dh//2+56,sub,23,SLATE)
        with Image.open(files[arm]) as image:
            check(image.size==(640,960),files[arm])
            grid=image.convert('RGB')
        for j,v in enumerate(views):
            ox,oy=((v-1)%2)*320,((v-1)//2)*320
            lx,ty,rx,by=window
            tile=grid.crop((ox+lx,oy+ty,ox+rx,oy+by))
            if probe:
                tile=tile.resize((dw,dh),Image.Resampling.LANCZOS)
            x0=left+(dw+gap)*j
            canvas.paste(tile,(x0,top0))
            if str(v) in boxes:
                a,b,ww,hh=boxes[str(v)]
                factor=2 if probe else 1
                x=x0+(a-lx)*factor
                y=top0+(b-ty)*factor
                dashed(draw,(x-4,y-4,x+ww*factor+4,y+hh*factor+4))
    note=('红色虚框只标示同一观察区域。请结合真值检查背面是否出现眼睛，并确认正面细节是否保留。'
          if boxes else '逐列对照生成图与真值，同时检查不同视角中的物体结构、局部纹理及遮挡关系。')
    label(draw,pad,yend+39,note,22,SLATE,False,'lm',w-2*pad)
    save(canvas,dest,meta)

PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · 参考外观引导对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f7;color:#132e47;font:16px/1.5 -apple-system,BlinkMacSystemFont,'PingFang SC',Arial,sans-serif}
header,main{max-width:1700px;margin:auto;padding:16px 3vw}header{padding-bottom:0}
h1{font-size:clamp(22px,3vw,32px);margin:0}p{margin:5px 0;color:#435c71}nav,.tools{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:12px}
button,select,a{font:inherit;border:1px solid #bdcfda;background:white;color:#164f68;border-radius:8px;padding:6px 12px;text-decoration:none;cursor:pointer;min-height:38px;max-width:100%}
button:hover,a:hover,button[aria-pressed=true]{color:white;background:#00675e;border-color:#00675e}
#wrap{background:white;border:1px solid #d8e3e9;border-radius:10px;overflow:auto}
img{display:block;width:100%;height:auto;cursor:zoom-in}#wrap.large img{width:auto;max-width:none;cursor:zoom-out}
#where{font-variant-numeric:tabular-nums;color:#45647a;margin-right:4px}
#status{font-size:14px}#tag{color:#00675e;font-weight:650}a:focus-visible,button:focus-visible,select:focus-visible{outline:3px solid #df8516}
@media(max-width:560px){header,main{padding:10px}button,select,a{padding:6px 10px;font-size:15px}p{font-size:14px}.tools,nav{gap:6px}#case{width:100%}}
</style>
<header><h1>第三章 · 参考外观引导对照</h1>
<p id="summary"></p>
<nav aria-label="选择案例"><select id="case" aria-label="物体与种子"></select>
<button id="prev">← 上一组</button><button id="next">下一组 →</button><span id="where"></span>
<button id="zoom" aria-pressed="false">原尺寸</button><a id="original" target="_blank" rel="noopener">打开原图</a></nav>
<div class="tools"><span id="tag"></span><span id="status"></span></div></header>
<main><div id="wrap"><img id="sheet" alt=""></div><p>点击图像切换原尺寸。左右方向键可切换案例。原始六视图按 V1 至 V6 排列，红框只标示观察位置。</p>
<noscript>请启用 JavaScript 或直接打开 plates 文件夹查看所有原图。</noscript></main>
<script>
const data=__DATA__,get=id=>document.getElementById(id),menu=get('case'),pic=get('sheet'),wrap=get('wrap');
const regular=data.filter(x=>!x.probe);
get('summary').textContent=[regular.length+' 组六视图',regular.filter(x=>x.arms.includes('B')&&x.arms.includes('O')).length+' 组含完整 B 与 O 对照',data.length>regular.length?'另有玩偶诊断图':''].filter(Boolean).join('　·　');
data.forEach((d,i)=>menu.add(new Option(d.name+'　'+d.key+(d.probe?'　局部诊断':''),String(i))));
function render(n){
 let i=(n+data.length)%data.length, row=data[i];menu.selectedIndex=i;
 get('where').textContent=(i+1)+' / '+data.length;
 get('tag').textContent=row.probe?'局部诊断':'完整六视图';
 get('status').textContent=row.arms.join('  ·  ');
 get('original').href=row.file; pic.src=row.file;pic.alt=menu.options[i].text;
 wrap.scrollLeft=0;wrap.scrollTop=0;
}
function zoom(e){
 const rect=pic.getBoundingClientRect(),target=e.target===pic?(e.clientX-rect.left)/rect.width:0.5;
 const on=wrap.classList.toggle('large');
 get('zoom').textContent=on?'适应宽度':'原尺寸'; get('zoom').setAttribute('aria-pressed',String(on));
 wrap.scrollLeft=on?pic.clientWidth*target-wrap.clientWidth/2:0;
}
menu.onchange=()=>render(menu.selectedIndex);
get('prev').onclick=()=>render(menu.selectedIndex-1);get('next').onclick=()=>render(menu.selectedIndex+1);
get('zoom').onclick=pic.onclick=zoom;
window.addEventListener('keydown',e=>{if(e.target===menu||e.altKey||e.ctrlKey||e.metaKey)return;if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();render(menu.selectedIndex+(e.key==='ArrowRight'?1:-1))}});
render(0);
</script></html>"""
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe',action='store_true',help='Include H05-123 reference ablations')
    parser.add_argument('--strict',action='store_true',help='Require B and O for all returned regular cases')
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--runs',type=Path,default=HERE/'runs')
    opt=parser.parse_args()
    rows=read(BASE/'plan.json')
    with (BASE/'stage-objects.csv').open(encoding='utf-8-sig') as f:
        names={r['id']:r['label'] for r in csv.DictReader(f)}
    names['H19']='反向举臂玩偶'
    regions=read(REGIONS)
    plates=opt.out/'plates'
    plates.mkdir(parents=True,exist_ok=True)
    gallery=[]
    for row in sorted(rows,key=lambda r:(r['id']!='H05',r['seed']!=123,r['id'],r['seed'])):
        obj=row['id'];key=f"{obj}-{row['seed']}"
        probe=opt.probe and key=='H05-123'
        arms={arm:generated(opt.runs,key,row,arm) for arm in (['B','O','E','D'] if probe else ['B','O'])}
        active=bool(arms['B'] or arms['O'])
        if not active and not probe:
            continue
        if active and opt.strict:
            check(arms['B'] and arms['O'],key+' incomplete B/O')
        arms.update(A=archive(row,'A'),F=archive(row,'F'),GT=findfile(f'inspect65/bases/{obj}/GT.png'))
        ref=findfile(f'inspect65/bases/{obj}/input.png')
        meta=BASE/'gt'/obj/'meta.json'
        if meta.exists():
            m=read(meta)
            check(m['input']==digest(ref) and m['gt']==digest(arms['GT']),key+' input or GT mismatch')
        boxes=regions.get(obj,{}).get('query',{}) if obj in ('H05','H01','H19','H14','H15') else {}
        for partial in ([True,False] if probe and active else [probe]):
            order=('F','E','D','B','O','GT') if partial else ('A','F','B','O','GT')
            files={a:arms[a] for a in order if arms[a]}
            f='probe.png' if partial else 'plates/'+key+'.png'
            plate(opt.out/f,key,names[obj],files,ref,boxes,partial,opt.force)
            gallery.append(dict(key=key,name=names[obj],file=f,probe=partial,arms=list(files)))
    if not gallery:
        print('No B/O outputs available yet. Use --probe for H05-123.')
        return
    page=PAGE.replace('__DATA__',json.dumps(gallery,ensure_ascii=False).replace('<','\\u003c'))
    with NamedTemporaryFile(mode='w',encoding='utf8',dir=opt.out,delete=False) as tmp:
        tmp.write(page)
    Path(tmp.name).replace(opt.out/'index.html')
    print(len(gallery),'plates;',sum('B' in g['arms'] and 'O' in g['arms'] and not g['probe'] for g in gallery),'complete B/O comparisons')
if __name__=='__main__':
    main()
