"""Offline comparison of A/F/S/GT from the immutable F archive and completed S runs.
python3 -B final83.py         # entire archive including H05-detail.png
python3 -B final83.py --detail-only
"""
import argparse,csv,json
from pathlib import Path
from tempfile import NamedTemporaryFile
from PIL import Image,ImageDraw,ImageChops
from visual83 import (HERE,BASE,INK,SLATE,GREEN,BLUE,EDGE,PANEL,ANGLES,
                      read,digest,findfile,archive,check,save,label,dashed)
OUT=HERE/'final'
METHOD='跨表面重复细节局部校正'
STYLE={'A':('无深度引导','Zero123++',SLATE,'#edf2f6'),
       'F':('固定深度引导','深度权重 0.75',BLUE,'#eaf2fc'),
       'S':(METHOD,'在 F 上进行校正',GREEN,'#e4f4ef'),
       'GT':('真值图','仅用于评估',SLATE,'#edf2f6')}
def tile(grid,v):
    x,y=(v-1)%2*320,(v-1)//2*320
    return grid.crop((x,y,x+320,y+320))
def getdata(row):
    obj=row['id'];key=obj+'-'+str(row['seed'])
    d=HERE/'runs'/(key+'-S')
    m=read(d/'meta.json')
    paths={'A':archive(row,'A'),'F':archive(row,'F'),'S':d/'rgb.png',
           'GT':findfile(f'inspect65/bases/{obj}/GT.png')}
    ref=findfile(f'inspect65/bases/{obj}/input.png')
    source=read(BASE/'gt'/obj/'meta.json')
    change=d/'change.png'
    check((m['id'],m['seed'],m['arm'])==(obj,row['seed'],'S'),key)
    check(source['input']==digest(ref) and source['gt']==digest(paths['GT']),key)
    check(m['source_rgb']==digest(paths['F']) and m['rgb']==digest(paths['S']),key)
    check(m['modified']==digest(change) and m['depth']==row['depth'] and m['reference']==row['reference'],key)
    imgs={k:Image.open(f).convert('RGB') for k,f in paths.items()}
    mask=Image.open(change).convert('L')
    check(all(i.size==(640,960) for i in [*imgs.values(),mask]),key)
    channels=ImageChops.difference(imgs['F'],imgs['S']).split()
    delta=ImageChops.lighter(channels[0],ImageChops.lighter(channels[1],channels[2])).point(lambda z:255 if z else 0)
    check(ImageChops.subtract(delta,mask).getbbox() is None,key+' change outside mask')
    actual=ImageChops.multiply(mask,delta)
    boxes={v:b for v in range(1,7) if (b:=tile(actual,v).getbbox())}
    stats=dict(key=key,files={k:digest(f) for k,f in paths.items()},input=digest(ref),
               mask=m['modified'],boxes=boxes,pixels=actual.histogram()[255],code=digest(Path(__file__)))
    return imgs,ref,stats
def input_tile(im,source):
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((20,18,284,235),14,fill=PANEL)
    rgba=Image.open(source).convert('RGBA')
    patch=rgba.crop(rgba.getchannel('A').getbbox())
    patch.thumbnail((216,155),Image.Resampling.LANCZOS)
    im.paste(patch,(152-patch.width//2,107-patch.height//2),patch)
    label(d,152,209,'输入原图',22,INK,True)
def row_caption(d,arm,y,h):
    title,sub,color,bg=STYLE[arm]
    d.rounded_rectangle((20,y,284,y+h-1),10,fill=bg)
    label(d,152,y+h//2-60,arm,43,color,True)
    label(d,152,y+h//2+5,title,28,color,True,width=242)
    label(d,152,y+h//2+56,sub,23,SLATE)
def outline(d,b,x,y,scale=1,ox=0,oy=0):
    a,t,c,r=b
    a,t,c,r=max(2,a-7),max(2,t-7),min(317,c+7),min(317,r+7)
    dashed(d,(x+(a-ox)*scale,y+(t-oy)*scale,x+(c-ox)*scale,y+(r-oy)*scale))
def detail(data):
    imgs,ref,stats=data
    check(set(stats['boxes'])=={4,5},'The H05-123 crop assessment must be reviewed')
    im=Image.new('RGB',(1754,1313),'white');d=ImageDraw.Draw(im)
    input_tile(im,ref)
    label(d,304,53,'举手玩偶的正面与背面',42,INK,True,'lm')
    label(d,1730,55,'H05   /   种子 123',30,SLATE,True,'rm')
    label(d,304,123,'V2 的正面眼睛完整保留。V4、V5 背面重复的深色眼斑消失，头部仍有轻微色差。',26,INK,False,'lm')
    d.line((304,161,1730,161),EDGE,2)
    for i,(v,name) in enumerate([(2,'正面   ·   保留眼睛'),(4,'背面   ·   去除重复眼斑'),(5,'背面   ·   去除重复眼斑')]):
        x=304+i*478
        label(d,x+234,207,'V'+str(v)+'   '+name,27,GREEN if v!=2 else BLUE,True)
    for r,arm in enumerate(('F','S','GT')):
        y=250+r*332
        row_caption(d,arm,y,324)
        for col,v in enumerate((2,4,5)):
            x=304+478*col
            thumb=tile(imgs[arm],v).crop((78,56,234,164)).resize((468,324),Image.Resampling.LANCZOS)
            im.paste(thumb,(x,y))
            if arm in ('F','S') and v in stats['boxes']:
                outline(d,stats['boxes'][v],x,y,3,78,56)
    label(d,24,1277,'同机位按相同坐标放大 3 倍。红框标示 F 到 S 实际发生变化的范围。真值图仅用于对照。',24,SLATE,False,'lm')
    save(im,OUT/'H05-detail.png',stats)
def plate(row,name,data):
    import io,base64
    imgs,ref,stats=data
    key=stats['key'];boxes=stats['boxes']
    w=2296;h=1637
    im=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(im)
    input_tile(im,ref)
    label(d,304,52,METHOD,43,INK,True,'lm')
    label(d,w-24,52,f"{name}    /    {row['id']}    /    种子 {row['seed']}",30,GREEN,True,'rm')
    views='、'.join('V'+str(v) for v in boxes)
    desc=('F 与 S 的像素差异出现在 '+views+'。红框标示变化范围，需参照 GT 判断变化是否正确。'
          if boxes else 'F 与 S 的六个视角逐像素相同。本组保留原始固定引导结果。')
    label(d,304,118,desc,26,SLATE,False,'lm')
    d.line((304,161,w-24,161),EDGE,2)
    for j,(az,el) in enumerate(ANGLES):
        label(d,464+j*329,208,f'V{j+1}    {az}°  /  {el}°',28,INK,True)
    overlays=[]
    for i,arm in enumerate(('A','F','S','GT')):
        y=250+i*328
        row_caption(d,arm,y,320)
        for v in range(1,7):
            x=304+329*(v-1)
            patch=tile(imgs[arm],v)
            im.paste(patch,(x,y))
            if arm in ('F','S') and v in boxes:
                a,t,c,b=boxes[v]
                rect=(max(0,a-12),max(0,t-12),min(320,c+12),min(320,b+12))
                f=io.BytesIO()
                patch.crop(rect).save(f,'PNG')
                overlays.append([x+rect[0],y+rect[1],base64.b64encode(f.getvalue()).decode()])
                outline(d,boxes[v],x,y)
    label(d,24,h-41,'每列为同一生成机位。单格保留完整的 320 × 320 像素。标题下方的角度依次为方位角和仰角。',23,SLATE,False,'lm')
    label(d,w-24,h-41,f"变化像素   {stats['pixels']:,}   /   614,400",24,INK,True,'rm')
    save(im,OUT/'plates'/(key+'.png'),stats)
    return dict(key=key,name=name,file=f'plates/{key}.png',views=views,pixels=stats['pixels'],restore=overlays)

PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · __METHOD__</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7f9;color:#132e47;font:16px/1.5 -apple-system,BlinkMacSystemFont,'PingFang SC',Arial,sans-serif}
header,main{max-width:1670px;margin:auto;padding:14px 3vw}header{padding-bottom:0}
h1{font-size:clamp(22px,3vw,31px);margin:0}p{margin:4px 0;color:#435c71}nav,.tools{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:10px}
button,select,a{font:inherit;border:1px solid #bdcfda;background:white;color:#164f68;border-radius:8px;padding:5px 12px;text-decoration:none;cursor:pointer;min-height:36px;max-width:100%}
button:hover,a:hover,button[aria-pressed=true]{color:white;background:#00675e;border-color:#00675e}button:disabled{opacity:.55;cursor:default}
figure{margin:0;background:white;border:1px solid #d8e3e9;border-radius:10px;overflow:auto}
canvas{display:block;width:100%;height:auto;cursor:zoom-in}figure.large canvas{width:auto;max-width:none;cursor:zoom-out}
#where{font-variant-numeric:tabular-nums;color:#45647a;margin-right:4px}#status{font-size:15px;color:#00675e;font-weight:600}
a:focus-visible,button:focus-visible,select:focus-visible{outline:3px solid #df8516}
@media(max-width:580px){header,main{padding:10px}button,select,a{padding:6px 10px;font-size:15px}p{font-size:14px}.tools,nav{gap:6px}#case{width:100%}}
</style>
<header><h1>第三章 · __METHOD__</h1>
<p id="summary"></p>
<nav aria-label="选择案例"><select id="filter" aria-label="按变化筛选"><option value="all">全部案例</option><option value="changed">有像素变化</option><option value="same">无像素变化</option></select>
<select id="case" aria-label="物体与种子"></select>
<button id="prev">← 上一组</button><button id="next">下一组 →</button><span id="where"></span>
<button id="boxes" aria-pressed="true">隐藏红框</button><button id="zoom" aria-pressed="false">原尺寸</button>
<a id="original" target="_blank" rel="noopener">打开六视图</a><a href="H05-detail.png" target="_blank" rel="noopener">举手玩偶特写</a></nav>
<div class="tools"><span id="status"></span></div></header>
<main><figure id="wrap"><canvas id="sheet" width="2296" height="1637" role="img"></canvas></figure>
<p>点击图像放大，左右方向键切换案例。红框仅标示固定深度引导 F 和局部校正 S 之间实际发生变化的范围。</p>
<noscript>请启用 JavaScript 或直接打开 plates 文件夹查看所有原图。</noscript></main>
<script>
const data=__DATA__,get=id=>document.getElementById(id),menu=get('case'),pic=get('sheet'),wrap=get('wrap'),ctx=pic.getContext('2d');
const changed=data.filter(x=>x.pixels>0).length;
let rows=data,mark=true,ticket=0;
get('summary').textContent=[new Set(data.map(x=>x.key.split('-')[0])).size+' 件物体',data.length+' 组六视图',changed+' 组有像素变化',data.length-changed+' 组无像素变化','变化本身不代表改善'].join('　·　');
function loadImage(url){
 return new Promise((done,fail)=>{let im=new Image();im.onload=()=>done(im);im.onerror=fail;im.src=url});
}
async function render(n){
 const id=++ticket;
 const i=(n+rows.length)%rows.length,row=rows[i];menu.selectedIndex=i;
 get('where').textContent=(i+1)+' / '+rows.length;
 get('status').textContent=row.name+'　'+row.key+'　'+(row.pixels?'变化机位 '+row.views+'，共 '+row.pixels+' 个像素':'F 与 S 的六个视图逐像素相同');
 get('boxes').disabled=!row.pixels;
 get('original').href=row.file;pic.setAttribute('aria-label',menu.options[i].text);
 try{
   const [src,...patches]=await Promise.all([loadImage(row.file),...(mark?[]:row.restore.map(r=>loadImage('data:image/png;base64,'+r[2])))]);
   if(id!==ticket)return;
   ctx.drawImage(src,0,0);
   patches.forEach((im,j)=>ctx.drawImage(im,row.restore[j][0],row.restore[j][1]));
   wrap.scrollLeft=0;wrap.scrollTop=0;
 }catch(e){if(id===ticket){ctx.clearRect(0,0,pic.width,pic.height); get('status').textContent='加载失败，请检查 plates 目录中的 '+row.key+'.png';}}
}
function filter(){
 const mode=get('filter').value;
 rows=data.filter(d=>mode==='all'||Boolean(d.pixels)===(mode==='changed'));
 menu.replaceChildren();
 rows.forEach((d,i)=>menu.add(new Option(d.name+'　'+d.key+(d.pixels?'　· 有变化':''),String(i))));
 render(0);
}
function zoom(e){
 const rect=pic.getBoundingClientRect(),target=e.target===pic?(e.clientX-rect.left)/rect.width:0.5;
 const on=wrap.classList.toggle('large');
 get('zoom').textContent=on?'适应宽度':'原尺寸';get('zoom').setAttribute('aria-pressed',String(on));
 wrap.scrollLeft=on?pic.clientWidth*target-wrap.clientWidth/2:0;
}
get('boxes').onclick=()=>{mark=!mark;get('boxes').setAttribute('aria-pressed',String(mark));get('boxes').textContent=mark?'隐藏红框':'显示红框';render(menu.selectedIndex)};
menu.onchange=()=>render(menu.selectedIndex);get('filter').onchange=filter;
get('prev').onclick=()=>render(menu.selectedIndex-1);get('next').onclick=()=>render(menu.selectedIndex+1);
get('zoom').onclick=pic.onclick=zoom;
window.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT'||e.altKey||e.ctrlKey||e.metaKey)return;if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();render(menu.selectedIndex+(e.key==='ArrowRight'?1:-1))}});
filter();
</script></html>"""
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detail-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    rows=read(BASE/'plan.json')
    check(len(rows)==len({(r['id'],r['seed']) for r in rows})==78,'Unexpected plan')
    with (BASE/'stage-objects.csv').open(encoding='utf-8-sig') as f:
        names={r['id']:r['label'] for r in csv.DictReader(f)}
    names['H19']='反向举臂玩偶'
    rows.sort(key=lambda r:(r['id']!='H05',r['id'],r['seed']!=123,r['seed']))
    detail(getdata(rows[0]))
    if args.detail_only:return
    (OUT/'plates').mkdir(exist_ok=True)
    items=[plate(r,names[r['id']],getdata(r)) for r in rows]
    html=PAGE.replace('__METHOD__',METHOD).replace('__DATA__',json.dumps(items,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    with NamedTemporaryFile(dir=OUT,mode='w',encoding='utf-8',delete=False) as t:t.write(html)
    Path(t.name).replace(OUT/'index.html')
    print(len(items),'combinations,',sum(t['pixels']>0 for t in items),'changed,',sum(t['pixels'] for t in items),'modified pixels')
if __name__=='__main__':main()
