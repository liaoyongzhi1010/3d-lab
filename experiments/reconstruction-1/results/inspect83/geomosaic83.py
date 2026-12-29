"""Render the fixed 17-case GeoLRM comparison on the *new* cameras.

Run python3 -B geomosaic83.py while the transfers are in progress.
Run python3 -B geomosaic83.py --strict after all 17 transfers are complete.
Pillow and a CJK font are needed. No model execution, no GT-based selection.
"""
from pathlib import Path
from statistics import mean
from functools import lru_cache
from tempfile import NamedTemporaryFile
import argparse
import csv
import hashlib
import json
import os
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CH3_PROJECT", HERE.parent))
BASE = Path(os.environ.get("CH3_BASELINE", ROOT / "inspect77"))
GEO = Path(os.environ.get("CH3_GEO", ROOT / "inspect80"))
FONT = os.environ.get("CJK_FONT","/System/Library/Fonts/Hiragino Sans GB.ttc")
INK, SLATE, GREEN, BLUE = "#122E46","#455F74","#006B5E","#235599"
LINE = '#C4D4DF'
ANGLES = [[90,0],[270,0],[115,12],[190,15],[305,0],[40,0]]
COLS = [335+j*327 for j in range(6)]
ROWS = [157+j*327 for j in range(3)]
STYLES = [('F','固定深度引导',BLUE,'#EAF2FC'),
          ('S','局部外观校正',GREEN,'#E5F5F1'),
          ('GT','真值渲染',SLATE,'#EFF2F5')]

def check(value, why):
    if not value:
        raise ValueError(str(why))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")

def sources(k, item, arm='S'):
    oid, seed = item['id'], item['seed']
    gt = BASE/'gt'/oid
    g = read(gt/'meta.json')
    check(g['angles']==ANGLES and g['source_verified'] and g['verified_standard_views']==6, gt)
    check(g['rgb']==digest(gt/'novel.png') and g['mask']==digest(gt/'mask.png'),gt)
    raw = rgb(gt/'novel.png')
    check(raw.size==(1920,320),gt)
    truth = [raw.crop((320*i,0,320*(i+1),320)) for i in range(6)]
    proposal = HERE/'runs'/f'{k}-{arm}'
    meta = read(proposal/'meta.json')
    check(meta['rgb']==digest(proposal/'rgb.png') and meta['arm']==arm,proposal)
    check(meta['source_rgb']==item['F'][1] and meta['depth']==item['depth'] and
          meta['reference']==item['reference'] and meta['id']==oid and meta['seed']==seed,proposal)
    frames,stats,records = [],[],[]
    checks = dict(key=k, gt=g['rgb'], models=['F',arm,'GT'], scores=[],
                  script=digest(Path(__file__)), font=FONT)
    for folder, sha in [(GEO/'geo'/k,item['F'][1]), (HERE/'geo'/f'{k}-{arm}',meta['rgb'])]:
        rec, scores = read(folder/'record.json'), read(folder/'scores.json')
        check(rec['model']=='geo' and rec['angles']==ANGLES and rec['source']==sha, folder)
        check(rec['id']==scores['id']==oid and rec['seed']==scores['seed']==seed,folder)
        check(scores['record']==digest(folder/'record.json') and scores['gt']==g['rgb']
              and scores['gtmask']==g['mask'],folder)
        check([r['view'] for r in scores['views']]==[1,2,3,4,5,6],folder)
        paths=[folder/f'N{i}.png' for i in range(1,7)]
        check([digest(p) for p in paths]==rec['render'],folder)
        frames.append([rgb(p) for p in paths])
        check(all(im.size==(320,320) for im in frames[-1]),folder)
        stats.append([mean(q[m] for q in scores['views']) for m in ('iou','lpips')])
        records.append((rec['adapter'],rec['script'],scores['script']))
        checks['scores'].append(digest(folder/'scores.json'))
    check(records[0]==records[1], (k,'mismatched renderer or scorer',records))
    return frames+[truth],stats,checks

@lru_cache(None)
def font(size, bold):
    try:
        return ImageFont.truetype(FONT,size,index=int(bold))
    except OSError:
        return ImageFont.truetype(FONT,size)

def label(draw,x,y,txt,size,color=INK,bold=False,anchor='mm',limit=None):
    while limit and size>12 and draw.textlength(txt,font=font(size,bold))>limit:
        size-=1
    draw.text((x,y),txt,fill=color,font=font(size,bold),anchor=anchor,
              stroke_width=int(bold),stroke_fill=color)

def save(canvas,path,meta):
    info=PngImagePlugin.PngInfo()
    info.add_text('sources',json.dumps(meta,sort_keys=True))
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        canvas.save(f,format="PNG",pnginfo=info)
    Path(f.name).replace(path)

def overview(k,name,frames,stats):
    w,h=COLS[-1]+344,ROWS[-1]+400
    canvas=Image.new('RGB',(w,h),'white')
    d=ImageDraw.Draw(canvas)
    oid,seed=k.split('-')
    label(d,24,45,f'{name}   /   {oid}',40,INK,True,'lm',920)
    label(d,w-24,45,f'GeoLRM   ·   3DGS 新机位对照   ·   种子 {seed}',30,GREEN,True,'rm')
    d.line((24,89,w-24,89),fill=LINE,width=2)
    label(d,24,122,'生成条件和评估',25,SLATE,True,'lm')
    for j,(a,e) in enumerate(ANGLES):
        label(d,COLS[j]+160,122,f'N{j+1}     {a}°  /  {e}°',25,SLATE,True)
    for i,(tag,method,color,bg) in enumerate(STYLES):
        y=ROWS[i]
        d.rounded_rectangle((24,y,COLS[0]-8,y+319),radius=15,fill=bg)
        label(d,175,y+62,tag,44,color,True)
        label(d,175,y+126,method,32,color,True)
        if i<2:
            for hgt,m,s in [(212,'IoU    ↑',stats[i][0]),(258,'LPIPS ↓',stats[i][1])]:
                label(d,60,y+hgt,m,24,SLATE,False,'lm')
                label(d,290,y+hgt,f'{s:.4f}',26,INK,True,'rm')
        else:
            label(d,175,y+213,'只用于评分和对照',24,SLATE)
            label(d,175,y+257,'同一组新机位',24,SLATE)
        for j,im in enumerate(frames[i]):
            canvas.paste(im,(COLS[j],y))
    label(d,24,h-39,'F 和 S 使用同一重建器。每列为相同的方位角和仰角，每格保留完整的 320 × 320 像素。',24,SLATE,False,'lm')
    label(d,w-24,h-39,'左侧指标为本组六个新机位的均值',24,SLATE,False,'rm')
    return canvas

def dashed(draw,rectangle):
    a,b,c,d=rectangle
    for col,lw in [('white',6),('#DA1224',4)]:
        for x in range(a,c,16):
            for y in (b,d):
                draw.line((x,y,min(x+11,c),y),col,lw)
        for y in range(b,d,16):
            for x in (a,c):
                draw.line((x,y,x,min(y+11,d)),col,lw)

WINDOW = (60,48,260,180)
BOXES = [(111,81,188,137),(105,87,183,143)]
def detail(frames):
    width=1482
    canvas=Image.new('RGB',(width,842),'white')
    d=ImageDraw.Draw(canvas)
    label(d,25,43,'举手玩偶的正面和背面',38,INK,True,'lm')
    label(d,width-25,45,'H05   /   种子 123   ·   GeoLRM 新机位',25,GREEN,True,'rm')
    d.line((25,87,width-25,87),fill=LINE,width=2)
    for i,(tag,method,color,bg) in enumerate(STYLES):
        x=238+i*410
        label(d,x+200,127,tag+'    '+method,28,color,True)
        for j in [0,1]:
            y=164+279*j
            tile=frames[i][j].crop(WINDOW).resize((400,264),Image.Resampling.LANCZOS)
            canvas.paste(tile,(x,y))
            rect=[(x if q%2==0 else y)+2*(p-WINDOW[q%2]) for q,p in enumerate(BOXES[j])]
            dashed(d,rect)
    for j,(title,az,subtitle) in enumerate([('正面','90° / 0°','观察五官保留'),('背面','270° / 0°','检查重复五官')]):
        y=164+279*j
        d.rounded_rectangle((24,y,227,y+263),radius=14,fill='#EFF2F5')
        label(d,125,y+72,'N'+str(j+1)+'   '+title,31,INK,True)
        label(d,125,y+132,az,26,SLATE)
        label(d,125,y+194,subtitle,23,SLATE)
    d.line((25,736,width-25,736),fill=LINE,width=2)
    label(d,25,775,'每格截取相同位置的 200 × 132 像素，等比例放大两倍。红框仅用于观察，不参与生成或评分。',23,SLATE,False,'lm')
    label(d,25,813,'N1、N2 是重建后的新视角，方位角相差 180°。原始六张生成图采用另一组机位。',22,SLATE,False,'lm')
    return canvas

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict',action='store_true')
    args=parser.parse_args()
    plan={f"{r['id']}-{r['seed']}":r for r in read(BASE/'plan.json')}
    with (BASE/'stage-objects.csv').open(encoding='utf-8-sig') as f:
        names={r['id']:r['label'] for r in csv.DictReader(f)}
    names['H19']='反向举臂玩偶'
    want=(HERE/'recon83.txt').read_text().split()
    check(len(want)==len(set(want))==17 and 'H05-123-S' in want, 'Expected 17 distinct scheduled groups')
    dest=HERE/'downstream'
    dest.mkdir(exist_ok=True)
    count=0
    for tag in want:
        k,arm=tag.rsplit('-',1)
        check(k in plan and arm=='S',tag)
        if not (HERE/'geo'/tag/'scores.json').is_file():
            check(not args.strict,'Waiting for '+tag)
            continue
        frames,stats,meta=sources(k,plan[k])
        save(overview(k,names[plan[k]['id']],frames,stats),dest/(k+'.png'),meta)
        if k=='H05-123':
            save(detail(frames),dest/(k+'-detail.png'),dict(meta,crop=WINDOW,boxes=BOXES))
        count+=1
    print('GeoLRM comparison plates',count,'of',len(want))

if __name__=='__main__':
    main()
