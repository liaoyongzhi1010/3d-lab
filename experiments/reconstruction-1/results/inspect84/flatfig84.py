"""Local flat-depth ablation plate. No inference or substitute images.

python3 -B inspect84/flatfig84.py --check  # validate available data and layout, write nothing
python3 -B inspect84/flatfig84.py          # require real FL outputs and save figs/flat.png

Requires Pillow, NumPy and a Chinese font. Override CJK_FONT and CH3_PROJECT as needed.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('CH3_PROJECT', HERE.parent))
FONT = os.environ.get('CJK_FONT', '/System/Library/Fonts/Hiragino Sans GB.ttc')
OUT = HERE / 'figs/flat.png'
INK, SUB, TEAL, BLUE, BROWN = '#112F46', '#3D5A6E', '#006B61', '#2358A4', '#965019'
NAVY, HAIR, RED = '#203B4B', '#C6D5DE', '#D92038'
# Same V2 windows as the front-end figures. Bounds are half-open (x0,y0,x1,y1).
CASES = {
    'H05':  ('举手玩偶', '举臂与头部', (119, 56, 263, 176)),
    'X082': ('六柱椅背', '椅背空隙', (80, 73, 236, 203)),
    'X214': ('玩具马', '后腿与躯干', (42, 122, 198, 252)),
}
W, H, TILE = 2272, 1418, 320
XS = (239, 565, 912, 1238, 1564, 1890)
YS = (241, 585, 929)
V2 = (320, 0, 640, 320)
ORDER = ('depth_FL', 'depth_F', 'A', 'FL', 'F', 'GT')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def depth_means(path, flat=None):
    """Verify FL independently over all six original tiles, including alpha and background."""
    with Image.open(path) as src:
        require(src.mode == 'RGBA' and src.size == (640, 960), path)
        raw = np.asarray(src)
    if flat is not None:
        with Image.open(flat) as src:
            require(src.mode == 'RGBA' and src.size == (640, 960), flat)
            actual = np.asarray(src)
        require(np.array_equal(raw[:, :, 3], actual[:, :, 3]), f'Alpha changed in {flat}')
    means = []
    for y in (0, 320, 640):
        for x in (0, 320):
            tile = raw[y:y+320, x:x+320]
            fg = tile[:, :, 3] > 0
            require(fg.any(), f'Empty foreground in {path} at {x}, {y}')
            m = round(float(tile[:, :, 0][fg].mean()))
            means.append(m)
            if flat is not None:
                dst = actual[y:y+320, x:x+320]
                require(np.array_equal(dst[~fg], tile[~fg]), f'Background changed in {flat}')
                require(np.all(dst[fg, :3] == m), f'Incorrect foreground at {x}, {y} in {flat}')
    return means


def gather(row, scores, check):
    oid, seed = row['id'], row['seed']
    key = f'{oid}-{seed}'
    base, src = ROOT/'inspect65/bases'/oid, ROOT/'inspect83/compare'/key
    run = HERE/'runs'/f'{key}-FL'
    paths = {
        'input': src/'input.png', 'depth_FL': HERE/'prior'/oid/'flat.png', 'depth_F': base/'raw.png',
        'A': src/'A.png', 'FL': run/'rgb.png', 'F': src/'F.png', 'GT': src/'GT.png',
    }
    fixed = read(ROOT/'inspect65/runs'/key/'F.json')
    require(fixed['case'] == oid and fixed['seed'] == seed and fixed['arm'] == 'F', key)
    require(fixed['steps'] == 36 and fixed['base'] == .75 and fixed['delta'] == 0, key)
    require(sha(base/'reference.png') == row['reference'] == fixed['reference'], key)
    require(sha(paths['depth_F']) == row['depth'] == fixed['depth'], key)
    require(sha(paths['input']) == sha(base/'input.png') == fixed['input'], key)
    require(sha(paths['GT']) == sha(base/'GT.png'), key)
    require(sha(paths['F']) == row['F'][1] == fixed['rgb'], key)
    for arm in ('A','F'):
        require(scores[key, arm]['source'] == sha(paths[arm]), f'{key}-{arm} RGB hash')
    absent = [p for p in (paths['depth_FL'], paths['FL'], run/'meta.json') if not p.is_file()]
    if absent and not check:
        raise FileNotFoundError('FL outputs required, no plate written: '+', '.join(map(str, absent)))
    if not absent:
        meta = read(run/'meta.json')
        expected = dict(id=oid, seed=seed, arm='FL', reference=row['reference'], tgs_depth=row['depth'],
                        depth=sha(paths['depth_FL']), rgb=sha(paths['FL']), strength=.75, cfg=4, steps=36)
        for k, v in expected.items():
            require(meta[k] == v, f'{key} FL metadata mismatch: {k}')
    means = depth_means(paths['depth_F'], paths['depth_FL'] if paths['depth_FL'].exists() else None)
    for name, path in paths.items():
        if path in absent:
            continue
        with Image.open(path) as im:
            require(im.size == ((640, 640) if name == 'input' else (640, 960)), path)
            im.verify()
    status = 'waiting for ' + ', '.join(p.name for p in absent) if absent else 'FL verified'
    print(f'{key}   V2 mean {means[1]}   {status}')
    return paths, dict(key=key, id=oid, seed=seed, means=means, roi=CASES[oid][2],
                       source_sha256={k:sha(p) for k,p in paths.items() if p not in absent})


@lru_cache(None)
def font(size, bold):
    try:
        return ImageFont.truetype(FONT, size, index=int(bold))
    except OSError:
        return ImageFont.truetype(FONT, size)


def layout(rows, draw=None):
    """Check every text and tile bounding box before reading any FL panels into the figure."""
    boxes = []
    def claim(box, desc):
        x0,y0,x1,y1 = box
        require(0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H, (desc,box))
        for (l,t,r,b), other in boxes:
            require(x1 <= l or x0 >= r or y1 <= t or y0 >= b, f'{desc} overlaps {other}')
        boxes.append((box,desc))
    def text(x,y,s,sz=30,col=INK,bold=False,anchor='mm'):
        ft = font(sz,bold)
        l,t,r,b = ft.getbbox(s, anchor=anchor, stroke_width=int(bold))
        claim((x+l,y+t,x+r,y+b),s)
        if draw is not None:
            draw.text((x,y),s,anchor=anchor,font=ft,fill=col,stroke_width=int(bold),stroke_fill=col)
    text(36,56,'保留前景轮廓后，深度起伏有什么作用？',49,INK,True,'lm')
    text(W-58,57,'同机位对照    /    V2    方位角 90°    仰角 −20°',32,SUB,False,'rm')
    if draw is not None:
        draw.line((34,103,W-58,103),fill=HAIR,width=2)
        draw.rounded_rectangle((XS[0],120,XS[1]+320,169),8,'#EAF7F3')
        draw.rounded_rectangle((XS[2],120,XS[5]+320,169),8,'#EDF4FC')
        for y in YS[1:]:
            draw.line((34,y-12,W-58,y-12),fill=HAIR,width=2)
    text(562,144,'深度条件',29,TEAL,True)
    text(1561,144,'同一种子下的生成结果与真值',29,BLUE,True)
    text(118,205,'输入原图',30,INK,True)
    names = ('FL  逐视角均值','F  原始深度','A  无引导','FL  平坦深度','F  固定深度','GT  同机位真值')
    for x,s,c in zip(XS,names,(BROWN,TEAL,BLUE,BROWN,TEAL,SUB)):
        text(x+160,205,s,30,c,True)
    for y,(_,rec) in zip(YS,rows):
        oid=rec['id']
        name,focus,box=CASES[oid]
        require(0 <= box[0] < box[2] <= TILE and 0 <= box[1] < box[3] <= TILE,box)
        claim((31,y+2,205,y+157),oid+' input')
        if draw is not None:
            draw.rounded_rectangle((31,y+2,205,y+157),10,'#EDF4FC')
        text(118,y+188,oid+'  '+name,25,INK,True)
        text(118,y+225,'种子 '+str(rec['seed']),25,SUB)
        text(118,y+260,'FL 灰度 '+str(rec['means'][1]),24,BROWN)
        text(118,y+298,focus,25,SUB)
        for x in XS:
            claim((x,y,x+TILE,y+TILE),oid+' image')
    text(36,1303,'FL 与 F 共用同一组 TGS 前景轮廓。FL 将每个机位的非透明像素灰度统一为该机位的前景均值，取整后输入。',32,INK,False,'lm')
    text(36,1362,'两组深度引导强度均为 0.75，联合去噪 36 步。红框标出相同观察区。GT 仅供评价。',29,SUB,False,'lm')


def bracket(d,x,y,box):
    l,t,r,b=box
    for px,py,sx,sy in ((l,t,1,1),(r-1,t,-1,1),(l,b-1,1,-1),(r-1,b-1,-1,-1)):
        u,v=x+px,y+py
        points = [(u+20*sx,v),(u,v),(u,v+20*sy)]
        d.line(points,'white',width=7)
        d.line(points,RED,width=4)


def make(rows):
    page = Image.new('RGB',(W,H),'white')
    d = ImageDraw.Draw(page)
    layout(rows,d)
    for y,(paths,record) in zip(YS,rows):
        with Image.open(paths['input']) as im:
            src = im.convert('RGBA')
            src = src.crop(src.getchannel('A').getbbox())
            src.thumbnail((164,146),Image.Resampling.LANCZOS)
            page.paste(src,(118-src.width//2,y+79-src.height//2),src)
        for x,arm in zip(XS,ORDER):
            with Image.open(paths[arm]) as im:
                tile = im.crop(V2)
                if arm.startswith('depth_'):
                    bg = Image.new('RGB',tile.size,NAVY)
                    bg.paste(tile,(0,0),tile.getchannel('A'))
                    tile = bg
                page.paste(tile.convert('RGB'),(x,y))
            bracket(d,x,y,record['roi'])
    info=PngImagePlugin.PngInfo()
    info.add_text('provenance',json.dumps(dict(view='V2',order=ORDER,records=[meta for _,meta in rows])))
    buf=io.BytesIO()
    page.save(buf,format='PNG',pnginfo=info)
    buf.seek(0)
    with Image.open(buf) as check:
        check.verify()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_bytes(buf.getvalue())
    print(OUT)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check layout and available inputs only. No file is written.')
    args=parser.parse_args()
    plan=read(HERE/'flat-plan.json')
    with (ROOT/'inspect83/rgb-pairs.csv').open(encoding='utf-8-sig') as f:
        scores={(r['key'],r['arm']):r for r in csv.DictReader(f)}
    rows=[]
    for oid in CASES:
        record, = [r for r in plan if r['id']==oid]
        rows.append(gather(record,scores,args.check))
    layout(rows)
    if args.check:
        print('Layout and available inputs checked. No file written.')
    else:
        make(rows)


if __name__ == '__main__':
    main()
