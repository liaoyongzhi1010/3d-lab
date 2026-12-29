"""Matched front-end panels. Run python3 -B priorfig84.py to build all available
panels, or add --rgb to require all three RGB comparisons. Needs overview84.py,
Pillow, NumPy and rsvg-convert. Set CH3_PROJECT to the parent of inspect65,
inspect69, inspect83 if data and scripts live separately.
"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from overview84 import HERE, ROOT, RIG, Svg, read, sha, INK, SUB, WHITE, TEAL, DEPTH, HAIR, BLUE, BLUE_BG

# Each rectangle is a manually selected, pixel-aligned region in the unmodified
# V2 image (half-open coordinates). It is shared across all rows, even for RGB.
CASES = {
    'H05': ('举手玩偶', '举臂与头部', (119, 56, 263, 176)),
    'X082': ('六柱椅背', '椅背空隙', (80, 73, 236, 203)),
    'X214': ('玩具马', '后腿与躯干', (42, 122, 198, 252)),
}
RED = '#FF443E'
ARMS = ('Splatter Image', 'TRELLIS', 'TGS', 'GT')
ANGLES = [list(k) for k in RIG]

def data(oid, require=False):
    row, = [r for r in read(HERE/'plan.json') if r['id'] == oid]
    key = f"{oid}-{row['seed']}"
    prior = HERE/'prior'/oid
    base = ROOT/'inspect65/bases'/oid
    gt = ROOT/'inspect69/conditions'/oid
    orig = ROOT/'inspect83/compare'/key
    inp = orig/'input.png'
    info = read(gt/'meta.json')
    assert sha(inp) == sha(base/'input.png') == info['input']
    assert sha(base/'reference.png') == row['reference'] == info['reference']
    assert sha(base/'raw.png') == row['depth'] == info['depth']
    assert info['angles_deg'] == ANGLES and sha(gt/'O.png') == info['O']
    assert sha(base/'GT.png') == sha(orig/'GT.png')
    assert sha(orig/'F.png') == row['F'][1]
    paths = [prior/'si.png', prior/'tre.png', base/'raw.png', gt/'O.png']
    masks = []
    for j, path in enumerate(paths):
        im = Image.open(path)
        assert im.size == (640, 960) and im.mode == 'RGBA'
        al = np.asarray(im.getchannel('A'))
        assert np.isin(al, (0,255)).all()
        m = al.reshape(3,320,2,320).transpose(0,2,1,3).reshape(6,320,320) > 127
        if j < 2:
            rec = read(path.with_suffix('.json'))
            assert rec['input_sha256'] == sha(inp) and rec['angles'] == ANGLES
            assert rec['area'] == m.sum((1,2)).tolist()
        masks.append(m)
    ious = [np.mean((m & masks[-1]).sum((1,2)) / (m | masks[-1]).sum((1,2))) for m in masks[:3]]
    rgb = []
    for a,p in zip(('SI','TR'),paths[:2]):
        d = HERE/'runs'/f'{key}-{a}'
        if not require and not (d/'meta.json').exists():
            return inp,paths,ious,None,row['seed']
        rec = read(d/'meta.json')
        assert rec['arm'] == a and rec['seed'] == row['seed'] and rec['id'] == oid
        assert rec['reference'] == row['reference'] and rec['depth'] == sha(p)
        assert rec['strength'] == .75 and rec['steps'] == 36 and rec['cfg'] == 4
        assert rec['rgb'] == sha(d/'rgb.png')
        rgb.append(d/'rgb.png')
    rgb += [orig/'F.png',orig/'GT.png']
    assert all(Image.open(p).size == (640,960) for p in rgb)
    return inp,paths,ious,rgb,row['seed']

def make(oid, inp, paths, ious, seed, rgb=False):
    title,focus,(x0,y0,x1,y1)=CASES[oid]
    assert (x1-x0)*5 == (y1-y0)*6
    s, gap, left, top = 280, 7, 526, 202
    zx = left + 6*(s+gap) + 14
    w,h = zx + 336 + 38, top + 4*(s+gap) + 90
    kind = '六视图生成' if rgb else '六视角预测深度'
    desc = f'固定引导 0.75    /    随机种子 {seed}' if rgb else '同一输入图    /    同一组目标相机'
    g = Svg(w,h,f'{kind}对比     {oid}    {title}',desc)
    g.t(135,162,'单张输入',32,INK,True)
    g.t(389,162,'几何前端',32,INK,True)
    for j,(az,el) in enumerate(RIG):
        cx = left + j*(s+gap) + s/2
        g.t(cx,143,f'V{j+1}',35,INK,True)
        g.t(cx,182,f'{az}°  /  {el:+d}°'.replace('-','−'),28,SUB)
    g.t(zx+168,143,'V2  局部放大',34,INK,True)
    g.t(zx+168,182,focus,28,SUB)
    cy = top + 2*(s+gap) - gap/2
    g.box(26,cy-138,218,276,BLUE_BG,r=10)
    g.fore(inp,43,cy-112,184,224)
    g.t(135,cy+195,oid,34,BLUE,True)
    g.t(135,cy+239,title,31,INK)
    for k,(name,p) in enumerate(zip(ARMS,paths)):
        y = top + k*(s+gap)
        col = TEAL if k==2 else INK
        lc = y+s/2
        g.t(389,lc-7,name,31 if k==0 else 36,col,True)
        if k==3: line='仅供评价'
        elif rgb: line='深度引导'
        else: line=f'IoU  {ious[k]:.4f}'
        g.t(389,lc+42,line,30,SUB)
        if k: g.line([(272,y-gap/2),(left-23,y-gap/2)],HAIR,2)
        for j in range(6):
            xx = left+j*(s+gap)
            if not rgb:g.box(xx,y,s,s,DEPTH)
            g.tile(p,xx,y,s,j)
            if j == 1:
                g.box(xx+x0*s/320,y+y0*s/320,(x1-x0)*s/320,(y1-y0)*s/320,'none',RED,1,4)
        if not rgb:g.box(zx,y,336,s,DEPTH)
        g.image(p,zx,y,336,s,(x0+320,y0,x1+320,y1))
    g.line([(40,h-74),(w-40,h-74)],HAIR,2)
    foot = '三种预测深度分别引导 Zero123++，参考图与采样条件相同。' if rgb else 'IoU 为六个机位前景掩码交并比的均值。各视角独立归一化，深色近、浅色远，蓝灰为背景。'
    g.t(40,h-26,foot,28,SUB,False,'start')
    g.t(w-40,h-26,'红框标记同一窗口，右侧等比例放大。',28,SUB,False,'end')
    g.save(('prior-rgb-' if rgb else 'prior-')+oid)

if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--rgb',action='store_true',help='require matching generated views and render RGB panels only')
    cli.add_argument('cases',nargs='*',help='IDs, defaults to H05 X082 X214')
    args = cli.parse_args()
    for oid in (args.cases or CASES):
        inp,depth,ious,rgb,seed=data(oid,args.rgb)
        if not args.rgb: make(oid,inp,depth,ious,seed)
        if rgb: make(oid,inp,rgb,ious,seed,True)
