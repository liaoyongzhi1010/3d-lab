"""Compare GeoLRM renders at six held-out cameras, varying only the geometry
front end that supplied the depth conditions. Run python3 -B priorgeo84.py.
Requires overview84.py, Pillow and rsvg-convert. Set CH3_PROJECT to the parent
of inspect77/inspect80/inspect83 if the archived inputs are stored separately.
"""
import argparse
import io
import statistics
import subprocess
from PIL import Image
from overview84 import HERE, ROOT, Svg, read, sha, INK, SUB, BLUE, BLUE_BG, TEAL, HAIR

# Half-open rectangles on N1. Selected using the reference and the archived
# TGS result. All four rows use the exact same pixels. The six full frames stay
# uncropped. The close-up is an additional panel, not an evaluation mask.
CASES = {
    'H05': ('举手玩偶', '举臂与头部', (115, 56, 265, 181)),
    'X082': ('六柱椅背', '椅背空隙', (74, 47, 266, 207)),
    'X214': ('玩具马', '后腿与躯干', (44, 104, 206, 239)),
}
ANGLES = [[90,0], [270,0], [115,12], [190,15], [305,0], [40,0]]
LABELS = {'SI':'Splatter Image', 'TR':'TRELLIS', 'F':'TGS', 'GT':'GT'}
RED = '#FF443E'

def load(oid, check_only=False):
    plan, = [x for x in read(HERE/'plan.json') if x['id']==oid]
    assert plan['seed']==42
    key = f'{oid}-42'
    orig = ROOT/'inspect83/compare'/key
    inp = orig/'input.png'
    gt = ROOT/'inspect77/gt'/oid
    truth = read(gt/'meta.json')
    assert truth['id']==oid and truth['angles']==ANGLES
    assert sha(inp)==truth['input'] and sha(orig/'GT.png')==truth['gt']
    assert sha(orig/'F.png')==plan['F'][1]
    assert sha(gt/'novel.png')==truth['rgb'] and Image.open(gt/'novel.png').size==(1920,320)
    frames = {'GT':[gt/'novel.png']*6}
    stats = {}
    scripts = set()
    for arm in (['F'] if check_only else ['F','SI','TR']):
        if arm=='F':
            d = ROOT/'inspect80/geo'/key
            source = plan['F'][1]
        else:
            tag = f'{key}-{arm}'
            d = HERE/'geo'/tag
            run = HERE/'runs'/tag
            cfg = read(run/'meta.json')
            assert (cfg['id'],cfg['seed'],cfg['arm'])==(oid,42,arm)
            assert (cfg['strength'],cfg['steps'],cfg['cfg'])==(.75,36,4)
            assert cfg['reference']==plan['reference'] and cfg['tgs_depth']==plan['depth']
            source = cfg['rgb']
            if (run/'rgb.png').exists(): assert sha(run/'rgb.png')==source
            if (d/'audit84.json').exists():
                audit = read(d/'audit84.json')
                assert audit['tag']==tag and audit['source']==source
                assert audit['record']==sha(d/'record.json') and audit['meta']==sha(run/'meta.json')
                if (d/'scores.json').exists(): assert audit['scores']==sha(d/'scores.json')
        rec = read(d/'record.json')
        assert (rec['id'],rec['seed'],rec['model'])==(oid,42,'geo')
        assert rec['angles']==ANGLES and rec['source']==source
        scripts.add((rec['script'],rec['adapter']))
        imgs = [d/f'N{j}.png' for j in range(1,7)]
        assert rec['render']==[sha(p) for p in imgs]
        assert all(Image.open(p).size==(320,320) for p in imgs)
        frames[arm]=imgs
        if (d/'scores.json').exists():
            scores = read(d/'scores.json')
            assert scores['record']==sha(d/'record.json') and scores['gt']==truth['rgb']
            assert scores['id']==oid and scores['seed']==42
            assert [k['view'] for k in scores['views']]==list(range(1,7))
            stats[arm]=statistics.mean(k['lpips'] for k in scores['views'])
    assert len(scripts)==1
    return inp,frames,stats

def make(oid,check_only=False):
    inp,frames,stats = load(oid,check_only)
    name,focus,(x0,y0,x1,y1)=CASES[oid]
    assert (x1-x0)*5==(y1-y0)*6
    assert 0<=x0<x1<=320 and 0<=y0<y1<=320
    s,gap,left,top=280,7,526,202
    zx=left+6*(s+gap)+14
    w,h=zx+336+38,top+4*(s+gap)+90
    g=Svg(w,h,f'GeoLRM 重建的新视角     {oid}    {name}','固定深度引导 0.75    /    生成种子 42')
    g.t(135,162,'单张输入',32,INK,True)
    g.t(389,162,'几何前端',32,INK,True)
    for j,(az,el) in enumerate(ANGLES):
        cx=left+j*(s+gap)+s/2
        g.t(cx,143,f'N{j+1}',35,INK,True)
        g.t(cx,182,f'{az}°  /  '+('+' if el>0 else '')+f'{el}°',28,SUB)
    g.t(zx+168,143,'N1  局部放大',34,INK,True)
    g.t(zx+168,182,focus,28,SUB)
    cy=top+2*(s+gap)-gap/2
    g.box(26,cy-138,218,276,BLUE_BG,r=10)
    g.fore(inp,43,cy-112,184,224)
    g.t(135,cy+195,oid,34,BLUE,True)
    g.t(135,cy+239,name,31,INK)
    has_scores=all(a in stats for a in frames if a!='GT')
    for k,arm in enumerate(('SI','TR','F','GT')):
        if check_only and arm not in frames:continue
        paths=frames[arm]
        y=top+k*(s+gap)
        lc=y+s/2
        g.t(389,lc-7,LABELS[arm],31 if k==0 else 36,TEAL if arm=='F' else INK,True)
        line='仅供评价' if arm=='GT' else (f'LPIPS  {stats[arm]:.4f}' if has_scores else 'GeoLRM')
        g.t(389,lc+42,line,28,SUB)
        if k:g.line([(272,y-gap/2),(left-23,y-gap/2)],HAIR,2)
        for j,p in enumerate(paths):
            xx=left+j*(s+gap)
            a=320*j if arm=='GT' else 0
            g.image(p,xx,y,s,s,(a,0,a+320,320))
            if j==0:
                g.box(xx+x0*s/320,y+y0*s/320,(x1-x0)*s/320,(y1-y0)*s/320,'none',RED,1,4)
        g.image(paths[0],zx,y,336,s,(x0,y0,x1,y1))
    g.line([(40,h-74),(w-40,h-74)],HAIR,2)
    foot='前三行分别用六张生成图重建 3DGS，再从相同的六个新机位渲染。' + ('LPIPS 为六个新机位的均值，越低越好。' if has_scores else '')
    g.t(40,h-26,foot,28,SUB,False,'start')
    g.t(w-40,h-26,'红框标记同一窗口，右侧等比例放大。',28,SUB,False,'end')
    if check_only:
        # Verify the archived GeoLRM+GT rows in memory only. No substitute
        # source is used for SI/TR and nothing is written to the output path.
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}"><defs>'+
               ''.join(g.defs)+'</defs>'+''.join(g.out)+'</svg>')
        buf=subprocess.run(['rsvg-convert'],input=svg.encode(),stdout=subprocess.PIPE,check=True).stdout
        frame=Image.open(io.BytesIO(buf))
        assert frame.size==(w,h)
        for k in (2,3):
            for xx in [left+j*(s+gap) for j in range(6)]+[zx]:
                assert frame.crop((xx,top+k*(s+gap),xx+s,top+k*(s+gap)+s)).convert('L').getextrema()[0]<100
        print('Validated in memory',oid,frame.size)
        return frame
    assert set(frames)==set(LABELS)
    g.save('prior-geo-'+oid)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check-layout',action='store_true',help='in-memory layout test on the actual F and GT rows only, no output files')
    cli.add_argument('cases',nargs='*',help='object IDs; default H05 X082 X214')
    args=cli.parse_args()
    for oid in (args.cases or CASES):
        make(oid,args.check_layout)
