"""Camera sheets made exclusively from original RGB, depth and registered mesh renders."""
import sys
import time
import json
from functools import lru_cache
import numpy as np
from PIL import Image
from four_way import REPORT, ROOT, NAMES, SEEDS, ARMS
from inspect_conflicts import reference
from compare_pair import renders, LAB

PREFIX = ''
S = 216
L = Image.Resampling.LANCZOS


def solid(im, color=127):
    rgba=im.convert('RGBA')
    dst=Image.new('RGB',rgba.size,(color,)*3)
    dst.paste(rgba,mask=rgba.getchannel('A'))
    return dst


@lru_cache(None)
def truth(name):
    return Image.fromarray(reference(name))


def views(i,s):
    name=NAMES[i]
    base=ROOT/'evaluation'/name
    canvas=Image.new('RGB',(7*S,5*S),'white')
    for j,arm in enumerate(ARMS+['gt']):
        folder=base/arm/str(s)
        frame=truth(name) if arm=='gt' else Image.open(folder/'views.png').convert('RGB')
        for k in range(6):
            x,y=k%2*320,k//2*320
            tile=frame.crop((x,y,x+320,y+320)).resize((S-3,S-3),L)
            canvas.paste(tile,((k+1)*S,j*S))
        if j==0:
            inp=solid(Image.open(base/'reference.png'))
            canvas.paste(inp.resize((S-3,S-3),L),(0,0))
        elif j!=4:
            depth=solid(Image.open(folder/'condition.png'),239)
            canvas.paste(depth.resize((140,210),L),(37,j*S))
    canvas.save(REPORT/f'{PREFIX}v{i}-{s}.jpg',quality=94,subsampling=0)


def mesh(i,s):
    name=NAMES[i]
    base=ROOT/'evaluation'/name
    tiles=[]
    for arm in ARMS:
        f=base/arm/str(s)/'fusion48'
        rot=json.loads((f/'scores.json').read_text())['rotation']
        tiles.append(renders(f/'mesh.obj',np.asarray(rot)))
    tiles.append(renders(LAB/'datasets/gso'/name/'model.obj',np.eye(3)))
    Image.fromarray(np.hstack(tiles)).save(REPORT/f'{PREFIX}m{i}-{s}.jpg',quality=94,subsampling=0)


if __name__=='__main__':
    if 'v2' in sys.argv[2:]:
        ARMS[2]='fused2'
        PREFIX='s'
    if 'v3' in sys.argv[2:]:
        ARMS[2]='fused3'
        PREFIX='r'
    if 'v4' in sys.argv[2:]:
        ARMS[2]='fused4'
        PREFIX='a'
    fn={'views':views,'mesh':mesh}[sys.argv[1]]
    for s in SEEDS:
        for i,name in enumerate(NAMES):
            target=REPORT/f'{PREFIX}{sys.argv[1][0]}{i}-{s}.jpg'
            if target.exists():
                with Image.open(target) as im:
                    im.verify()
                continue
            base=ROOT/'evaluation'/name
            keys=['generate.json'] if fn==views else ['fusion48/scores.json']
            for _ in range(230):
                if all((base/arm/str(s)/keys[0]).exists() for arm in ARMS):
                    break
                time.sleep(3)
            fn(i,s)
            print(i,s,flush=True)
