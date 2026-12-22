"""Independent checks on six raw RGB views and on the final meshes."""
import csv
import json
import sys
import numpy as np
from PIL import Image
from conflicts import audit, from_rgb, project
from repro_cases import NAMES, SPLIT
from suite import DATA, ROOT
from compare_pair import renders, LAB

OUT = ROOT/'report'/SPLIT


def audit_all(arms, seed=42):
    px = project(192)
    table = []
    for i, name in enumerate(NAMES):
        folder = ROOT/SPLIT/name
        for arm in arms:
            src = folder/arm/str(seed)
            if arm=='GT':
                with np.load(DATA/SPLIT/name/'gt.npz') as z:
                    m = z['mask']
            else:
                m = from_rgb(src/'fusion48')
            err, pairs = audit(m, px, 3, True)
            frac = err.sum((1,2))/m.sum((1,2))
            colors = np.array([[248,249,249],[159,176,185],[225,25,35]],np.uint8)
            grid = colors[m.astype(int)+err]
            flat = grid.reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3)
            Image.fromarray(flat).save(OUT/f'{i}-{arm}-{seed}-audit.png')
            meta = {}
            if arm!='GT':
                scores = src/'fusion48/scores.json'
                if scores.exists():
                    data = json.loads(scores.read_text())
                    for key in ('consistency','iou','cd','fscore','generate_seconds','mesh_seconds'):
                        meta[key] = round(data[key], 7)
                    if arm=='consensus':
                        meta['proxy_seconds'] = round(json.loads((src/'proxy.json').read_text())['seconds'],7)
            row = dict(index=i,arm=arm,seed=seed,unsupported=round(frac.mean(),7),
                       **{f'v{k+1}':round(x,7) for k,x in enumerate(frac)},**meta)
            table.append(row)
            counts = pairs.sum((2,3))
            a,b = np.unravel_index(counts.argmax(), counts.shape)
            k = frac.argmax()
            print(i,arm,round(frac.mean()*100,2),f'V{k+1}',round(frac[k]*100,2),
                  f'{a+1}x{b+1}',counts[a,b], *(meta.get(key,'') for key in ('consistency','iou','fscore')),flush=True)
    with (OUT/f'summary-{seed}.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in table for k in r)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)


def figure(i, arm, seed=42):
    name = NAMES[i]
    src = ROOT/SPLIT/name/arm/str(seed)
    if arm=='GT':
        mesh = renders(LAB/'datasets/gso'/name/'model.obj',np.eye(3))
    else:
        folder = src/'fusion48'
        row = json.loads((folder/'scores.json').read_text())
        assert (row['object'],row['arm'],row['seed']) == (name,arm,seed)
        mesh = renders(folder/'mesh.obj',np.array(row['rotation']))
        if arm!='A':
            im = Image.open(src/'condition.png').convert('RGBA')
            bg = Image.new('RGB',im.size,(242,244,246))
            bg.paste(im,mask=im.getchannel('A'))
            bg.save(OUT/f'{i}-{arm}-depth.png')
    Image.fromarray(mesh).save(OUT/f'{i}-{arm}-mesh.jpg',quality=96,subsampling=0)


if __name__=='__main__':
    if sys.argv[1]=='audit':
        audit_all(sys.argv[3:],int(sys.argv[2]))
    elif sys.argv[1]=='figure':
        for arg in sys.argv[2:]:
            idx, arm = arg.split(':')
            figure(int(idx),arm)
