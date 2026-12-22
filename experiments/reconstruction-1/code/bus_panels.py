"""School bus. V3 & V4 show the same side with the front pointing right.
V1 & V6 are the other side. Export original pixels with no reflection or warping.
"""
import sys
import json
from PIL import Image
import numpy as np
from inspect_conflicts import reference
from suite import ROOT, SEEDS
from compare_pair import renders, LAB

OUT=ROOT/'report/repro'
NAME='SCHOOL_BUS'
D=ROOT/'vehicles'/NAME


def crop(im, v):
    x,y=(v-1)%2*320, (v-1)//2*320
    return im.crop((x,y,x+320,y+320))


def rows():
    inp=Image.open(D/'reference.png').convert('RGBA')
    bg=Image.new('RGB',inp.size,(127,127,127))
    bg.paste(inp,mask=inp.getchannel('A'))
    bg.save(OUT/'bus-input.png')
    gt=Image.fromarray(reference(NAME))
    gt.save(OUT/'bus-GT.png')
    for seed in SEEDS:
        sheet=Image.new('RGB',(1280,4*207),'white')
        for i, arm in enumerate(('A','weak','B','GT')):
            frame=gt if arm=='GT' else Image.open(D/arm/str(seed)/'views.png').convert('RGB')
            for j,v in enumerate((3,4,1,6)):
                sheet.paste(crop(frame,v).crop((0,54,320,257)),(320*j,207*i))
        sheet.save(OUT/f'bus-{seed}.png')


def details(seed,arm):
    for method in ['A',arm,'GT']:
        if method=='GT':
            mesh=renders(LAB/'datasets/gso'/NAME/'model.obj',np.eye(3))
        else:
            folder=D/method/str(seed)
            data=json.loads((folder/'fusion48/scores.json').read_text())
            assert (data['object'],data['arm'],data['seed'])==(NAME,method,seed)
            print(seed,method,*(round(data[k],5) for k in ('consistency','iou','fscore')),flush=True)
            mesh=renders(folder/'fusion48/mesh.obj',np.array(data['rotation']))
            Image.open(folder/'views.png').convert('RGB').save(OUT/f'bus-{seed}-{method}.png')
            if method!='A':
                dep=Image.open(folder/'condition.png').convert('RGBA')
                bg=Image.new('RGB',dep.size,(245,245,245))
                bg.paste(dep,mask=dep.getchannel('A'))
                bg.save(OUT/f'bus-{seed}-{arm}-depth.png')
        Image.fromarray(mesh).save(OUT/f'bus-{seed}-{method}-mesh.jpg',quality=96,subsampling=0)


if __name__=='__main__':
    if len(sys.argv)==1:
        rows()
    else:
        details(int(sys.argv[1]),sys.argv[2])
