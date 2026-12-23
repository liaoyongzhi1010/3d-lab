"""Evaluate the second hypothesis on its original subset and four paired seed repeats."""
from parts_joint import examples
from parts_cases import OUT
from parts_base import wait
from repair_screen import frames
from compare_pair import renders
from PIL import Image
import json
import numpy as np
import sys


def image(i,a):
    control=Image.open(a.dest/'condition.png').convert('RGBA')
    source=Image.new('RGB',control.size,(228,228,228))
    source.paste(control,mask=control.getchannel('A'))
    strip=Image.new('RGB',(2240,320),'white')
    strip.paste(source.resize((212,318),Image.Resampling.LANCZOS),(54,0))
    strip.paste(Image.fromarray(np.hstack(frames(a.dest))),(320,0))
    strip.save(OUT/f'j{i}-{a.seed}.jpg',quality=96,subsampling=0)


def final():
    from parts_eval import measure,project
    pixels=project(256)
    rows=[(OUT/'progress.csv').read_text().splitlines()[0]]
    for i,a in examples('jointRays'):
        wait(a.dest/'fusion48/scores.json')
        f=a.dest/'fusion48'
        r=json.loads((f/'scores.json').read_text())['rotation']
        im=renders(f/'mesh.obj',np.asarray(r))
        Image.fromarray(im).save(OUT/f'jointmesh{i}-{a.seed}.jpg',quality=95,subsampling=0)
        row=measure(i,a,pixels,{})
        rows.append(','.join(map(str,row)))
        print(row[:3],row[3:12],flush=True)
    assert len(rows)==12
    (OUT/'joint.csv').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='image':
        for i,a in examples('jointRays'):
            wait(a.dest/'generate.json')
            image(i,a)
    else:
        final()
