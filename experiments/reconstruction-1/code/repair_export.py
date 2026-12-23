"""Contact sheets only. Export reference data after all three conditions exist."""
from functools import lru_cache
import time
import json
import numpy as np
from PIL import Image
from repair_cases import cases,OUT,ROOT
from repair_screen import frames,ref,component
from inspect_conflicts import reference
from compare_pair import renders,LAB
from conflicts import from_rgb

ARMS=['A','repairG','repairL']


@lru_cache(None)
def scan(name):
    return reference(name).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)


def export(i,a,mode,folders,target):
    name=a.out.name
    if mode=='m':
        result=[]
        for d in folders:
            f=d/'fusion48'
            r=json.loads((f/'scores.json').read_text())['rotation']
            result.append(renders(f/'mesh.obj',np.asarray(r)))
        result.append(renders(LAB/'datasets/gso'/name/'model.obj',np.eye(3)))
        Image.fromarray(np.hstack(result)).save(target,quality=95,subsampling=0)
        return
    chart=Image.new('RGB',(2240,1280),'white')
    chart.paste(ref(a.out).resize((320,320),Image.Resampling.LANCZOS),(0,0))
    guide=Image.open(folders[1]/'condition.png').convert('RGBA')
    depth=Image.new('RGB',guide.size,(228,228,228))
    depth.paste(guide,mask=guide.getchannel('A'))
    chart.paste(depth.resize((212,318),Image.Resampling.LANCZOS),(54,320))
    with np.load(folders[1]/'regions.npz') as z:
        weight,hard,loose=z['weight'],z['hard'],z['loose']
    gate=np.round(255*weight).astype('uint8')
    gate=Image.fromarray(gate.reshape(3,2,320,320).transpose(0,2,1,3).reshape(960,640))
    chart.paste(gate.resize((212,318),Image.Resampling.LANCZOS),(54,640))
    box=component(hard)
    if box[0]==0:
        box=component(loose)
    hint=OUT/f'b{i}-{a.seed}.json'
    hint.write_text(json.dumps(dict(box=list(map(int,box)),hard=int(hard.sum()))))
    for r,images in enumerate([frames(d) for d in folders]+[scan(name)]):
        chart.paste(Image.fromarray(np.hstack(images)),(320,320*r))
    chart.save(target,quality=96,subsampling=0)


def main():
    waiting=list(cases(['A']))
    start=time.monotonic()
    while waiting:
        for i,a in waiting[:]:
            folders=[a.out/arm/str(a.seed) for arm in ARMS]
            for mode,marker in [('v','generate.json'),('m','fusion48/scores.json')]:
                target=OUT/f'{mode}{i}-{a.seed}.jpg'
                if not target.exists():
                    if all((d/marker).exists() for d in folders):
                        export(i,a,mode,folders,target)
                        print(target.name,flush=True)
                    else:
                        break
            else:
                waiting.remove((i,a))
        if time.monotonic()-start>1200:
            raise RuntimeError('export incomplete')
        time.sleep(2)


if __name__=='__main__':
    main()
