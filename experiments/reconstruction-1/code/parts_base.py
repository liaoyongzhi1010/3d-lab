"""Export six untouched generation tiles and run the fixed global control."""
from parts_cases import tasks,OUT,record
from repair_screen import frames,ref
from four_way import estimate,verify
from four_fuse import fuse
from four_refine import refine
from four_anchor import anchor
from repro_run import guided
from PIL import Image
import time,sys


def wait(path):
    for _ in range(600):
        if path.is_file():
            return
        time.sleep(2)
    raise RuntimeError(path)


def first():
    panel=Image.new('RGB',(7*178,6*178),'white')
    for i,a in tasks(['A']):
        if i>=6 or a.seed!=42:
            continue
        wait(a.dest/'generate.json')
        verify(a)
        tiles=[ref(a.out)]+[Image.fromarray(r) for r in frames(a.dest)]
        for j,im in enumerate(tiles):
            panel.paste(im.resize((176,176),Image.Resampling.LANCZOS),(178*j,178*i))
        panel.crop((0,0,panel.width,178*(i+1))).save(OUT/f'base{i+1}.jpg',quality=96,subsampling=0)
        print(i,a.out.name,flush=True)


def setup():
    for i,a in tasks(['A']):
        wait(a.dest/'fusion48/scores.json')
        verify(a)
        for arm,stage,fn in [('perview1','estimate',estimate),('fused1','fuse',fuse),
                              ('fused3','refine',refine),('repairG','anchor',anchor)]:
            a.arm=arm
            a.dest=a.out/arm/str(a.seed)
            record(a,stage,fn)


def gen():
    for i,a in tasks(['repairG']):
        wait(a.dest/'anchor.json')
        record(a,'generate',guided)
        verify(a)


if __name__=='__main__':
    {'first':first,'setup':setup,'gen':gen}[sys.argv[1]]()
