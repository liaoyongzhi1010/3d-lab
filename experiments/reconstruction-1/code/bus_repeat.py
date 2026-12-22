"""Paired, fixed follow-up seeds. No choices made using these six initializations."""
import sys
from types import SimpleNamespace
from PIL import Image
from suite import jobs, record, synth, ROOT

NAME = 'SCHOOL_BUS'
SEEDS = range(6)


def repeat(arm):
    assert arm in ('A','weak')
    base = next(a for a in jobs('vehicles',[arm]) if a.out.name == NAME)
    for seed in SEEDS:
        a = SimpleNamespace(**vars(base))
        a.seed = seed
        # Keep the supplementary runs separate from the pilot scoring loop.
        a.dest = ROOT/'report/bus-repeat'/arm/str(seed)
        record(a, 'generate', synth)


def export():
    # V3 and V4 on consecutive rows for each arm. Each column is one seed.
    for arm in ('A','weak'):
        sheet = Image.new('RGB',(3*258,4*140),'white')
        for seed in SEEDS:
            file=ROOT/'report/bus-repeat'/arm/str(seed)/'views.png'
            rgb=Image.open(file).convert('RGB')
            for j in range(2):
                y=320+(88 if j==0 else 93)
                x=320*j+32
                sheet.paste(rgb.crop((x,y,x+256,y+138)),(seed%3*258,(seed//3*2+j)*140))
        sheet.save(ROOT/'report/repro'/f'windows-{arm}.png')


if __name__=='__main__':
    if sys.argv[1]=='export':
        export()
    else:
        repeat(sys.argv[1])
