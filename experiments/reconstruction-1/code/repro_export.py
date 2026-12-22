"""Publish unchanged camera tiles and texture references for the challenge set."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from repro_cases import NAMES, SPLIT
from suite import ROOT, DATA
from inspect_conflicts import reference

OUT = ROOT / 'report'/SPLIT
OUT.mkdir(exist_ok=True, parents=True)


def export(arm):
    sheet = Image.new('RGB', (7 * 174, len(NAMES)*174), 'white')
    for i, name in enumerate(NAMES):
        b = ROOT/SPLIT/name
        src = b/arm/'42'
        inp = Image.open(b/'reference.png').convert('RGBA')
        composite = Image.new('RGB', inp.size, (127, 127, 127))
        composite.paste(inp, mask=inp.getchannel('A'))
        if arm == 'A':
            composite.save(OUT/f'{i}-input.jpg', quality=96, subsampling=0)
        if arm == 'GT':
            arr = Image.fromarray(reference(name))
        else:
            arr = Image.open(src/'views.png').convert('RGB')
        arr.save(OUT/f'{i}-{arm}.jpg', quality=96, subsampling=0)
        tiles = [composite] + [arr.crop((j%2*320, j//2*320, j%2*320+320, j//2*320+320)) for j in range(6)]
        for j, im in enumerate(tiles):
            sheet.paste(im.resize((171,171), Image.Resampling.LANCZOS), (j*174+1, i*174+1))
    sheet.save(OUT/f'sheet-{arm}.jpg', quality=91)


if __name__ == '__main__':
    for arm in sys.argv[1:]:
        export(arm)
