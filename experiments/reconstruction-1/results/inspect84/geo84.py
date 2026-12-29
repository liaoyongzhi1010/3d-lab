"""Reuse the inspect77 CPU masks and unmodified inspect80 GeoLRM inference and metrics.

The only per-arm changes are the input image, foreground mask and output path.
Do not run from another worker in the same Python process.
"""
from pathlib import Path
import sys
import re
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent / 'inspect80'
sys.path.insert(0, str(BACKEND))
import run80 as geo

def batch(tags):
    assert tags and len(set(tags)) == len(tags), 'Supply distinct id-seed-arm tags'
    plan = {geo.key(r): r for r in geo.plan()}
    rows = []
    for tag in tags:
        assert re.fullmatch(r'[A-Za-z0-9]+-\d+-[A-Za-z0-9][A-Za-z0-9._-]*', tag), tag
        oid, n, arm = tag.split('-', 2)
        base = plan[f'{oid}-{n}']
        src = HERE/'runs'/tag
        rgb = src/'rgb.png'
        meta = geo.read(src/'meta.json')
        assert (meta['id'], int(meta['seed']), meta['arm']) == (oid, int(n), arm), tag
        assert geo.sha(rgb) == meta['rgb'], tag
        assert meta['tgs_depth'] == base['depth'] and meta['reference'] == base['reference'], tag
        rows.append(dict(id=oid, seed=int(n), arm=arm, tag=tag, F=[str(rgb),meta['rgb']]))
    return rows

def job(row):
    return row['tag'], 'input', Path(row['F'][0]), HERE/'geo'/row['tag']

def inputs(row):
    tag, prefix, rgb, d = job(row)
    mask = d/(prefix+'-masks.png')
    rec = geo.read(d/(prefix+'-input.json'))
    assert geo.sha(rgb) == row['F'][1] == rec['source'] and geo.sha(mask) == rec['mask'], tag
    return rgb, mask

def masks(rows):
    sys.path.insert(0, str(geo.BASE))
    import prepare
    assert Path(prepare.__file__).resolve() == (geo.BASE/'prepare.py').resolve()
    for row in rows:
        j = job(row)
        j[3].mkdir(parents=True, exist_ok=True)
        if not prepare.valid(j):
            prepare.segment(j)
        inputs(row)
        print('MASK', row['tag'], flush=True)

def stage(rows, mode):
    if mode == 'mask':
        return masks(rows)
    for r in rows:
        inputs(r)
    # Reuse both original functions without editing files or redirecting their model weights.
    with patch.multiple(geo, ROOT=HERE, key=lambda r:r['tag'], plan=lambda:rows, inputs=inputs):
        if mode == 'reconstruct':
            return geo.run('geo', len(rows))
        assert mode == 'score'
        import score80
        import torch
        import lpips
        torch.set_num_threads(1)
        model = lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
        for row in rows:
            d = HERE/'geo'/row['tag']
            ref = geo.read(d/'record.json')
            assert ref['source'] == row['F'][1] and geo.sha(inputs(row)[1]) == ref['mask']
            assert ref['script'] == geo.sha(geo.__file__) and ref['adapter'] == geo.sha(BACKEND/'geo80.py')
            assert ref['ply'] == geo.sha(d/'field.ply')
            assert ref['render'] == [geo.sha(d/f'N{k}.png') for k in range(1,7)]
            assert ref['alpha'] == geo.sha(d/'alpha.png')
            if score80.evaluate(model,'geo',row) != 1:
                raise RuntimeError('Missing reconstruction '+row['tag'])
            scored = geo.read(d/'scores.json')
            assert [x['view'] for x in scored['views']] == list(range(1,7))
            audit = dict(id=row['id'], seed=row['seed'], arm=row['arm'], tag=row['tag'],
                         upstream='inspect80', adapter_script=geo.sha(__file__),
                         segment=geo.sha(geo.BASE/'prepare.py'),
                         meta=geo.sha(HERE/'runs'/row['tag']/'meta.json'),
                         source=row['F'][1], record=geo.sha(d/'record.json'), scores=geo.sha(d/'scores.json'))
            geo.atomic(d/'audit84.json',audit)
            print('SCORED', row['tag'], flush=True)

if __name__ == '__main__':
    stage(batch(sys.argv[2:]),sys.argv[1])
