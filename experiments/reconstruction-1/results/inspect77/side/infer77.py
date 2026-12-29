"""Frozen external validation. Invoke via infer77.sh on the chapter-3 host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time


ROOT = Path(__file__).resolve().parent
SEED, STEPS, SCALE = 42, 36, 0.75


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_record(path, record):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
    print('SAVED', path.relative_to(ROOT), record['seconds'], 's', flush=True)


def identity(base, arm):
    info = dict(id=base.name, seed=SEED, script=sha(__file__), input=sha(base/'input.png'))
    if arm == 'depth':
        return base/'raw.json', dict(info, mode='luminance', alpha_cutoff=0.5)
    info.update(arm=arm, steps=STEPS, reference=sha(base/'reference.png'),
                depth=None, scale=None)
    if arm == 'F':
        if not complete(base, 'depth'):
            raise RuntimeError(f'Missing committed depth for {base.name}')
        info.update(depth=sha(base/'raw.png'), scale=SCALE, base=SCALE, delta=0.0)
    return ROOT/'runs'/f'{base.name}-{SEED}'/(arm+'.json'), info


def complete(base, arm):
    marker, expected = identity(base, arm)
    if not marker.is_file():
        return False
    saved = json.loads(marker.read_text())
    if arm == 'depth':
        expected.update(depth=sha(base/'raw.png'), gs=sha(base/'gs_raw.npz'),
                        rays=sha(base/'raw.npz'))
    else:
        expected.update(rgb=sha(marker.with_suffix('.png')))
    for key, value in expected.items():
        if key not in saved or saved[key] != value:
            raise ValueError(f'Incompatible record {marker}, field {key}')
    return True


def depths(bases):
    from guard import unsafe
    while unsafe():
        time.sleep(1.5)
    import numpy as np
    from PIL import Image
    import torch
    import real37_geometry as geom
    from pipeline import ANGLES
    while unsafe(os.getpid()):
        time.sleep(1.5)
    if 'A6000' not in torch.cuda.get_device_name():
        raise RuntimeError('Expected an A6000')
    torch.cuda.set_per_process_memory_fraction(.22)
    geom.seed_all(SEED)
    net = geom.model_tgs()
    for base in bases:
        marker, info = identity(base, 'depth')
        tic = time.monotonic()
        with Image.open(base/'input.png') as source:
            if source.size != (640, 640) or 'A' not in source.getbands():
                raise ValueError(f'Expected a 640x640 RGBA source for {base.name}')
            im = source.convert('RGBA')
        mask = geom.ft(np.asarray(im.getchannel('A'), dtype='f')/255)
        # Same luminance-only prediction and unmodified projection as chapter47/code/stage.py.
        params = geom.predict(net, im)
        geometry = dict(zip(('xyz', 'rotation', 'scale', 'opacity'),
                            (x.detach().cpu().numpy() for x in params)))
        if not all(np.isfinite(x).all() for x in geometry.values()):
            raise ValueError(f'Invalid field for {base.name}')
        np.savez_compressed(base/'gs_raw.npz', **geometry)
        meta = geom.project(base, 'raw', params, mask)
        with np.load(base/'raw.npz', allow_pickle=False) as archive:
            z, m, a = (archive[name] for name in ('depth', 'mask', 'alpha'))
            if (z.shape != (6, 320, 320) or not np.array_equal(m, a > .5)
                    or not np.isfinite(z).all() or not (z[m] > 0).all()):
                raise ValueError(f'Invalid camera-Z projection for {base.name}')
            with Image.open(base/'raw.png') as png:
                if not np.array_equal(np.asarray(png), np.asarray(geom.encode(z, m))):
                    raise ValueError(f'Invalid depth encoding for {base.name}')
        if identity(base, 'depth')[1] != info:
            raise ValueError(f'Input changed during inference for {base.name}')
        info.update(angles=ANGLES, n=len(geometry['xyz']), area=meta['area'],
                    depth=sha(base/'raw.png'), gs=sha(base/'gs_raw.npz'),
                    rays=sha(base/'raw.npz'), helper=sha(geom.__file__),
                    device=torch.cuda.get_device_name(), seconds=round(time.monotonic()-tic, 3))
        save_record(marker, info)


def generate(bases, arm):
    from PIL import Image
    import torch
    from suite import seed_all
    from inspect75.warm import preload
    pipe = preload(arm == 'F')
    for base in bases:
        marker, info = identity(base, arm)
        marker.parent.mkdir(parents=True, exist_ok=True)
        kwargs = {}
        if arm == 'F':
            pipe.unet.conditioning_scale = SCALE
            with Image.open(base/'raw.png') as depth:
                kwargs['depth_image'] = depth.convert('RGBA')
        seed_all(SEED)
        tic = time.monotonic()
        with torch.inference_mode(), Image.open(base/'reference.png') as ref:
            im = pipe(ref, num_inference_steps=STEPS, **kwargs).images[0]
        if im.size != (640, 960) or identity(base, arm)[1] != info:
            raise ValueError(f'Invalid output or modified inputs for {marker}')
        dest = marker.with_suffix('.png')
        tmp = marker.with_suffix('.png.tmp')
        im.save(tmp, format='PNG')
        tmp.replace(dest)
        info.update(rgb=sha(dest), device=torch.cuda.get_device_name(),
                    seconds=round(time.monotonic()-tic, 3),
                    peakMiB=int(torch.cuda.max_memory_reserved()/2**20))
        save_record(marker, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('depth', 'A', 'F', 'check'))
    parser.add_argument('ids', nargs='*')
    args = parser.parse_args()
    ids = args.ids or sorted(p.name for p in (ROOT/'bases').iterdir()
                             if p.is_dir() and re.fullmatch(r'Q[0-9]+', p.name))
    if (not ids or len(set(ids)) != len(ids)
            or any(not re.fullmatch(r'Q[0-9]+', i) for i in ids)):
        parser.error('Expected unique Q identifiers in bases/')
    bases = [ROOT/'bases'/i for i in ids]
    for base in bases:
        for name in ('input.png', 'reference.png'):
            if not (base/name).is_file():
                raise FileNotFoundError(base/name)
    stages = ('depth', 'A', 'F') if args.stage == 'check' else (args.stage,)
    for arm in stages:
        todo = [base for base in bases if not complete(base, arm)]
        print('STAGE', arm, 'pending', len(todo), 'total', len(bases), flush=True)
        if todo:
            if args.stage == 'check':
                raise RuntimeError(f'Incomplete {arm} records for {[b.name for b in todo]}')
            if arm == 'depth':
                depths(todo)
            else:
                generate(todo, arm)
            if not all(complete(base, arm) for base in todo):
                raise RuntimeError(f'Incomplete {arm} records')


if __name__ == '__main__':
    main()
