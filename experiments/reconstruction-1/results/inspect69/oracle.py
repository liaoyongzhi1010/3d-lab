"""Diagnostic only. Prepare matched depth interventions. No GT RGB is read.

O: true support and true camera Z, encoded with F's per-view algorithm.
D: replace camera Z in the common foreground. Keep F's support and F's
   per-view numeric range so that no pixel outside the overlap can change.

Usage (Python 3, NumPy, Pillow):
    python3 -B inspect69/oracle.py --out inspect69/conditions
    python3 -B inspect69/oracle.py --out inspect69/conditions --remote
Absent local GT is reported as skipped. A missing remote target, failed
verification or setting --strict with any missing target is fatal.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ANGLES = [(30, 30), (90, -20), (150, 30), (210, -20), (270, 30), (330, -20)]
SHAPE = (6, 320, 320)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(path, expected):
    require(sha(path) == expected, 'SHA-256 mismatch: ' + str(path))
    return path


def first(paths):
    return next((p for p in paths if p.is_file()), None)


def cameras():
    views = []
    for az, el in np.deg2rad(ANGLES):
        z = -np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
        x = np.cross([0., 0., -1.], z)
        x /= np.linalg.norm(x)
        view = np.eye(4)
        view[:3, :3] = [x, np.cross(z, x), z]
        view[2, 3] = 2.
        views.append(view)
    f = 160 / np.tan(np.deg2rad(47.1)/2)
    k = np.array([[f, 0, 160], [0, f, 160], [0, 0, 1]], dtype='f')
    return np.asarray(views, dtype='f'), np.repeat(k[None], 6, axis=0)


def grid(a):
    return a.reshape(3, 2, 320, 320, -1).transpose(0, 2, 1, 3, 4).reshape(960, 640, -1)


def check_depth(z, m, tag):
    require(z.shape == m.shape == SHAPE, tag+' shape')
    require(m.any(axis=(1, 2)).all(), tag+' missing view')
    require(np.isfinite(z[m]).all() and (z[m] > 0).all(), tag+' nonpositive or nonfinite depth')


def encode(z, m, ranges=None):
    # Match chapter47/code/upstream/pipeline.py, preserving input precision.
    result = np.zeros(SHAPE+(4,), dtype=np.uint8)
    bounds = []
    for j, (depth, mask) in enumerate(zip(z, m)):
        v = depth[mask]
        lo, hi = (v.min(), v.max()) if ranges is None else ranges[j]
        require(hi > lo, 'Degenerate foreground depth range')
        result[j, mask, :3] = np.round(255*(v-lo)/(hi-lo)).clip(0, 255).astype('uint8')[:, None]
        result[j, mask, 3] = 255
        bounds.append((lo, hi))
    return result, bounds


def atomic_png(path, pixels):
    temp = path.with_suffix('.tmp')
    Image.fromarray(grid(pixels)).save(temp, format='PNG')
    with Image.open(temp) as im:
        require(im.mode == 'RGBA' and np.array_equal(np.asarray(im), grid(pixels)), 'PNG roundtrip failed')
    temp.replace(path)
    return sha(path)


def prepare(i, args, report, root):
    b = report/'inspect65'/'bases'/i
    diagnosis = read(b/'diagnosis.json')
    sources = [report/'inspect57'/'gen'/i]
    if not args.remote:
        sources.extend(p/'gen'/i for p in sorted(root.glob('17-*')))
    recdir = next(d for d in sources if (d/'record.json').is_file() and (d/'truth.json').is_file())
    rec = read(recdir/'record.json')
    gt = read(recdir/'truth.json')
    require(diagnosis['id'] == rec['id'] == gt['id'] == i, i+' ID mismatch')
    require(rec['input'] == diagnosis['input'] and rec['archive'] == diagnosis['raw'], i+' source mismatch')
    for key, name in [('input','input.png'), ('reference','reference.png'), ('depth','raw.png')]:
        verify(b/name, diagnosis[key])
    if args.remote:
        fields = [report/'chapter47'/'raw'/i, report/'paired43'/i]
        gt_paths = [root/gt['source']]
    else:
        fields = ([p/'raw'/i for p in sorted(root.glob('07-*'))] +
                  [p/'geometry'/i for p in sorted(root.glob('02-*'))])
        gt_paths = [p/'gt'/(i+'.npz') for p in sorted(root.glob('04-*'))]
        gt_paths.extend(d/'truth.npz' for d in fields)
    raw = first(d/'raw.npz' for d in fields)
    require(raw is not None, i+' missing F depth')
    verify(raw, rec['archive'])
    with np.load(raw, allow_pickle=False) as q:
        z, m = q['depth'], q['mask'].astype(bool)
        if 'alpha' in q:
            require(np.array_equal(m, q['alpha'] > .5), i+' alpha/mask mismatch')
    check_depth(z, m, i+' F')
    f, ranges = encode(z, m)
    with Image.open(b/'raw.png') as im:
        require(np.array_equal(grid(f), np.asarray(im.convert('RGBA'))), i+' F does not match raw.png')
    target = first(gt_paths)
    original = target is not None
    if not original:
        target = first(s/'truth.npz' for s in sources)
    if target is None:
        if args.remote or args.strict:
            raise FileNotFoundError(i+' missing GT: '+gt['source'])
        return False
    target_sha = gt['original' if original else 'archive']
    verify(target, target_sha)
    with np.load(target, allow_pickle=False) as q:
        if original:
            truth, support = q['depth'], q['mask'].astype(bool)
        else:
            truth = q['gt']
            support = truth > 0
        have_cameras = 'view' in q or 'K' in q
        if have_cameras:
            e, k = cameras()
            require(np.allclose(q['view'], e) and np.allclose(q['K'], k), i+' GT camera mismatch')
        if 'angles' in q:
            require(np.allclose(q['angles'], ANGLES), i+' GT angle order mismatch')
    check_depth(truth, support, i+' GT')
    with Image.open(b/'gt-mask.png') as im:
        require(np.array_equal(grid(support)[...,0], np.asarray(im.convert('L')) > 0), i+' GT mask mismatch')
    common = m & support
    o, gt_ranges = encode(truth, support)
    hybrid = z.copy()
    hybrid[common] = truth[common]
    d, _ = encode(hybrid, m, ranges)
    require(np.array_equal(d[~common], f[~common]) and np.array_equal(d[...,3], f[...,3]), i+' D changed support')
    views = []
    for j, (lo, hi) in enumerate(ranges):
        c = common[j]
        vals = truth[j][c]
        clips = int(((vals < lo) | (vals > hi)).sum())
        views.append(dict(view=j+1, F_range=[float(lo), float(hi)], O_range=list(map(float, gt_ranges[j])),
                          F_fg=int(m[j].sum()), GT_fg=int(support[j].sum()), common=int(c.sum()),
                          clipped=clips, clip_fraction=clips/len(vals) if len(vals) else None,
                          D_changed=int((d[j,:,:,0] != f[j,:,:,0]).sum())))
    dest = args.out/i
    dest.mkdir(parents=True, exist_ok=True)
    meta = dict(id=i, diagnostic_only=True, script=sha(Path(__file__)), input=rec['input'],
                reference=diagnosis['reference'], raw=rec['archive'], depth=diagnosis['depth'],
                gt=target_sha, gt_source=gt['source'], gt_original=gt['original'],
                gt_format='depth+mask' if original else 'archived_gt',
                gt_mask=sha(b/'gt-mask.png'), cameras_checked=have_cameras, angles_deg=ANGLES,
                O=atomic_png(dest/'O.png',o), D=atomic_png(dest/'D.png',d),
                D_policy='Replace only F and GT intersection Z, retain F bounds and alpha',
                common=int(common.sum()), clipped=sum(v['clipped'] for v in views), views=views)
    tmp = dest/'meta.tmp'
    tmp.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(dest/'meta.json')
    print('OK', i, 'common', meta['common'], 'clipped', meta['clipped'], flush=True)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--remote',action='store_true')
    p.add_argument('--strict',action='store_true')
    p.add_argument('--ids',nargs='+')
    p.add_argument('--lab',type=Path,default=Path('/home/3d-lab'))
    p.add_argument('--local-root',type=Path,default=Path.home()/'thesis'/'第三章')
    p.add_argument('--report',type=Path)
    args = p.parse_args()
    root = args.lab if args.remote else args.local_root
    report = args.report or (root/'results/pilot-v1/report' if args.remote else Path(__file__).resolve().parents[1])
    names = [r['id'] for r in read(report/'inspect65'/'plan.json')]
    ids = args.ids or names
    require(len(set(ids)) == len(ids) and set(ids) <= set(names), 'Invalid or duplicate ID')
    missing = [i for i in ids if not prepare(i, args, report, root)]
    print('Prepared', len(ids)-len(missing), 'of', len(ids), 'missing', missing)


if __name__ == '__main__':
    main()
