"""Evaluation only. Score the frozen outputs from infer77.py using the inspect75 protocol."""
import argparse
import csv
import json
import math
import re
from statistics import mean
import time

from infer77 import ROOT, SEED, complete, sha


FRONT = ROOT/'front'
METRICS = ('met3r', 'lpips', 'overlap', 'iou', 'err1', 'err3')
PROTOCOL = dict(
    met3r='MASt3R, DINO16, FeatUp, cosine, 256x256, directed V1->V2 through V6->V1',
    lpips='AlexNet v0.1, 320x320, RGB vs matched target, range [-1,1]',
    iou='real37_eval.mask(RGB) vs gt-mask.png > 0, 320x320',
    overlap='MEt3R pair overlap fraction, diagnostic',
    err1='real37_eval.agreement, 1 px dilation',
    err3='real37_eval.agreement, 3 px dilation',
    aggregation='six observations per object and arm, equal object weight, delta = F - A')


def dump(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def table(path, rows):
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def paths(i, arm):
    tag = f'{i}-{SEED}'
    return ROOT/'bases'/i, ROOT/'runs'/tag/(arm+'.png'), FRONT/'scored'/(tag+'-'+arm)


def source(i, arm):
    base, png, _ = paths(i, arm)
    if not complete(base, arm):
        raise ValueError(f'Uncommitted input {png}')
    info = dict(id=i, seed=SEED, arm=arm, sha=sha(png), gt=sha(base/'GT.png'),
                gt_mask=sha(base/'gt-mask.png'), generation=sha(png.with_suffix('.json')),
                script=sha(__file__))
    if (base/'source.json').is_file():
        asset = json.loads((base/'source.json').read_text())
        expected = dict(id=i, input=sha(base/'input.png'), reference=sha(base/'reference.png'),
                        gt=info['gt'], gt_mask=info['gt_mask'])
        if any(asset[k] != v for k, v in expected.items()):
            raise ValueError(f'Asset mismatch for {i}')
        info.update(asset=sha(base/'source.json'), object_id=asset['object_id'])
    return info


def saved(i, arm):
    expected = source(i, arm)
    _, _, out = paths(i, arm)
    stamp = out/'metadata.json'
    if not stamp.is_file():
        return None
    meta = json.loads(stamp.read_text())
    score = out/'metrics.json'
    if (meta['source'] != expected or meta['protocol'] != PROTOCOL
            or meta['metrics'] != sha(score)):
        raise ValueError(f'Changed source, settings or scores for {out}')
    result = json.loads(score.read_text())
    if any(result[k] != expected[k] for k in ('id', 'arm', 'seed', 'sha', 'gt', 'gt_mask')):
        raise ValueError(f'Score provenance mismatch for {out}')
    if [r['v'] for r in result['views']] != list(range(1, 7)):
        raise ValueError(f'Invalid view order for {out}')
    for key in METRICS:
        values = [r[key] for r in result['views']]
        if not all(map(math.isfinite, values)) or abs(mean(values)-result['avg'][key]) > 1e-10:
            raise ValueError(f'Invalid {key} values for {out}')
    return result


def compute(work):
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    import eval46
    import mv41_base
    import real37_eval

    cv2.setNumThreads(1)
    device = torch.cuda.get_device_name()
    if 'A6000' not in device:
        raise RuntimeError(f'Expected an A6000, got {device}')
    torch.cuda.set_per_process_memory_fraction(.255)
    metric, lpips = eval46.build()
    helpers = {m.__name__: sha(m.__file__) for m in (eval46, mv41_base, real37_eval)}
    for i, arm in work:
        info = source(i, arm)
        base, png, out = paths(i, arm)
        start = time.monotonic()
        for image in (png, base/'GT.png', base/'gt-mask.png'):
            with Image.open(image) as im:
                if im.size != (640, 960):
                    raise ValueError(f'Expected 3x2 grid in {image}')
        truth = mv41_base.grid(base/'gt-mask.png')[..., 0] > 0
        if not truth.any(axis=(1, 2)).all():
            raise ValueError(f'Empty GT foreground for {i}')
        masks = np.stack([real37_eval.mask(frame) for frame in mv41_base.grid(png)])
        with torch.inference_mode():
            x = eval46.tensor(png)
            z = eval46.resize(x)
            lp = lpips(x, eval46.tensor(base/'GT.png')).flatten().tolist()
            ms, overlap = [], []
            for pair in torch.stack((z, torch.roll(z, -1, 0)), 1).split(2):
                values, visible = metric(images=pair, return_overlap_mask=True)
                ms.extend(values.flatten().tolist())
                overlap.extend(visible.float().flatten(1).mean(1).tolist())
            if not (len(ms) == len(lp) == len(overlap) == 6 and min(overlap) > 0):
                raise ValueError(f'Missing or invalid view pair for {i} {arm}')
            diag, _ = real37_eval.agreement(masks)
        rows = [dict(v=k+1, next=(k+1)%6+1, met3r=ms[k], lpips=lp[k], overlap=overlap[k],
                     iou=float((m & t).sum()/(m | t).sum()), **diag[k])
                for k, (m, t) in enumerate(zip(masks, truth))]
        avg = {key: float(np.mean([r[key] for r in rows])) for key in METRICS}
        if info != source(i, arm):
            raise ValueError(f'Input changed during scoring for {i} {arm}')
        out.mkdir(parents=True, exist_ok=True)
        dump(out/'metrics.json', dict(info, views=rows, avg=avg))
        dump(out/'metadata.json', dict(source=info, protocol=PROTOCOL, helpers=helpers,
                                      metrics=sha(out/'metrics.json'), device=device,
                                      torch=str(torch.__version__), seconds=time.monotonic()-start))
        print('SCORED', i, arm, avg, flush=True)


def summary(ids, dest):
    records, pairs, views = [], [], []
    for i in ids:
        row = dict(id=i, seed=SEED)
        for arm in 'AF':
            result = saved(i, arm)
            if result is None:
                raise ValueError(f'Missing score for {i} {arm}')
            _, _, out = paths(i, arm)
            records.append(dict(id=i, arm=arm, path=str(out.relative_to(ROOT)),
                                metadata=sha(out/'metadata.json'), metrics=sha(out/'metrics.json')))
            row.update({arm+'_'+k: result['avg'][k] for k in METRICS})
            for obs in result['views']:
                views.append(dict(id=i, seed=SEED, arm=arm, view=obs['v'], next=obs['next'],
                                  **{k: obs[k] for k in METRICS}))
        row.update({'delta_'+k: row['F_'+k]-row['A_'+k] for k in METRICS})
        row['both_lower'] = int(row['delta_met3r'] < 0 and row['delta_lpips'] < 0)
        pairs.append(row)
    stats = []
    for k in METRICS:
        diffs = [row['delta_'+k] for row in pairs]
        direction = {'iou': 'higher', 'overlap': 'diagnostic'}.get(k, 'lower')
        stats.append(dict(metric=k, objects=len(pairs), direction=direction,
                          A=mean(r['A_'+k] for r in pairs), F=mean(r['F_'+k] for r in pairs),
                          delta=mean(diffs), lower_objects=sum(d < 0 for d in diffs),
                          tied_objects=sum(d == 0 for d in diffs),
                          higher_objects=sum(d > 0 for d in diffs)))
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, rows in (('summary', stats), ('pairs', pairs), ('views', views)):
        name = key+'.csv'
        table(dest/name, rows)
        files[name] = sha(dest/name)
    dump(dest/'manifest.json', dict(ids=ids, seed=SEED, protocol=PROTOCOL, files=files,
                                    records=records, script=sha(__file__),
                                    both_lower=sum(r['both_lower'] for r in pairs)))
    print('FRONT DONE', dest, len(ids), 'objects', len(views), 'observations', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-only', action='store_true')
    parser.add_argument('ids', nargs='*')
    args = parser.parse_args()
    ids = sorted(args.ids) or sorted(d.name for d in (ROOT/'bases').iterdir()
                                     if d.is_dir() and re.fullmatch(r'Q[0-9]+', d.name))
    if ((not args.ids and len(ids) != 6) or len(set(ids)) != len(ids)
            or not all(re.fullmatch(r'Q[0-9]+', i) for i in ids)):
        parser.error('Expected six Q cases by default or an explicit unique list of Q cases')
    if not args.summary_only:
        work = [(i, arm) for i in ids for arm in 'AF' if saved(i, arm) is None]
        if work:
            compute(work)
    summary(ids, FRONT/'subsets'/'-'.join(ids) if args.ids else FRONT)


if __name__ == '__main__':
    main()
