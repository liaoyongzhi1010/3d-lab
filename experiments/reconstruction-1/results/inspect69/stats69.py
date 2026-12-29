"""Run from the workspace root with Python 3.8+ (standard library only).

    python3 -B inspect69/stats69.py
    python3 -B inspect69/stats69.py --strict

Partial snapshots are allowed by default. Each comparison uses only its own
verified pairs. --strict requires all 156 O/D scores. An inconsistent hash,
seed or metric is always fatal. The optional --out directory defaults to
inspect69/data. matched.csv is the complete 78-row ledger; blank values are
pending. objects.csv, summary.csv, joint.csv and conflicts.csv report paired
effects. In summary.csv, delta = left minus right. Each object has one vote
after averaging its available paired seeds. Confidence intervals resample
objects, not individual seeds or views. A one-object interval is undefined.
The baseline_nonzero scope selects pairs with right-arm err3 > 0, so it must
be read alongside new conflicts on originally zero pairs in conflicts.csv.
O uses full GT depth and mask. D substitutes only common-foreground Z under
F's original mask and encoding bounds. Neither is a deployable inference arm.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE/'archive' if (HERE/'archive/inspect66/plan.json').exists() else HERE.parent
OLD = ROOT / 'inspect66'
BASE = ROOT / 'inspect65'
METRICS = ('met3r', 'lpips', 'iou', 'overlap', 'err1', 'err3')
COMPARISONS = ('OF', 'DF', 'OD', 'OA', 'FA')


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


@lru_cache(None)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(name, arms=False):
    with (OLD/'data'/name).open(encoding='utf-8-sig', newline='') as stream:
        rows = {}
        for r in csv.DictReader(stream):
            key = (r['id'], int(r['seed']))
            if arms:
                key += (r['arm'],)
            check(key not in rows, (name, key, 'duplicate'))
            rows[key] = r
        return rows


def write(folder, name, rows, columns=None):
    path = folder / (name + '.csv')
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as stream:
        w = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def fixed(meta, i, n):
    # The earlier chapter47/run.py and inspect58/infer.py recorded F=0.75
    # via zero modulation and the protocol name respectively.
    scale = [meta[k] for k in ('base', 'scale') if k in meta]
    if scale:
        return all(t == .75 for t in scale) and meta.get('delta', 0) == 0
    if meta.get('amp') == [0, 0, 0] and meta.get('trace') == []:
        return meta['weights'] == read(BASE/'bases'/i/'diagnosis.json')['raw']
    return (i == 'N10' and n in (123, 2026) and meta.get('strength') is None
            and meta.get('origin') == f'../inspect58/extra/N10-{n}/F.json')


def verify(row, arm, archived):
    i, n = row['id'], row['seed']
    old = arm in 'AF'
    sub = Path('runs', f'{i}-{n}')
    d = HERE/sub
    if old:
        d = (OLD if (OLD/sub/(arm+'.json')).is_file() else BASE)/sub
    png, meta, score = (d/(arm+'.png'), d/(arm+'.json'), d/f'score_{arm}.json')
    if not old and not (png.is_file() and meta.is_file()):
        return 'syncing' if any(p.is_file() for p in (png, meta, score)) else 'pending'
    m = read(meta)
    allowed = {i, f'{i}s{n}', f'{i}-{n}'} if old else {i}
    check(m.get('id', m.get('case', i if old else None)) in allowed
          and m['arm'] == arm and m['seed'] == n and m['steps'] == 36, (meta, 'pairing'))
    check(sha(png) == m['rgb']
          and m['reference'] == row['reference'] and m.get('input', row['input']) == row['input'],
          (meta, 'RGB, reference or input hash'))
    if arm == 'A':
        check(not m.get('depth'), (meta, 'unexpected depth'))
    else:
        check(m['depth'] == row['depth_'+arm] and fixed(m, i, n), (meta, 'depth or scale'))
    if old:
        a = archived[i, n, arm]
        check(a['sha'] == m['rgb'] and a['reference'] == row['reference']
              and a['gt'] == row['gt'] and a['depth'] == (m.get('depth') or ''), (meta, 'archive'))
    else:
        check(m['F_sha'] == row['sha_F'] and m['scale'] == .75, (meta, 'unmatched F'))
        row['script_'+arm] = m['script']
    row['sha_'+arm] = m['rgb']
    if not old and not score.is_file():
        return 'generated'
    s = read(score)
    check(s['id'] in allowed and s['arm'] == arm and s['seed'] == n
          and s['sha'] == m['rgb'] and s['gt'] == row['gt'], (score, 'pairing or image hash'))
    check([v['v'] for v in s['views']] == list(range(1, 7)), (score, 'view order'))
    for k in METRICS:
        x = s['avg'][k]
        check(math.isfinite(x) and abs(x-fmean(v[k] for v in s['views'])) < 1e-7, (score, k))
        if old:
            check(x == float(a[k]) == row[k+'_'+arm], (score, k, 'CSV mismatch'))
        row[k+'_'+arm] = x
    return 'verified'


def collect():
    plan = read(HERE/'plan.json')
    check(plan == read(OLD/'plan.json') and len({t['id'] for t in plan}) == len(plan) == 26,
          'Unexpected plan')
    pairs, archive = indexed('pairs.csv'), indexed('scores.csv', arms=True)
    rows = []
    for t in plan:
        i = t['id']
        check(len(set(t['seeds'])) == len(t['seeds']) == 3, (i, 'seeds'))
        b, c = BASE/'bases'/i, HERE/'conditions'/i
        info = dict(input=sha(b/'input.png'), reference=sha(b/'reference.png'),
                    gt=sha(b/'GT.png'), gt_mask=sha(b/'gt-mask.png'), depth_F=sha(b/'raw.png'))
        if (c/'meta.json').is_file():
            q = read(c/'meta.json')
            check(q['id'] == i and q['diagnostic_only'] and q['depth'] == info['depth_F']
                  and all(q[k] == info[k] for k in ('reference', 'input', 'gt_mask')), (i, 'conditions'))
            for arm in 'OD':
                path = c/(arm+'.png')
                check(sha(path) == q[arm], (path, 'condition hash'))
                info['depth_'+arm] = q[arm]
        for j, n in enumerate(t['seeds']):
            p = pairs.pop((i, n))
            check(p['label'] == t['label'] and int(p['focus']) == int(t['focus'])
                  and int(p['order']) == j, (i, n, 'plan'))
            r = dict(id=i, seed=n, label=p['label'], focus=int(t['focus']), order=j, **info)
            for arm in 'AFOD':
                if arm in 'AF':
                    r.update({k+'_'+arm: float(p[k+'_'+arm]) for k in METRICS})
                r['status_'+arm] = verify(r, arm, archive)
            for pair in COMPARISONS:
                left, right = pair
                if all(r['status_'+a] == 'verified' for a in pair):
                    for k in METRICS:
                        r[k+'_'+pair] = r[k+'_'+left] - r[k+'_'+right]
            rows.append(r)
    check(not pairs, 'Unplanned rows in pairs.csv')
    return rows


@lru_cache(None)
def draws(n):
    rng = random.Random(6501)
    return [rng.choices(range(n), k=n) for _ in range(10000)]


def interval(values):
    n = len(values)
    if n < 2:
        return None, None
    boot = sorted(sum(values[i] for i in indices)/n for indices in draws(n))
    return boot[249], boot[9749]


def aggregate(rows):
    summary, objects, joint, conflicts = [], [], [], []
    for pair in COMPARISONS:
        a, b = pair
        def both(r):
            return r['met3r_'+pair] < 0 and r['lpips_'+pair] < 0
        def err(r, arm):
            return r['err3_'+arm]
        paired = [r for r in rows if 'err3_'+pair in r]
        scopes = dict(all=paired, initial=[r for r in paired if r['order'] == 0],
                      focus=[r for r in paired if r['focus']],
                      baseline_nonzero=[r for r in paired if err(r, b) > 0])
        for scope, sample in scopes.items():
            groups = defaultdict(list)
            for r in sample:
                groups[r['id']].append(r)
            meta = dict(scope=scope, comparison=a+'-'+b, pairs=len(sample), objects=len(groups))
            count3 = sum(len(g) == 3 for g in groups.values())
            means = []
            for i, g in groups.items():
                obj = dict(comparison=a+'-'+b, id=i, label=g[0]['label'], seeds=len(g),
                           both=sum(map(both, g)))
                for k in METRICS:
                    for suffix, label in ((a, 'left'), (b, 'right'), (pair, 'delta')):
                        obj[k+'_'+label] = fmean(r[k+'_'+suffix] for r in g)
                means.append(obj)
                if scope == 'all':
                    objects.append(obj)
            joint.append(dict(**meta, both_pairs=sum(map(both, sample)),
                              both_objects=sum(x['met3r_delta']<0 and x['lpips_delta']<0 for x in means),
                              complete_objects=count3, both_all_three=sum(x['both'] == 3 for x in means)))
            conflicts.append(dict(**meta, baseline_positive=sum(err(r,b)>0 for r in sample),
                left_positive=sum(err(r,a)>0 for r in sample),
                resolved=sum(err(r,b)>0 and err(r,a)==0 for r in sample),
                reduced_nonzero=sum(err(r,b)>err(r,a)>0 for r in sample),
                equal_nonzero=sum(err(r,b)==err(r,a)>0 for r in sample),
                increased_nonzero=sum(err(r,a)>err(r,b)>0 for r in sample),
                introduced=sum(err(r,a)>0 and err(r,b)==0 for r in sample),
                both_zero=sum(err(r,a)==err(r,b)==0 for r in sample)))
            for k in METRICS:
                delta = [x[k+'_delta'] for x in means]
                lo, hi = interval(delta)
                summary.append(dict(**meta, metric=k,
                    left=fmean(x[k+'_left'] for x in means) if means else None,
                    right=fmean(x[k+'_right'] for x in means) if means else None,
                    delta=fmean(delta) if means else None, lo=lo, hi=hi,
                    median=median(delta) if means else None,
                    lower_objects=sum(x<0 for x in delta), equal_objects=sum(x==0 for x in delta),
                    lower_pairs=sum(r[k+'_'+pair]<0 for r in sample),
                    equal_pairs=sum(r[k+'_'+pair]==0 for r in sample)))
    return summary, objects, joint, conflicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--out', type=Path, default=HERE/'data')
    args = parser.parse_args()
    rows = collect()
    counts = {a:sum(r['status_'+a] == 'verified' for r in rows) for a in 'AFOD'}
    print('Verified', counts, 'of', len(rows), 'per arm')
    check(not args.strict or min(counts.values()) == 78, 'Incomplete O/D runs')
    summary, objects, joint, conflicts = aggregate(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    fields = ['id','seed','label','focus','order','input','reference','gt','gt_mask']
    fields += ['depth_'+a for a in 'FOD'] + ['script_O','script_D']
    fields += [k+'_'+a for a in 'AFOD' for k in ('status','sha')]
    fields += [k+'_'+a for k in METRICS for a in (*'AFOD', *COMPARISONS)]
    write(args.out, 'matched', rows, fields)
    write(args.out, 'objects', objects, ['comparison','id','label','seeds','both'] +
          [k+'_'+s for k in METRICS for s in ('left','right','delta')])
    for name, data in [('summary', summary), ('joint', joint), ('conflicts', conflicts)]:
        write(args.out, name, data)
    for t in joint:
        if t['scope'] == 'all':
            print(t['comparison'], 'both', t['both_pairs'], '/', t['pairs'],
                  'all three', t['both_all_three'], '/', t['complete_objects'])


if __name__ == '__main__':
    main()
