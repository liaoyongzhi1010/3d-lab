"""Challenge set selected by object type before generation, separate from the pilot."""
import csv
import hashlib
import json
import time
from types import SimpleNamespace
from gso import fetch, root, rev, manifest
from pipeline import LAB, predict, seed_all
from render_gso import prepare

from repro_cases import NAMES, SPLIT


def main():
    assert json.loads((root/'catalog.json').read_text())['sha'] == rev
    with manifest.open() as f:
        assert not set(NAMES).intersection(r['object_id'] for r in csv.DictReader(f))
    rows = []
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as pool:
        tasks = [pool.submit(fetch, (SPLIT, n)) for n in NAMES]
        for name, task in zip(NAMES, tasks):
            hashes = task.result()
            rows.append(dict(split=SPLIT,object_id=name,obj_sha256=hashes['model.obj'],
                             texture_sha256=hashes['texture.png']))
    with (root/f'{SPLIT}.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    import sys
    if '--assets' in sys.argv:
        return
    for row in rows:
        name = row['object_id']
        src = LAB/'datasets/pilot-v1'/SPLIT/name/'input.png'
        out = LAB/'results/pilot-v1'/SPLIT/name
        marker = out/'predict.json'
        if marker.exists():
            assert json.loads(marker.read_text())['input_sha256'] == hashlib.sha256(src.read_bytes()).hexdigest()
            continue
        prepare(row)
        target = out/'r18'
        target.mkdir(parents=True,exist_ok=True)
        seed_all(42)
        start = time.monotonic()
        stats = predict(SimpleNamespace(image=src, out=target, radius=1.8, alpha=.5, foreground=.65))
        (out/'reference.png').write_bytes((target/'reference.png').read_bytes())
        stats.update(seconds=time.monotonic()-start, input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                     radius=1.8)
        marker.write_text(json.dumps(stats,indent=2))
        print(name, stats['pixels'], flush=True)


if __name__=='__main__':
    main()
