"""Six additional toys, fixed by category before inference; not part of the initial split."""
import csv
import hashlib
import json
import time
from types import SimpleNamespace
from gso import fetch, root, rev, manifest
from pipeline import LAB, predict, seed_all
from render_gso import prepare

NAMES = ('SCHOOL_BUS', 'SORTING_BUS', 'FIRE_ENGINE', 'FIRE_TRUCK',
         'CITY_TAXI_POLICE_CAR', 'Granimals_20_Wooden_ABC_Blocks_Wagon')


def main():
    assert json.loads((root/'catalog.json').read_text())['sha'] == rev
    with manifest.open() as f:
        assert not set(NAMES).intersection(r['object_id'] for r in csv.DictReader(f))
    rows = []
    for name in NAMES:
        hashes = fetch(('vehicles',name))
        rows.append(dict(split='vehicles',object_id=name,obj_sha256=hashes['model.obj'],
                         texture_sha256=hashes['texture.png']))
    with (root/'vehicles.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        name = row['object_id']
        src = LAB/'datasets/pilot-v1/vehicles'/name/'input.png'
        out = LAB/'results/pilot-v1/vehicles'/name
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
