from pipeline import *
import csv
from types import SimpleNamespace
data=LAB/'datasets/pilot-v1'
base=LAB/'results/pilot-v1'
for split in ('validation','evaluation'):
    for src in sorted((data/split).glob('*/input.png')):
        out=base/split/src.parent.name
        out.mkdir(exist_ok=True,parents=True)
        if (out/'predict.json').exists(): continue
        seed_all(42)
        a=SimpleNamespace(image=src,out=out,radius=2.0,alpha=0.5,foreground=0.65)
        t=time.monotonic()
        stats=predict(a)
        stats.update(seconds=time.monotonic()-t,input_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
        (out/'predict.json').write_text(json.dumps(stats))
        print(split,src.parent.name,stats['pixels'],flush=True)
