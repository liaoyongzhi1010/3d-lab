"""Render B at one radius chosen by the validation fold. Keep the uncalibrated outputs intact."""
from suite import *

calibration=LAB/'results/calibration/radius'
scores=json.loads((calibration/'scores.json').read_text())
winner=max(scores,key=lambda k:np.mean(scores[k]))
assert float(winner)==1.8
for split in ('validation','evaluation'):
    for src in sorted((DATA/split).glob('*/input.png')):
        out=ROOT/split/src.parent.name
        target=out/'r18'
        target.mkdir(exist_ok=True)
        if not (target/'ready.json').exists():
            a=SimpleNamespace(image=src,out=target,radius=1.8,alpha=0.5,foreground=0.65)
            seed_all(42)
            stats=predict(a)
            if (target/'reference.png').read_bytes()!=(out/'reference.png').read_bytes():
                raise RuntimeError('Input mismatch')
            (target/'ready.json').write_text(json.dumps(stats))
            print('calibrated',split,src.parent.name,flush=True)
