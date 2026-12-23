"""Lock the top four using A only. Capture the denoising trajectory for local resampling."""
import csv
import json
import numpy as np
import hashlib
from PIL import Image
from repair_cases import cases, OUT, ROOT, SPLIT, NEW
from suite import DATA, record, load_pipe, seed_all, synth

def lock():
    rows=list(csv.DictReader((OUT/'screen.csv').open()))
    assert len(rows)==46 and set(NEW).issubset(r['object'] for r in rows)
    path=OUT/'selection.txt'
    spec=''.join(r['split']+'/'+r['object']+'\n' for r in rows[:4])
    if path.exists():
        assert path.read_text()==spec
    else:
        path.write_text(spec)
    for n in NEW:
        obj=ROOT/SPLIT/n
        target=obj/'predict.json'
        sha=hashlib.sha256((DATA/SPLIT/n/'input.png').read_bytes()).hexdigest()
        if target.exists():
            assert json.loads(target.read_text())['input_sha256']==sha
        else:
            target.write_text(json.dumps(dict(input_sha256=sha,
                preprocessing='alpha crop with .65 foreground, no Gaussian prediction',foreground=.65)))


def trace(a):
    pipe=load_pipe(False)
    original=pipe.scheduler.step
    states=[]
    def capture(*args,**kw):
        step=original(*args,**kw)
        states.append(step[0].detach().clone().cpu().numpy())
        return step
    file=a.dest/'trajectory-v1.npy'
    if file.exists():
        return
    pipe.scheduler.step=capture
    try:
        if not (a.dest/'generate.json').exists():
            record(a,'generate',synth)
        else:
            seed_all(a.seed)
            img=pipe(Image.open(a.out/'reference.png'),num_inference_steps=a.steps).images[0]
            d=np.abs(np.asarray(img,dtype='f')-np.asarray(Image.open(a.dest/'views.png'),dtype='f'))
            print('replay',a.out.name,a.seed,round(float(d.mean()),6),flush=True)
            assert d.mean()<1.0
        assert len(states)==a.steps and np.isfinite(states).all()
        with file.with_suffix('.partial').open('wb') as f:
            np.save(f,np.stack(states))
        file.with_suffix('.partial').replace(file)
    finally:
        pipe.scheduler.step=original


if __name__=='__main__':
    import sys
    lock()
    if 'lock' not in sys.argv:
        for i,a in cases(['A']):
            trace(a)
