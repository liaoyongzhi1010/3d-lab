"""Exploratory swap of the reliability score only. Reuse chapter47's frozen P schedule and scorer."""
import os,sys,hashlib,json,shutil
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
src=Path(os.environ['PRE'])
root=here/'rankgen'
os.environ['MV41']=str(root)
root.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
ids=(os.environ['DEV47']+' '+os.environ['ADD47']).split()
assert len(ids)==26
def copy(i,files):
    d=root/i
    d.mkdir(exist_ok=True)
    for name in files.split():
        f=src/i/name
        if not (d/name).exists():shutil.copyfile(f,d/name)
        assert sha(f)==sha(d/name)
    return d
def prepare(i):
    from scipy.stats import rankdata
    d=copy(i,'source.json input.png reference.png raw.png')
    p=here/'gen'/i/'confidence.npz'
    assert sha(p)==read(p.with_name('record.json'))['result']
    with np.load(p) as q:a=q['alpha'];s=q['dispersion']
    maps=np.zeros_like(a)
    for v in range(6):
        fg=a[v]>.5
        maps[v][fg]=(rankdata(a[v][fg])+rankdata(-s[v][fg])-1)/(2*fg.sum())
    m=maps.reshape(6,40,8,40,8).mean((2,4),dtype=np.float64).astype('<f4')
    h=hashlib.sha256(m.tobytes()).hexdigest()
    (d/'map.json').write_text(json.dumps(dict(origin=h,values=m.tolist()),separators=(',',':')))
if __name__=='__main__':
    op=sys.argv[1]
    if op=='prepare':
        for i in ids:prepare(i)
    elif op=='generate':
        import run
        assert run.D==root and 'A6000' in run.torch.cuda.get_device_name()
        pipe=run.load_pipe(True)
        pipe.set_progress_bar_config(disable=True)
        for i in ids:
            d=root/i
            if i=='H05':
                run.generate(pipe,i,'F',d/'map.json')
                assert sha(d/'F.png')==sha(src/i/'F.png')
            if not (d/'R.json').exists():
                run.generate(pipe,i,'P',d/'map.json')
                r=read(d/'P.json')
                assert r['weights']==read(d/'map.json')['origin'] and sha(d/'P.png')==r['rgb']
                r.update(arm='R',schedule='P',score='equal rank of alpha and negative sigma')
                shutil.copyfile(d/'P.png',d/'R.png')
                (d/'R.json').write_text(json.dumps(r,indent=2)+'\n')
            meta=read(d/'R.json');base=read(src/i/'P.json')
            assert all(meta[k]==base[k] for k in ('seed','depth','reference','input','steps','trace'))
            assert sha(d/'R.png')==meta['rgb']
            print('R',i,'verified',flush=True)
    elif op=='score':
        import score
        assert score.D==root and 'A6000' in score.torch.cuda.get_device_name()
        models=score.build()
        for i in ids:
            d=copy(i,'GT.png gt-mask.png')
            if not (d/'score_R.json').exists():score.score(d,'R',*models)
            row=read(d/'score_R.json')
            assert sha(d/'R.png')==row['sha'] and sha(d/'GT.png')==row['gt']
    else:raise ValueError(op)
