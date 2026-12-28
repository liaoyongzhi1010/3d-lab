"""Confirmatory structure set. No reference pixels decoded before locking and fitting."""
import sys,os,json
from pathlib import Path
R=Path(os.environ['R'])
base=R/'results/key20'
lockfile=base/'structure.json'
def sel():
    return [r for r in json.loads(lockfile.read_text()) if r['eligible']]
def freeze():
    import numpy as np
    rr=json.loads((base/'candidates/eligible.json').read_text())
    for r in rr:
        area=float(np.load(base/r['scene']/'mask.npz')['unseen'].mean())
        r.update(area=area,eligible=area>=.05)
    lockfile.open('x').write(json.dumps(rr,indent=2))
    print([(r['n'],r['area'],r['eligible']) for r in rr])
def main():
    op=sys.argv[1]
    if op=='freeze':return freeze()
    if op=='list':
        for r in sel():print(r['scene'])
        return
    if op=='video':
        from sweep_engine import generate
        k=sys.argv[2]
        assert k in [r['scene'] for r in sel()]
        return generate(k,base/k/'sweep',list(range(25)))
    from key20_cohort import f,paths,vid,patch
    with patch.object(f,'paths',paths),patch.object(vid,'listrows',lambda _:sel()):
        if op=='points':return vid.condition(False)
        if op=='fit':
            import key20_sweep as s
            return s.run(False,next(r for r in sel() if r['scene']==sys.argv[2]),s.groups)
        raise ValueError(op)
if __name__=='__main__':main()
