"""Register visual and pixel hypotheses before the six fresh references are opened."""
from detail20_run import base,rows
from detail20_ref import digest
from pathlib import Path
import sys,json
P=Path(__file__).resolve().parent
def hashes():
    return {f.name:digest(f) for f in [base/'choices.json',base/'aux.json']+[P/f'detail20_{x}.py' for x in ['run','anchor','lift','ref','score','summary','prior','plates','final']]}
def freeze():
    assert all(not (base/r['scene']/'GT.png').exists() for r in rows())
    record=dict(main='Joint',secondary='Ray',gallery=['Joint','Ray','Clean','NoInsert'],methods=['W','Uniform','Equal144','Plane','Ray','Direct','Bound','Soft','Band','Low','Coherent','Simple','Rich','Clean','Mild','SoftGate','NoInsert','Deblur','Joint'],hashes=hashes(),
        note='10 pilot cases used to design variants. Joint tests restoration of structure with 24 extra steps, Equal144 controls step count. Ray is the conservative colour control. All 6 cases must be reported.')
    (base/'lock.json').open('x').write(json.dumps(record,indent=2))
def fit():
    import detail20_lift as ld,detail20_anchor as anchor,detail20_ref as ref
    lock=base/'lock.json'
    record=json.loads(lock.read_text())
    assert record['hashes']==hashes()
    for r in rows():
        b=base/r['scene']
        if not (b/'Uniform.json').exists() or (b/'fitted.json').exists():continue
        assert not (b/'GT.png').exists()
        if not (b/'first.json').exists():ld.run(r,False,'first')
        if not (b/'anchor.json').exists():anchor.generate(r,False,anchor.pilot,'anchor')
        assert all((b/(g+'.png')).is_file() for g in record['methods'])
        (b/'fitted.json').write_text(json.dumps(dict(lock=digest(lock),scene=r['scene'])))
    ref.render()
if __name__=='__main__':{'freeze':freeze,'fit':fit}[sys.argv[1]]()

