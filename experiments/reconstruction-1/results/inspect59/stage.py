"""Set up archived, unguided seed 42 and reference data. GT kept separate from inference."""
from mv41_base import *
from ch42_stage import stage
from ch42_shapes import make
from mv41_gt import target
from pipeline import cameras
def copy(f,t):
    if not t.exists():shutil.copyfile(f,t)
    assert sha(t)==sha(f)
for i,r in read(Path('pool.json')).items():
    d=D/i; d.mkdir(parents=True,exist_ok=True)
    old=D.parent.parent/'inspect55'/'data'/i
    if i[0]=='H':
        src=Path(os.environ['PREV'])/i
        for n in 'source.json reference.png input.png A.png A.json GT.png GT.json'.split():copy(src/n,d/n)
    elif i[0]=='N':
        stage(i)
        make(i)
    else:
        stage(r['alias'])
        for n in 'source.json reference.png input.png A.png A.json'.split():copy(D/r['alias']/n,d/n)
        target(i)
    z=read(d/'source.json');a=read(d/'A.json')
    assert z['input_sha']==sha(d/'input.png')==sha(old/'input.png')
    assert z['reference_sha']==sha(d/'reference.png')==a['reference']
    assert sha(d/'A.png')==a['rgb'] and z['seed']==a['seed']==42 and a['steps']==36
    assert read(d/'GT.json')['rgb']==sha(d/'GT.png')
    with np.load(old/'truth.npz') as b:
        E,K=cameras();assert np.allclose(E,b['view']) and np.allclose(K,b['K'])
        gt=b['gt']>0
    pack(np.repeat(gt[...,None].astype('uint8')*255,3,axis=-1)).save(d/'gt-mask.png')
    dump(d/'checked.json',dict(seed=42,id=i,gt=sha(d/'GT.png'),mask=sha(d/'gt-mask.png'),input=sha(d/'input.png'),A=a['rgb'],reference=a['reference']))
    print('checked',i,flush=True)
