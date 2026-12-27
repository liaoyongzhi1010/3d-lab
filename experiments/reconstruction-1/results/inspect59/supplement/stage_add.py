from mv41_base import *
from ch42_stage import stage
from ch42_shapes import make
for i in read(Path('pool.json')):
    d=D/i;d.mkdir(parents=True,exist_ok=True)
    if i[0]=='N':stage(i)
    else:
        for f in ['A.png','A.json']:shutil.copyfile(Path(os.environ['PREV'])/i/f,d/f)
    make(i)
    z=read(d/'source.json');a=read(d/'A.json')
    assert z['input_sha']==sha(d/'input.png') and z['reference_sha']==sha(d/'reference.png')==a['reference']
    assert sha(d/'A.png')==a['rgb'] and z['seed']==a['seed']==42 and a['steps']==36
    with np.load(d/'truth.npz') as t:mask=t['mask']
    pack(np.repeat(mask[...,None].astype('uint8')*255,3,axis=-1)).save(d/'gt-mask.png')
    dump(d/'checked.json',dict(seed=42,id=i,gt=sha(d/'GT.png'),mask=sha(d/'gt-mask.png'),input=sha(d/'input.png'),A=a['rgb'],reference=a['reference']))
