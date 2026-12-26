"""Load held-out GT masks only AFTER all three feature maps have been written."""
from mv41_base import *
for i in read(Path('extra.json')):
    d=Path('data')/i
    src=Path(os.environ['PRE'])/i
    ori=read(src/'F.json')
    field=src if (src/'raw.npz').exists() else Path(os.environ['OLD'])/i
    assert sha(field/'raw.npz')==ori['weights']==read(d/'probe.json')['raw_hash']
    with np.load(field/'raw.npz') as z:
        depth=np.where(z['mask'],z['depth'],0).astype('f')
    gt=(grid(src/'gt-mask.png')[...,0]>0).astype('f')
    assert sha(src/'input.png')==ori['input']
    shutil.copyfile(src/'input.png',d/'input.png')
    np.savez_compressed(d/'fields.npz',tgs=np.ascontiguousarray(depth),gt=np.ascontiguousarray(gt))
    dump(d/'source.json',dict(id=i,truth='mask only',gt_mask_hash=sha(src/'gt-mask.png'),input=ori['input'],
        sha_archive=sha(d/'fields.npz'),sha_raw=ori['weights'],sha_gs=sha(field/'gs_raw.npz')))
