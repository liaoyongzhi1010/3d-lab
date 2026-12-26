"""Measure extraction bias on known RGB targets. This never changes generation or the primary masks."""
from mv41_base import *
from real37_eval import mask,agreement
import torch
assert 'A6000' in torch.cuda.get_device_name()
for c in sys.argv[1:]:
    d=D/c
    z=grid(d/'GT.png')
    m=np.stack([mask(x) for x in z])
    gt=grid(d/'gt-mask.png')[...,0]>0
    assert gt.shape==m.shape
    scores=[float((g&a).sum()/(g|a).sum()) for g,a in zip(gt,m)]
    diag,panel=agreement(m)
    result=dict(id=c,gt=sha(d/'GT.png'),truth=sha(d/'gt-mask.png'),iou=scores,extracted=[r['err1'] for r in diag])
    dump(d/'audit.json',result)
    Image.fromarray(panel).save(d/'GT-extract.png')
    print(c,np.mean(scores),np.mean(result['extracted']),flush=True)
