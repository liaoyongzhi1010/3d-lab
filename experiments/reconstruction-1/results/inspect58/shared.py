from pathlib import Path
import os,json,hashlib
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
pre=Path(os.environ['PRE'])
old=Path(os.environ['OLD'])
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def dump(f,v):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(f)
def all_ids():
    cases=(os.environ['DEV47']+' '+os.environ['ADD47']).split()
    assert len(set(cases))==26
    first=['X082','N10','N24']
    return first+[x for x in cases if x not in first]
def pack(x):
    return x.reshape((3,2,320,320)+x.shape[3:]).swapaxes(1,2).reshape((960,640)+x.shape[3:])
def grid(x):
    return x.reshape((3,320,2,320)+x.shape[2:]).swapaxes(1,2).reshape((6,320,320)+x.shape[2:])
def reference(i):
    s=pre/i
    r=read(s/'source.json')
    assert sha(s/'input.png')==r['input_sha'] and sha(s/'reference.png')==r['reference_sha']
    assert sha(s/'raw.png')==read(s/'F.json')['depth']
    return s,r
def raw(i):
    d=pre/i if (pre/i/'gs_raw.npz').exists() else old/i
    assert sha(d/'gs_raw.npz')==read(root.parent/'inspect57'/'gen'/i/'record.json')['gs']
    return d/'gs_raw.npz'
