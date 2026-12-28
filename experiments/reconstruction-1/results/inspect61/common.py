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
def grid(x):
    return x.reshape((3,320,2,320)+x.shape[2:]).swapaxes(1,2).reshape((6,320,320)+x.shape[2:])

import sys,shutil
def copy(f,t):
    if not t.exists():shutil.copyfile(f,t)
    assert sha(f)==sha(t)
def items(batch):
    if batch=='screen':return [(i,42) for i in read('pool.json')]
    return [(i,n) for block in read('more.json' if batch in ('counts','scans') else 'plan.json')[batch] for n in block['seeds'] for i in block['ids']]
def base(i):
    return root/'data'/i
def trial(i,n):
    return root/'runs'/f'{i}-{n}'
def stage(i,n):
    f=base(i);d=trial(i,n);d.mkdir(parents=True,exist_ok=True)
    r=read(f/'source.json');r['seed']=n
    assert sha(f/'input.png')==r['input_sha'] and sha(f/'reference.png')==r['reference_sha']
    for name in ['input.png','reference.png','raw.png']:copy(f/name,d/name)
    if (f/f'A{n}.json').is_file():
        for ext in ['png','json']:copy(f/f'A{n}.{ext}',d/('A.'+ext))
    if n==42 and i in ('X112','X215','X124','X230'):
        for ext in ['png','json']:copy(f/('A.'+ext),d/('A.'+ext))
    dump(d/'source.json',r)
    return d
