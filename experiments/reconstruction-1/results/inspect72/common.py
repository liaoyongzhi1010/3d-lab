import os,sys,json,hashlib,time,shutil
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p);t=p.with_suffix('.tmp')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False))
    t.replace(p)
plan=read('plan.json')
def tasks():
    for j in range(3):
        for v in plan:yield v['id'],v['seeds'][j]
def folder(i,n):return Path('runs',f'{i}-{n}')
def base(i):return Path('../inspect65/bases',i)
def copy(p,q):
    if not q.exists():shutil.copyfile(p,q)
    assert sha(p)==sha(q)
if os.environ.get('PILOT72')=='1':
    byid={row['id']:row for row in plan}
    plan=[byid[i] for i in ['H05','X214','X082','N10','X212','X162']]
