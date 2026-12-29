"""Only transfer completed data from this run through an existing SSH control connection."""
import os, pathlib, json, hashlib, shlex, subprocess, sys, tarfile, re
Path=pathlib.Path
os.chdir(Path(__file__).resolve().parent)
group=sys.argv[1]
assert group in ('gt','fields','novel','models')
marks={'gt':'meta.json','fields':'F-field.json','novel':'metrics.json','models':'F.ply'}
key=marks[group]
valid=re.compile(r'^[A-Z]\d{2,3}(?:-\d+)?$')
tags={f"{x['id']}-{x['seed']}" for x in json.loads(Path('plan.json').read_text())}
if group=='gt':tags={i.split('-')[0] for i in tags}
if group=='models':tags &= set(sys.argv[2:])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def j(p):return json.loads(p.read_text())
def check(d):
    if group=='gt':
        t=j(d/key)
        assert t['source_verified'] and t['rgb']==sha(d/'novel.png') and t['mask']==sha(d/'mask.png')
    if group in ('fields','models'):
        for arm in 'AF':
            src=Path('fields')/d.name
            t=j(src/(arm+'-field.json'))
            if group=='fields':
                assert t['render']==sha(d/(arm+'-field.png'))
                assert j(d/(arm+'-input.json'))['mask']==sha(d/(arm+'-masks.png'))
            else:assert t['ply']==sha(d/(arm+'.ply'))
todo=[]
for tag in sorted(tags):
    assert valid.fullmatch(tag)
    d=Path(group,tag)
    if (d/key).is_file():check(d)
    else:todo.append(tag)
if not todo:print('Already complete',group);sys.exit()
code="""import tarfile,sys
from pathlib import Path
with tarfile.open(mode='w|',fileobj=sys.stdout.buffer) as tf:
 for tag in %r:
  root=Path(%r,tag)
  if not (root/%r).is_file():continue
  if root.parent.name=='fields' and not (root/'A-field.json').is_file(): continue
  for p in sorted(root.iterdir(),key=lambda p:p.name==%r):
   if p.suffix in %r and p.is_file() and not p.is_symlink(): tf.add(p,arcname=tag+'/'+p.name)
"""%(todo,'fields' if group=='models' else group,key,key,('.ply',) if group=='models' else ('.npz','.png','.json'))
cmd=['ssh','-S',os.environ['CH3_CONTROL'],'-o','ProxyCommand=false','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p',os.environ['CH3_PORT'],os.environ['CH3_HOST'],
     "cd /home/3d-lab/results/pilot-v1/report/inspect77 && python3 -c "+shlex.quote(code)]
received=[]
with subprocess.Popen(cmd,stdout=subprocess.PIPE) as ssh:
    with tarfile.open(fileobj=ssh.stdout,mode='r|') as tf:
        for m in tf:
            f=Path(group,m.name)
            assert m.isfile() and len(f.parts)==3 and f.parent.name in todo
            assert re.fullmatch(r'[a-zA-Z0-9-]+\.(png|json|npz|ply)',f.name) and m.size<220000000
            f.parent.mkdir(exist_ok=True,parents=True)
            assert not f.parent.is_symlink()
            tmp=f.with_suffix('.part')
            with tmp.open('wb') as out:
                src=tf.extractfile(m)
                for block in iter(lambda:src.read(1024*1024),b''):out.write(block)
            assert tmp.stat().st_size==m.size
            tmp.replace(f)
            if f.name==key:
                check(f.parent)
                received.append(f.parent.name)
    assert ssh.wait()==0
print(group,len(received),'downloaded',len(tags)-len(todo)+len(received),'total',received[:6])
