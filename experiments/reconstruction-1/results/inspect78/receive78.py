"""Receive evaluated A/F pairs, or prefetch complete fields on the same SSH channel."""
import json,shlex,os,sys,tarfile,subprocess,hashlib,shutil
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
parts=['.','transfer','side']
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
prefix=Path('conditioned' if '--conditioned' in sys.argv else '.')
early='--fields' in sys.argv
paths={}
for part in parts:
    for row in read(Path('../inspect77',part,'plan.json')):
        tag=f"{row['id']}-{row['seed']}"
        d=prefix/part/'fields'/tag
        score=prefix/part/'novel'/tag/'metrics.json'
        if early:
            for a in 'FA':
                marker=d/(a+'-field.json')
                if not marker.exists():
                    paths[str(marker)]=[str(d/(a+'-'+s)) for s in ('field.png','alpha.png','poses.npz','field.json')]
        elif not score.exists():
            paths[str(score)]=[str(d/(a+'-'+s)) for a in 'FA' for s in ('field.png','alpha.png','poses.npz','field.json')]+[str(score)]
            paths[str(score)]=[q for q in paths[str(score)] if not Path(q).exists()]
goal=180 if early else 90
assert len(paths)<=goal
if not paths: print('Already complete');sys.exit(0)
allow=set(sum(paths.values(),[]))
code="""import sys,tarfile
from pathlib import Path
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tf:
 for key,names in %r.items():
    if Path(key).is_file():
        for name in names:
            p=Path(name)
            assert p.is_file() and not p.is_symlink()
            tf.add(name)
"""%paths
args=['ssh','-S',os.environ['CH3_CONTROL'],'-o','ProxyCommand=false','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p',os.environ['CH3_PORT'],os.environ['CH3_HOST'],"cd /home/3d-lab/results/pilot-v1/report/inspect78 && python3 -c "+shlex.quote(code)]
n=0
with subprocess.Popen(args,stdout=subprocess.PIPE) as p:
    with tarfile.open(fileobj=p.stdout,mode='r|') as tf:
        for info in tf:
            assert info.isfile() and info.name in allow and info.size<=6000000
            f=Path(info.name);f.parent.mkdir(parents=True,exist_ok=True)
            assert f.resolve().is_relative_to(Path.cwd())
            tmp=f.with_suffix('.part')
            with tmp.open('wb') as h:shutil.copyfileobj(tf.extractfile(info),h)
            assert tmp.stat().st_size==info.size
            if early and f.name.endswith('-field.json'):
                item=read(tmp)
                for k,s in [('render','field.png'),('alpha','alpha.png')]:
                    assert digest(f.parent/(item['arm']+'-'+s))==item[k]
                n+=1
            if f.name=='metrics.json':
                metrics=read(tmp)
                d=f.parent.parent.parent/'fields'/f.parent.name
                for a in 'AF':
                    for k,s in [('render','field.png'),('alpha','alpha.png'),('poses','poses.npz')]:
                        assert digest(d/(a+'-'+s))==metrics[a][k]
                n+=1
            tmp.replace(f)
    assert p.wait()==0
print(n,'new,',goal-len(paths)+n,('fields' if early else 'verified A/F pairs'),'on disk')
