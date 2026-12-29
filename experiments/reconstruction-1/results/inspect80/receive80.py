"""Receive completed image sets and scores using an existing verified SSH connection."""
from pathlib import Path
import io,os,tarfile,shlex,subprocess,sys,hashlib,json
from run80 import plan,key,ROOT,sha,read
os.chdir(ROOT)
args=shlex.split(os.environ['CH3_SSH'])
request={}
for arm in ('geo','splat'):
    for r in plan():
        d=Path(arm)/key(r)
        rec=d/'record.json'; scores=d/'scores.json'
        if not rec.exists():request[str(rec)]=[str(d/f'N{i}.png') for i in range(1,7)]+[str(d/'alpha.png'),str(rec)]
        if not scores.exists():request[str(scores)]=[str(scores)]
if not request:print('all received');sys.exit(0)
send="""from pathlib import Path
import sys,tarfile
with tarfile.open(mode='w|',fileobj=sys.stdout.buffer) as t:
    for mark,names in %r.items():
        if Path(mark).is_file():
            for name in names:
                assert Path(name).is_file() and not Path(name).is_symlink()
                t.add(name)
"""%request
allow=set(sum(request.values(),[]))
args.append('cd /home/3d-lab/results/pilot-v1/report/inspect80 && python3 -c '+shlex.quote(send))
with subprocess.Popen(args,stdout=subprocess.PIPE) as p:
    with tarfile.open(mode='r|',fileobj=p.stdout) as t:
        for m in t:
            assert m.isfile() and m.name in allow and 0<m.size<2**22
            name=Path(m.name);name.parent.mkdir(parents=True,exist_ok=True)
            raw=t.extractfile(m).read()
            assert len(raw)==m.size
            if name.name=='record.json':
                body=json.loads(raw)
                assert body['render']==[sha(name.parent/f'N{i}.png') for i in range(1,7)] and body['alpha']==sha(name.parent/'alpha.png')
            if name.name=='scores.json':assert json.loads(raw)['record']==sha(name.parent/'record.json')
            tmp=name.with_suffix('.recv');tmp.write_bytes(raw);tmp.replace(name)
    assert p.wait()==0
for arm in ('geo','splat'):
    print(arm,*(len(list(Path(arm).glob('*/'+q+'.json'))) for q in ('record','scores')))
