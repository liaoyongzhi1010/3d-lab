"""Register immutable inputs. Targets are staged apart and never opened by inference."""
from pathlib import Path
import hashlib,json,shutil,csv
root=Path(__file__).resolve().parent
r=root.parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def get(f):return json.loads(f.read_text())
def add(i,b,a,f,w=.75,tag='archive',fixed='F'):
    if not (f/(fixed+'.json')).exists():return
    ma=get(a.with_suffix('.json')); mf=get(f/(fixed+'.json'))
    paths=dict(A=a,F=f/(fixed+'.png'),input=b/'input.png',D=b/'raw.png',GT=b/'GT.png')
    if not paths['GT'].is_file():paths['GT']=r/'inspect61/truth'/i/'GT.png'
    if not paths['GT'].is_file() and i.startswith('g'):paths['GT']=r/'real38'/i/'GT.png'
    if not paths['GT'].is_file():return
    assert ma['rgb']==sha(a) and mf['rgb']==sha(paths['F'])
    assert ma['seed']==mf['seed'] and ma['steps']==mf['steps']==36
    assert mf['reference']==ma['reference'] and mf['depth']==sha(paths['D'])
    assert mf.get('scale',mf.get('base',w))==w
    src=sha(paths['input'])
    if src in already:return
    if i=='g06':i='S06'
    d=root/'cases'/i;d.mkdir(parents=True,exist_ok=True)
    for name,path in paths.items():
        dst=d/(name+'.png')
        if not dst.exists():shutil.copyfile(path,dst)
        assert sha(path)==sha(dst)
    already.add(src);ids.append(i)
    rec=dict(id=i,seed=ma['seed'],scale=w,steps=36,origin=tag,reference=ma['reference'],paths={k:str(x.relative_to(r)) for k,x in paths.items()},sha={k:sha(x) for k,x in paths.items()})
    (d/'source.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(i,tag,w)
already=set();ids=[]
for i in sorted((r/'chapter47/raw').iterdir()):
    if i.is_dir() and 's' not in i.name:
        add(i.name,i,i/'A.png',i,tag='chapter47')
for b in sorted((r/'inspect59/data').iterdir()):
    if b.is_dir():add(b.name,b,b/'A.png',r/'inspect59/runs'/(b.name+'-42'),tag='inspect59')
for b in sorted((r/'inspect61/data').iterdir()):
    d=r/'inspect61/runs'/(b.name+'-42')
    if b.is_dir() and b.name not in ['X215']:add(b.name,b,d/'A.png',d,tag='inspect61')
for b in sorted((r/'real38').glob('g*')):
    if b.is_dir() and (b/'GT.png').exists():
        add('R'+b.name[1:],b,b/'A42.png',b,.5,'real38','B42')
(root/'ids.json').write_text(json.dumps(ids)+'\n')
print(len(already),'unique input images')
