"""Re-index the existing ch.3 trials. No model, GT or score based routing."""
import csv,hashlib,json,sys,shutil
from pathlib import Path
home=Path(sys.argv[1] if len(sys.argv)>1 else '..')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def setup():
    ids={}
    r=home/'inspect59'
    t=home/'inspect58'
    for p in sorted((t/'confirm').glob('*/K.json')):
        i=p.parent.name
        n=read(p)['seed']
        b=home/'chapter47'/'raw'/i
        ids[f'{i}-{n}']=(b,b,b,p.parent)
    for p in sorted((t/'repeatK').glob('*/K.json')):
        i,n=p.parent.name.split('-')
        if n=='42':continue
        b=home/'chapter47'/'raw'/i;a=t/'extra'/p.parent.name
        ids[p.parent.name]=(b,a,a,p.parent)
    for base in [r,r/'supplement',r/'contrast']:
        for p in sorted((base/'runs').glob('*/K.json')):
            i,n=p.parent.name.split('-')
            b=(r if base.name=='contrast' else base)/'data'/i
            ids[p.parent.name]=(b,b if n=='42' else p.parent,p.parent,p.parent)
    return ids
def unpack(key,m):
    b,a,f,k=m
    files={x:str((b if x not in ['A','F','K'] else {'A':a,'F':f,'K':k}[x])/(x+'.png')) for x in ['input','A','F','K','GT','raw','reference']}
    z={x:sha(p) for x,p in files.items()}
    for tag in 'AFK':
        p=Path(files[tag]).with_suffix('.json');s=read(p)
        assert s['rgb']==z[tag] and s['seed']==int(key.split('-')[1]) and s['arm']==tag and s['steps']==36,(key,s)
        assert s['reference']==z['reference'] and s.get('input',z['input'])==z['input'],key
        if tag!='A':assert s['depth']==z['raw'],key
        if tag=='K':
            if 'device' in s:assert s['device']=='NVIDIA RTX A6000'
            else:assert p.parents[1].name=='repeatK'
            sc=p.parent/'score_K.json'
            if not sc.exists():sc=home/'inspect58'/'scoreK'/key.split('-')[0]/'score_K.json'
            assert read(sc)['gt']==z['GT'] and read(sc)['sha']==z['K']
    return files,z
if __name__=='__main__':
    jobs=setup()
    raw={};checks={}
    for key,m in jobs.items():
        raw[key],checks[key]=unpack(key,m)
    Path('check').mkdir(exist_ok=True)
    Path('check/list.json').write_text(json.dumps(raw,indent=1)+'\n')
    with open('audit.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['id','seed',*next(iter(checks.values())).keys()])
        for key,z in checks.items():w.writerow([*key.split('-'),*z.values()])
    print(len(raw),len(set(k.split('-')[0] for k in raw)))
    print(' '.join(raw))
