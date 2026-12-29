"""Rescore differing images once per seed. Reuse archived F for unchanged images."""
from pathlib import Path
import json,hashlib
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def select():
    jobs=[];recon=[];idx={}
    plan=read(Path('../inspect77/plan.json'))
    for r in sorted(plan,key=lambda x: (x['id']!='H05',x['seed']!=123)):
        k=r['id']+'-'+str(r['seed']);seen={r['F'][1]:k+'-F'}
        for a in 'SMH':
            name=k+'-'+a;d=Path('runs')/name;m=read(d/'meta.json')
            assert m['script']==sha('surface83.py') and m['source_rgb']==r['F'][1]
            assert sha(d/'rgb.png')==m['rgb']
            h=r['F'][1] if not m['pixels'] else m['rgb']
            if h not in seen:
                jobs.append(name)
                if a=='S':recon.append(name)
                seen[h]=name
            idx[name]=seen[h]
    Path('source83.json').write_text(json.dumps(idx,indent=1))
    Path('queue83.txt').write_text(' '.join(jobs))
    Path('recon83.txt').write_text(' '.join(recon))
    print(len(jobs),'unique new six-view sets,',len(recon),'new reconstructions',recon,flush=True)
if __name__=='__main__':select()
