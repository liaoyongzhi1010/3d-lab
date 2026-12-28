"""Recheck archived hand example without counting it as an additional trial."""
from tables import *
import shutil
s=root/'supplement'
def assemble():
    rec=[]
    for n in [42,123,2026]:
        k=f'H17-{n}';d=s/'runs'/k;b=s/'data/H17';t=s/'truth/H17'
        for p in (d,b,t):p.mkdir(exist_ok=True,parents=True)
        def ensure(q,p):
            if not p.is_file():shutil.copyfile(root.parent/'inspect59'/q,p)
        for f in ('source.json','input.png','reference.png','raw.png'):ensure('data/H17/'+f,b/f)
        ensure('data/H17/GT.png',t/'GT.png')
        for a in 'AFK':
            src='data/H17/' if a=='A' and n==42 else 'runs/'+k+'/'
            for ext in ('.json','.png'):ensure(src+a+ext,d/(a+ext))
            name='score_'+a+'.json';ensure('runs/'+k+'/'+name,d/name)
            sc=get(d/name);r=get(d/(a+'.json'))
            assert sc['sha']==r['rgb']==sha(d/(a+'.png')) and sc['gt']==sha(t/'GT.png')
            assert n==r['seed']==sc['seed'] and r['reference']==sha(b/'reference.png') and r['steps']==36
            rec.append(dict(id='H17',seed=n,arm=a,met3r=sc['avg']['met3r'],lpips=sc['avg']['lpips'],rgb=sc['sha']))
    put('gesture.csv',rec)
if __name__=='__main__':assemble()
