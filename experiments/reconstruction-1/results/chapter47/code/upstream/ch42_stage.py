"""Read only unguided outputs from the local diagnostic pool. No target RGB or object geometry."""
from mv41_base import *
def stage(c):
    parent=R/'report/check01'; d=D/c;d.mkdir(exist_ok=True)
    if c.startswith('N'):
        src=parent/'new'/c; r=read(src/'record.json');r.update(split='new',object=c)
    else:
        r=next(x for x in csv.DictReader((parent/'pool/inventory.csv').open()) if x['ID']==c)
        src=R/r['split']/r['object']
    n=int(r['seed'])
    for name,p,k in [('input.png',src/'input.png' if c[0]=='N' else LAB/'datasets/pilot-v1'/r['split']/r['object']/'input.png','source'),('reference.png',src/'reference.png','reference'),('A.png',src/'views.png' if c[0]=='N' else src/'A'/str(n)/'views.png','sha')]:
        assert sha(p)==r[k]
        if not (d/name).exists():shutil.copyfile(p,d/name)
        assert sha(d/name)==r[k]
    dump(d/'source.json',dict(ID=c,split=r['split'],object=r['object'],seed=n,input_sha=r['source'],reference_sha=r['reference'],baseline=r['sha']))
    dump(d/'A.json',dict(arm='A',seed=n,steps=36,reference=r['reference'],rgb=r['sha']))
    print('stage',c,r['object'],flush=True)
if __name__=='__main__':
    for c in sys.argv[1:]:stage(c)
