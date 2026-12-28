from visibility import test
from local import image
from prepare import sha
from pathlib import Path
import csv,sys,numpy as np,json
def jobs():
    b=Path('../inspect61')
    known=set()
    for p in sorted((b/'runs').glob('*/A.png')):
        i,s=p.parent.name.split('-')
        src=b/'data'/i
        known.add(sha(src/'input.png'))
        gt=b/'truth'/i/'masks.npz'
        yield i,s,json.loads((src/'source.json').read_text())['collection'],p,src/'raw.npz','depth',src/'raw.png',gt
    for src in sorted(Path('../inspect62/cases').iterdir()):
        i=src.name
        if sha(src/'input.png') in known:continue
        meta=json.loads((src/'source.json').read_text())
        if meta['scale']!=.75:continue
        gt=(Path('..')/meta['paths']['GT']).parent/'gt-mask.png'
        if i=='T10':d,k=Path('../paired43/T10/raw.npz'),'depth'
        elif meta['origin']=='chapter47':d,k=Path('../inspect57/gen')/i/'confidence.npz','tgs'
        else:d,k=(Path('..')/meta['paths']['D']).with_suffix('.npz'),'depth'
        if d.exists() and gt.exists():yield i,str(meta['seed']),'additional',src/'A.png',d,k,src/'D.png',gt
def run():
    data=[]
    for i,s,group,p,d,k,m,gt in jobs():
        depth=np.load(d)[k]
        fg=image(m,'RGBA')[...,3]>127
        assert depth.shape==fg.shape and (depth[fg]>0).mean()>.98,(i,k)
        preview=image(p)
        for mode in ['camera','box']:
            res=test(preview,depth,fg,mode=='box')
            t=None if not gt.is_file() else np.load(gt)['truth'].astype(bool) if gt.suffix=='.npz' else image(gt)[...,0]>0
            for v in range(6):
                for role,x in res.items():
                    data.append(dict(id=i,seed=s,group=group,view=v+1,mode=mode,role=role,n=int(x[v].sum()),true_object=int((x[v]&t[v]).sum()) if t is not None else None,sha=sha(p) if v==0 and role=='dispute' else ''))
        print(i,s,flush=True)
    with open('visibility.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    print('AUDIT_READY',len(data))
if __name__=='__main__':run()
