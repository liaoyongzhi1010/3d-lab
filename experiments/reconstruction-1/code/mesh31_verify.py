"""Cross-check fitted surfaces with a new sample draw, and pin image / mesh identities."""
import csv, json
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from mesh31 import CASES, OUT, ROOT, LAB, DATA, folder, sha, source, tags
from score import rotation
from pipeline import cameras
def draw(path,rot):
    m=trimesh.load(path,force='mesh',process=False,skip_materials=True)
    pts=trimesh.sample.sample_surface(m,50000,seed=821)[0] @ rot.T
    a,b=np.quantile(pts,[.01,.99],axis=0)
    return (pts-(a+b)*.5)/np.max(b-a)
def check():
    rows=[]
    for code,(g,n,seeds) in CASES.items():
        info=json.loads((OUT/(code+'.json')).read_text())['rows']
        assert [r['tag'] for r in info]==['truth',*tags(code)]
        for row in info[1:]:
            t=row['tag']
            d=folder(code,t)
            assert sha(d/'views.png')==row['src']==sha(source(code,t))
            assert sha(d/'mesh.obj')==row['mesh']
            opts=json.loads((d/'mesh.json').read_text())['options']
            assert opts['seed']==42 and opts['fusion']==48 and opts['amp']
            if code[0]=='G':
                p=LAB/'datasets/gso'/n/'model.obj'
                assert sha(p)!=row['mesh']
                with np.load(d/'cameras.npz') as f:
                    rot=rotation(f,{'view':cameras()[0]})
                a,b=draw(p,np.eye(3)),draw(d/'mesh.obj',rot)
                x,y=[np.mean(cKDTree(i).query(j)[0]<.02) for i,j in [(a,b),(b,a)]]
                fs=2*x*y/max(x+y,1e-12)
                print(code,t,round(row['fscore'],4),round(fs,4),flush=True)
                row['repeat_f']=float(fs)
            rows.append(dict(code=code,group=t,input_sha256=sha(DATA/g/n/'input.png'),views_sha256=row['src'],mesh_sha256=row['mesh'],repeat_f=row.get('repeat_f','')))
    assert len(set(r['mesh_sha256'] for r in rows))==len(rows)
    with (OUT/'identity.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
if __name__=='__main__':check()
