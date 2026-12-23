"""3.1: feed cached A views and, separately, reference RGB views through identical reconstruction."""
from types import SimpleNamespace
import hashlib, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from suite import LAB, ROOT, DATA, record, mesh
OUT=ROOT/'report/mesh-check31'
OUT.mkdir(exist_ok=True,parents=True)
CASES={
    'S10':('tracks3','10',[42,314,2718,123,2026]),
    'G72':('zero31','GEOMETRIC_SORTING_BOARD',[42]),
    'S36':('tracks3','36',[42]),
    'G71':('zero31','HAMMER_PEG',[42]),
    'G61':('openings','In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta',[42]),
    'S11':('tracks3','11',[42]),
    'G10':('thin','Breyer_Horse_Of_The_Year_2015',[42]),
}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def targets(code):
    g,n,_=CASES[code]
    if g=='tracks3':return np.load(DATA/g/n/'eval_rgb.npy')
    from render_gso import load_mesh,render
    d=LAB/'datasets/gso'/n
    scene=load_mesh(d/'model.obj')
    tex=np.asarray(Image.open(d/'texture.png').convert('RGB'))
    frames=[]
    with np.load(DATA/g/n/'gt.npz') as gt:
        for E,K in zip(gt['view'],gt['K']):
            _,mask,uv,*_=render(scene,E,K,320)
            x=np.full((320,320,3),127,np.uint8)
            ij=(np.clip(uv,0,1)*(np.array(tex.shape[1::-1])-1)).round().astype(int)
            x[mask]=tex[tex.shape[0]-1-ij[:,1],ij[:,0]]
            frames.append(x)
    return np.stack(frames)
def source(code,tag):
    g,n,_=CASES[code]
    if tag=='oracle':
        p=OUT/code/'oracle'/'source.png'
        if not p.exists():
            p.parent.mkdir(exist_ok=True,parents=True)
            x=targets(code)
            Image.fromarray(x.reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3)).save(p)
        return p
    s=int(tag[1:])
    q=ROOT/g/n/'A'/str(s)
    log=json.loads((q/'generate.json').read_text())
    a=log['options']
    assert (a['arm'],a['seed'],a['steps'])==('A',s,36)
    assert log['input_sha256']==sha(DATA/g/n/'input.png') and log['sha256']==sha(q/'views.png')
    return q/'views.png'
def folder(code,tag):
    p=source(code,tag)
    f=p.parent/'fusion48'
    if tag=='A42' and (f/'mesh.json').exists():
        opt=json.loads((f/'mesh.json').read_text())['options']
        if opt.get('amp') and opt['seed']==42 and opt['fusion']==48 and sha(f/'views.png')==sha(p) and (f/'mesh.obj').exists():return f
    return OUT/code/tag/'fusion48'
def run(code,tag):
    src=source(code,tag)
    d=folder(code,tag)
    d.mkdir(parents=True,exist_ok=True)
    if not (d/'views.png').exists():(d/'views.png').symlink_to(src)
    assert sha(d/'views.png')==sha(src)
    if not (d/'mesh.json').exists():
        g,n,_=CASES[code]
        args=SimpleNamespace(seed=42,amp=True,fusion=48,arm=tag,out=d.parent,dest=d,image=DATA/g/n/'input.png')
        record(args,'mesh',mesh)
    assert (d/'mesh.obj').stat().st_size>100 and (d/'cameras.npz').is_file()
    print('ready',code,tag,d.relative_to(ROOT),flush=True)
def tags(code):
    return ['A42','oracle']+['A'+str(s) for s in CASES[code][2][1:]]
if __name__=='__main__':
    import torch
    print(torch.cuda.get_device_name(),flush=True)
    assert 'A6000' in torch.cuda.get_device_name()
    for code in sys.argv[1:] or CASES:
        for tag in tags(code):run(code,tag)
