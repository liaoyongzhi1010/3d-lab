"""3.1: review baseline only. Cached flows are read-only. No guided views or meshes."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
from PIL import Image,ImageDraw
from suite import LAB,DATA,ROOT
D=ROOT/'report/zero-screen'
D.mkdir(parents=True,exist_ok=True)
GROUPS=('parts2','thin','repairpool','repro','evaluation','validation','openings')
def cases():
    seen=set()
    for g in GROUPS:
        for p in sorted((ROOT/g).glob('*/A/42/views.png')):
            root=p.parents[2]
            if root.name in seen:raise ValueError('duplicate '+root.name)
            seen.add(root.name)
            yield len(seen),g,root.name

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rgb(path):
    ref=Image.open(path).convert('RGBA')
    bg=Image.new('RGB',ref.size,(127,)*3)
    bg.paste(ref,mask=ref.getchannel('A'))
    return bg
def read(i,g,n,seed=42):
    path=ROOT/g/n
    q=path/'A'/str(seed)
    im=q/'views.png'
    log=json.loads((q/'generate.json').read_text())
    assert log['options']['arm']=='A' and log['options']['seed']==seed and log['options']['steps']==36
    assert digest(im)==log['sha256']
    src=DATA/g/n/'input.png'
    if 'input_sha256' in log:assert digest(src)==log['input_sha256']
    x=np.asarray(Image.open(im).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
    ref=path/'reference.png'
    row=dict(id=i,split=g,object=n,seed=seed,steps=36,input_sha256=digest(src),reference_sha256=digest(ref),views_sha256=digest(im))
    return row,[rgb(ref)]+[Image.fromarray(v) for v in x]
def board(rows,size):
    out=Image.new('RGB',(size*7,size*len(rows)+20),'white')
    draw=ImageDraw.Draw(out)
    for j in range(7):
        draw.text((size*j+size//2-12,2),'V%d'%j if j else 'Input',fill='black')
    for r,(name,imgs) in enumerate(rows):
        for j,img in enumerate(imgs):
            out.paste(img.resize((size-2,)*2,Image.Resampling.LANCZOS),(size*j,20+size*r))
        draw.text((5,24+size*r),name,fill='white',stroke_width=1,stroke_fill='black')
    return out
def sheet():
    rows=[]
    index=[]
    for i,g,n in cases():
        row,imgs=read(i,g,n)
        rows.append(('%02d'%i,imgs))
        index.append(row)
    with (D/'index.csv').open('w') as f:
        csvout=csv.DictWriter(f,fieldnames=index[0])
        csvout.writeheader()
        csvout.writerows(index)
    for j in range(0,len(rows),8):
        board(rows[j:j+8],156).save(D/('sheet%d.jpg'%(j//8)),quality=93,subsampling=0)
    print(len(rows),'unique objects')
def compare(i,g,n,seed):
    from render_gso import load_mesh,render
    row,base=read(i,g,n,seed)
    path=LAB/'datasets/gso'/n
    scan=load_mesh(path/'model.obj')
    tex=np.asarray(Image.open(path/'texture.png').convert('RGB'))
    refs=[base[0]]
    with np.load(DATA/g/n/'gt.npz') as f:
        for e,k in zip(f['view'],f['K']):
            _,m,uv,*_=render(scan,e,k,320)
            x=np.full((320,320,3),127,np.uint8)
            ij=(np.clip(uv,0,1)*(np.array(tex.shape[1::-1])-1)).round().astype(int)
            x[m]=tex[tex.shape[0]-1-ij[:,1],ij[:,0]]
            refs.append(Image.fromarray(x))
    out=Image.new('RGB',(2240,640),'white')
    for j,t in enumerate(base+refs):
        out.paste(t.resize((320,)*2,Image.Resampling.LANCZOS),((j%7)*320,(j//7)*320))
    out.save(D/('check-%d-%d.jpg'%(i,seed)),quality=97,subsampling=0)
    print(i,n,flush=True)
def extra():
    rows=[]
    for i,g,n in cases():
        if i not in {1,5,10,20,33,35,37,38,39,43,44,46,49,57,61,64,65,66}:continue
        for s in (123,2026):
            if (ROOT/g/n/'A'/str(s)/'generate.json').exists():
                _,imgs=read(i,g,n,s)
                rows.append(('%d / %d'%(i,s),imgs))
    for j in range(0,len(rows),8):
        board(rows[j:j+8],148).save(D/('extra%d.jpg'%(j//8)),quality=93,subsampling=0)
    print('other cached seeds',len(rows))
    rows=[]
    for i in (10,11,12,13):
        p=ROOT/'tracks3'/str(i)
        for s in (42,123,2026,314,2718):
            if (p/'A'/str(s)/'generate.json').exists():
                _,imgs=read(i,'tracks3',str(i),s)
                rows.append(('%d / %d'%(i,s),imgs))
    for j in range(0,len(rows),8):
        board(rows[j:j+8],166).save(D/('leg%d.jpg'%(j//8)),quality=94,subsampling=0)
    print('procedural',len(rows))

if __name__=='__main__':
    if sys.argv[1]=='sheet':sheet()
    if sys.argv[1]=='extra':extra()
    if sys.argv[1]=='compare':
        for i,g,n in cases():
            if str(i) in sys.argv[3:]:compare(i,g,n,int(sys.argv[2]))
