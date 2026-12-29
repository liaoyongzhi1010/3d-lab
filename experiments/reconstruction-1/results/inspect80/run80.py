"""Frozen chapter-3 inputs. Does not read any GT or score files for reconstruction."""
from pathlib import Path
import os,sys,json,hashlib,importlib,time,inspect
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
BASE=Path(os.getenv('CH3_BASELINE',ROOT.parent/'inspect77'))
SOURCE=Path(os.getenv('CH3_SOURCES',ROOT.parent))
ANGLES=[(90,0),(270,0),(115,12),(190,15),(305,0),(40,0)]
RIG=[(30,30),(90,-20),(150,30),(210,-20),(270,30),(330,-20)]
def read(path):return json.loads(path.read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
    return h.hexdigest()
def key(row):return f"{row['id']}-{row['seed']}"
def plan():
    p=BASE/'plan.json'
    assert sha(p)=='4497c7d5bf7a76ddcf2c4956b8ed3eb4cf5bf2846db60d1ca4980b8ef98c04b4'
    rows=read(p)
    assert len(rows)==len({key(r) for r in rows})==78
    ids=set(r['id'] for r in rows)
    assert len(ids)==26 and all(sum(r['id']==i for r in rows)==3 for i in ids)
    first=['H14-2026','X174-2718','N04-42','H04-42','X211-42']
    return sorted(rows,key=lambda r:first.index(key(r)) if key(r) in first else 10+(r['seed']!=42))
def inputs(row):
    im=SOURCE/row['F'][0]
    field=BASE/'fields'/key(row)
    mask=field/'F-masks.png'
    record=read(field/'F-input.json')
    assert sha(im)==row['F'][1]==record['source']==read(field/'F-field.json')['source']
    assert sha(mask)==record['mask']
    return im,mask
def images(row):
    im,m=inputs(row)
    raw=Image.open(im).convert('RGB')
    a=Image.open(m).convert('L')
    assert raw.size==(640,960) and a.size==(1920,320)
    tiles=[]
    for i in range(6):
        x,y=i%2*320,i//2*320
        tile=raw.crop((x,y,x+320,y+320))
        tile.putalpha(a.crop((i*320,0,i*320+320,320)))
        tiles.append(np.asarray(tile.resize((512,512),Image.Resampling.LANCZOS),np.float32)/255.)
    z=np.stack(tiles)
    return z[...,:3]*z[...,3:]+(1-z[...,3:]),z[...,3].copy()
def cameras(angles,size):
    W=[]
    for az,el in np.deg2rad(angles):
        v=-np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0.,0.,-1.],v);right/=np.linalg.norm(right)
        e=np.eye(4);e[:3,:3]=[right,np.cross(v,right),v];e[2,3]=2
        W.append(e)
    f=size/(2*np.tan(np.deg2rad(47.1)/2))
    k=np.array([[f,0,size/2],[0,f,size/2],[0,0,1.]])
    return np.array(W,np.float32),np.repeat(k[None],6,axis=0).astype('f')
def atomic(path,doc):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc,indent=1,allow_nan=False));tmp.replace(path)
def run(which,limit):
    rows=plan()
    for r in rows:inputs(r)
    print('Verified F input + U2Net masks',len(rows),flush=True)
    if which=='check':return
    assert which in ('geo','splat')
    rows=rows[:limit]
    from guard import unsafe
    while unsafe():time.sleep(2)
    import torch,cv2,random
    cv2.setNumThreads(1);torch.set_num_threads(1)
    from pipeline import cameras as upstream
    W,K=cameras(RIG,512);N,J=cameras(ANGLES,320)
    for x,y in zip((W,K),upstream(size=512)):np.testing.assert_allclose(x,y,atol=1.e-6)
    assert 'A6000' in torch.cuda.get_device_name()
    while unsafe(os.getpid()): time.sleep(1)
    torch.cuda.set_per_process_memory_fraction(0.445)
    adapter=importlib.import_module(which+'80')
    src=sha(adapter.__file__)
    todo=[]
    for r in rows:
        mark=ROOT/which/key(r)/'record.json'
        if not mark.exists():todo.append(r);continue
        prev=read(mark)
        assert prev['source']==r['F'][1] and prev['adapter']==src and prev['script']==sha(__file__)
        assert (mark.parent/'field.ply').stat().st_size==prev['bytes']
    if not todo:return
    print('load',which,torch.cuda.get_device_name(),len(todo),flush=True)
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    model=adapter.load_model()
    print('loaded',which,flush=True)
    for r in todo:
        assert not unsafe(os.getpid()),'new GPU user'
        name=key(r); d=ROOT/which/name;d.mkdir(exist_ok=True,parents=True)
        torch.manual_seed(42);np.random.seed(42);random.seed(42);cv2.setRNGSeed(42)
        rgb,masks=images(r);args={'masks':masks} if 'masks' in inspect.signature(adapter.run).parameters else {}
        ply=d/'field.ply'
        start=time.monotonic()
        with torch.inference_mode():res=adapter.run(model,rgb,W.copy(),K.copy(),N.copy(),J.copy(),ply,**args)
        torch.cuda.synchronize()
        sec=time.monotonic()-start
        a=np.asarray(res.pop('alpha'));rgb=np.asarray(res.pop('rgb'))
        assert rgb.shape==(6,320,320,3) and a.shape==(6,320,320)
        assert np.isfinite(a).all() and np.isfinite(rgb).all() and ply.stat().st_size>512
        def grid(v):return np.rint(v.clip(0,1)*255).astype('uint8')
        rgb=grid(rgb); a=grid(a)
        for i,im in enumerate(rgb,1):Image.fromarray(im).save(d/f'N{i}.png')
        Image.fromarray(np.hstack(a)).save(d/'alpha.png')
        rec=dict(id=r['id'],seed=r['seed'],source=r['F'][1],mask=sha(inputs(r)[1]),model=which,
          angles=ANGLES,script=sha(__file__),adapter=src,ply=sha(ply),bytes=ply.stat().st_size,seconds=round(sec,4),
          render=[sha(d/f'N{i}.png') for i in range(1,7)],alpha=sha(d/'alpha.png'),
          peak_reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20),diagnostics=res)
        atomic(d/'record.json',rec)
        print('DONE',which,name,round(sec,2),res['count'],np.round((a>127).mean((1,2)),3),rec['peak_reserved_MiB'],flush=True)
    print('COMPLETE',which,len(rows),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 78)
