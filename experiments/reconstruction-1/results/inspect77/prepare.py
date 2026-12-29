"""Materialise U2Net masks on CPU only, keeping the old experiment read-only."""
from pathlib import Path
import hashlib, json, os, shutil
from PIL import Image
import numpy as np

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def jobs():
    plan=read(Path('plan.json'))
    assert len(plan)==78 and len({(r['id'],r['seed']) for r in plan})==78
    for row in plan:
        tag=f"{row['id']}-{row['seed']}"
        base=Path('../inspect65/bases')/row['id']
        assert sha(base/'raw.png')==row['depth'] and sha(base/'reference.png')==row['reference']
        for a in 'AF':
            f=Path('..')/row[a][0]
            meta=read(f.with_suffix('.json'))
            assert f.parent.name==tag and f.stem==a and meta['seed']==row['seed']
            assert meta['arm']==a and sha(f)==row[a][1]==meta['rgb'],(a,tag)
            assert meta['reference']==row['reference'] and meta['steps']==36
            assert meta['depth']==row['depth'] if a=='F' else not meta.get('depth')
            yield tag,a,f,Path('fields')/tag

def valid(job):
    tag,a,f,d=job
    out=d/(a+'-input.json')
    if out.is_file():
        assert read(out)=={'source':sha(f),'mask':sha(d/(a+'-masks.png'))}
        return True
    return False

def preflight():
    todo=[]
    for tag,a,f,d in list(jobs()):
        d.mkdir(parents=True,exist_ok=True)
        old=Path('../inspect63/fields')/tag
        if valid((tag,a,f,d)):continue
        if (old/(a+'-field.json')).exists():
            r=read(old/(a+'-field.json'))
            assert r['source']==sha(f) and r['ply']==sha(old/(a+'.ply'))
            assert r['render']==sha(old/(a+'-field.png')) and valid((tag,a,f,old))
            for suffix in ['-masks.png','-field.png','-alpha.png','-poses.npz','.ply','-input.json','-field.json']:
                shutil.copyfile(old/(a+suffix),d/(a+suffix))
            print('REUSED',tag,a)
        else:todo.append((tag,a,f,d))
    print('NEED_MASKS',len(todo))
    return todo

def segment(job):
    import rembg
    tag,a,f,d=job
    if not hasattr(segment,'session'):
        segment.session=rembg.new_session('u2net',providers=['CPUExecutionProvider'])
    img=Image.open(f).convert('RGB')
    assert img.size==(640,960)
    tiles=[]
    for i in range(6):
        x,y=i%2*320,i//2*320
        rgba=rembg.remove(img.crop((x,y,x+320,y+320)),session=segment.session)
        tiles.append(np.asarray(rgba.getchannel('A')))
    m=d/(a+'-masks.png')
    Image.fromarray(np.hstack(tiles)).save(m)
    output=d/(a+'-input.json')
    tmp=output.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(source=sha(f),mask=sha(m))))
    tmp.replace(output)
    return (tag,a)

if __name__=='__main__':
    from multiprocessing import get_context
    todo=preflight()
    if todo:
        with get_context('spawn').Pool(int(os.environ.get('MASK_WORKERS','3'))) as pool:
            for tag,a in pool.imap_unordered(segment,todo):
                print('MASK',tag,a,flush=True)
    assert all(valid(t) for t in jobs())
    print('ALL_MASKS_READY')
