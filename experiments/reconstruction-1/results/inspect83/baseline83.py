"""Stage the previously verified no-depth RGBs/masks for the same GeoLRM pipeline."""
from pathlib import Path
import json,hashlib,shutil
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def prepare():
    todo=[]
    for row in read(Path('../inspect77/plan.json')):
        k=row['id']+'-'+str(row['seed']);tag=k+'-A'
        rgb=Path('..')/row['A'][0]
        m=read(rgb.with_suffix('.json'))
        assert not m.get('depth') and m['rgb']==sha(rgb)==row['A'][1] and m['reference']==row['reference']
        d=Path('runs')/tag;g=Path('geo')/tag
        d.mkdir(parents=True,exist_ok=True);g.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(rgb,d/'rgb.png')
        p=Path('../inspect77/fields')/k
        for name in ['input.json','masks.png']:shutil.copyfile(p/('A-'+name),g/('input-'+name))
        a=read(g/'input-input.json')
        assert a['source']==sha(rgb) and a['mask']==sha(g/'input-masks.png')
        meta=dict(id=row['id'],seed=row['seed'],arm='A',steps=36,reference=m['reference'],rgb=sha(rgb),
            depth=row['depth'],used_depth=False,note="depth only identifies the paired F record. A received no depth input.")
        (d/'meta.json').write_text(json.dumps(meta,indent=1));todo.append(tag)
    assert len(todo)==78
    Path('abaseline83.txt').write_text(' '.join(todo))
if __name__=='__main__':prepare()
