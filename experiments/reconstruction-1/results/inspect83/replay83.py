"""Repeat the four local correction variants on the archived inputs in a temporary workspace."""
from pathlib import Path
import tempfile,numpy as np,json,hashlib,sys,os,contextlib,io
from PIL import Image
import surface83 as s
import veto83 as c
def replay():
    here=Path(__file__).resolve().parent
    vault=here/'replay-inputs' if (here/'replay-inputs').is_dir() else here.parent
    plan=json.loads((vault/'inspect77/plan.json').read_text())
    selected=set(sys.argv[1:])
    keys={r['id']+'-'+str(r['seed']) for r in plan}
    assert not selected-keys,selected-keys
    archive=vault/'inspect69/archive'
    if not (archive/'inspect65/runs/H05-123/F.png').exists():archive=vault
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);local=tmp/'inspect83';local.mkdir()
        (local/'geometry').symlink_to(here/'geometry',target_is_directory=True)
        (tmp/'inspect77').symlink_to(vault/'inspect77',target_is_directory=True)
        s.ROOT=local;c.root=local;c.archive=archive
        tot=0
        for row in plan:
            k=row['id']+'-'+str(row['seed'])
            if selected and k not in selected:continue
            with contextlib.redirect_stdout(io.StringIO()):
                s.process(dict(row,F=[str(archive/row['F'][0]),row['F'][1]]),'SHM')
                c.vote(row)
            for a in 'SHMC':
                tag=k+'-'+a
                for f in ('rgb.png','change.png'):
                    x=np.asarray(Image.open(local/'runs'/tag/f));y=np.asarray(Image.open(here/'runs'/tag/f))
                    if not np.array_equal(x,y):raise ValueError((tag,f,np.count_nonzero(x!=y)))
                tot+=1
        print('Exact RGB and mask matches',tot,'of',len(selected or keys)*4)
if __name__=='__main__':replay()
