"""Construct downstream job manifest only after both arms are ready."""
import json,hashlib
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
for i in range(1,7):
    name=f'Q{i:02d}'
    b=Path('bases')/name
    f=Path('runs')/(name+'-42')
    r=dict(id=name,seed=42,reference=sha(b/'reference.png'),depth=sha(b/'raw.png'))
    for a in 'AF':
        z=f/(a+'.png')
        j=json.loads(z.with_suffix('.json').read_text())
        assert j['id']==name and j['rgb']==sha(z) and j['steps']==36
        r[a]=[str(z),sha(z)]
    rows.append(r)
p=Path('plan.json')
if p.is_file():assert rows==json.loads(p.read_text())
else:p.write_text(json.dumps(rows,indent=1))
