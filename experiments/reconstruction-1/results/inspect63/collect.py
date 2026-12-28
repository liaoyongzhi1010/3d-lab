from pathlib import Path
from summary import rows,save,sha
import csv,json
vals=[]
for f in sorted(Path('fields').glob('*/*-field.json')):
    r=json.loads(f.read_text())
    assert r['render']==sha(f.with_suffix('.png'))
    assert r['source']==json.loads((f.parent/(r['arm']+'-input.json')).read_text())['source']
    if r['arm'] not in ('A','F'):continue
    vals.append(dict(id_seed=f.parent.name,arm=r['arm'],splats=r['splats'],mean_registration_error_deg=r['poses_mean_error_deg'],scale=r['scale'],input_sha=r['source'],render_sha=r['render'],ply_sha=r['ply']))
save('gaussians.csv',vals)
assert len(vals)==12
