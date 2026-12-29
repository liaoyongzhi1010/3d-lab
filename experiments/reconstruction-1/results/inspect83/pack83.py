"""Bundle the verified masks and link images for the offline replica, independent of GeoLRM weights."""
from assess83 import *
import shutil
v=root/'replay-inputs'
(v/'inspect77').mkdir(parents=True,exist_ok=True)
shutil.copyfile(base/'plan.json',v/'inspect77/plan.json')
for r in read(base/'plan.json'):
    k=r['id']+'-'+str(r['seed'])
    d=v/'inspect77/fields'/k;d.mkdir(parents=True,exist_ok=True)
    for a in 'AF':
        for f in ('-masks.png','-input.json'):shutil.copyfile(base/'fields'/k/(a+f),d/(a+f))
        p=v/'inspect69/archive'/r[a][0]
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():p.symlink_to(os.path.relpath(root/'compare'/k/(a+'.png'),p.parent))
        assert sha(p)==r[a][1]
