"""Bundle the planned A/F evidence under this experiment for offline review."""
from pathlib import Path
import shutil,json
h=Path(__file__).resolve().parent
target=h/'archive'
def pick(relative):
    src=h.parent/relative
    to=target/relative
    to.parent.mkdir(parents=True,exist_ok=True)
    if not to.exists():shutil.copyfile(src,to)
    assert src.read_bytes()==to.read_bytes()
for x in ['inspect66/plan.json','inspect65/plan.json','inspect66/data/pairs.csv','inspect66/data/scores.csv','inspect64/raycheck.cpp']:
    pick(x)
for t in json.loads((h/'plan.json').read_text()):
    i=t['id']
    for f in ['input.png','reference.png','raw.png','GT.png','gt-mask.png','diagnosis.json']:
        pick('inspect65/bases/'+i+'/'+f)
    for n in t['seeds']:
        for arm in 'AF':
            root=next(Path(q)/'runs'/f'{i}-{n}' for q in ['inspect66','inspect65'] if (h.parent/q/'runs'/f'{i}-{n}'/(arm+'.json')).is_file())
            for f in (arm+'.png',arm+'.json','score_'+arm+'.json'):pick(root/f)
