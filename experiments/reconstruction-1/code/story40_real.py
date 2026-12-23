"""Paired evaluation of all 18 archived YCB inputs, no GT or ranks from the test images."""
import csv,time,json
from real37_eval import D,one,sha
here=D.parent/'story40'
objects='arch brick chain clamp drill hammer handle lock mug peg plane pot rotor shears spatula spray wing wrench'.split()
rows=[];views=[]
for seed in (42,123):
    for obj in objects:
        d=D/obj
        for arm in 'AB':
            p=d/(arm+str(seed)+'.png')
            for _ in range(180):
                if p.with_suffix('.json').exists():break
                time.sleep(3)
            m=json.loads(p.with_suffix('.json').read_text())
            assert m['seed']==seed and m['case']==obj and m['steps']==36 and m['arm']==arm
            if arm=='B':assert m['scale']==.5 and m['depth']==sha(d/'raw.png')
            v,s=one(p)
            rows.append(dict(**v,input_sha=m['reference'],depth_sha=m['depth'] or ''))
            views.extend(s)
assert len(rows)==72 and len(views)==432
for name,t in [('ycb',rows),('ycb_views',views)]:
    with open(here/(name+'.csv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=list(t[0]),lineterminator='\n')
        w.writeheader();w.writerows(t)
