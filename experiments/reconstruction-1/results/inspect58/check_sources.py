"""Match inferred and archived outputs to the images shown."""
from pathlib import Path
import hashlib,sys,json,csv
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return list(csv.DictReader(open(p,encoding="utf-8-sig")))
def read(p):return json.loads(p.read_text())
base=Path(sys.argv[1]);prev=Path(sys.argv[2])
h={(x['id'],x['arm']):x for x in rows('reference/hashes.csv')}
ids=[x['id'] for x in rows('delta.csv')]
assert len(ids)==26
for i in ids:
    f=h[i,'F'];d=prev/i
    for name,key in [('input','input'),('reference','reference'),('GT','gt'),('raw','depth')]:
        assert sha(base/i/(name+'.png'))==f[key],(i,name)
    for a in 'AF':
        assert h[i,a]['out']==sha(base/i/(a+'.png'))
        assert all(h[i,a][k]==f[k] for k in ['seed','input','reference','gt'])
    z=read(d/'D.json');u=read(d/'score_D.json')
    assert z['seed']==int(f['seed']) and z['rgb']==sha(d/'D.png')==u['sha']
    assert all(z[k]==f[k] for k in ['input','reference','depth']) and u['gt']==f['gt']
    for group in 'AFD':
        s=read(d/'score_D.json' if group=='D' else base/i/('score_'+group+'.json'))
        q=next(r for r in rows('cases.csv') if r['id']==i and r['arm']==group)
        for k in ['met3r','lpips','iou']:assert abs(s['avg'][k]-float(q[k]))<1e-6
print(len(ids),'x A,F,D,GT,input,reference,depth hash and metric checks OK')
