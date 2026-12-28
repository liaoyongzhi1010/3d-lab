"""Audit supplementary color adjustment and separate 09 transition sensitivity."""
import csv,sys,json,hashlib
from pathlib import Path
from statistics import mean
from collections import defaultdict
base=Path(sys.argv[1])
def load(n):
    with (base/(n+'.csv')).open() as h:return list(csv.DictReader(h))
cfg=json.loads((base/'tone_lock.json').read_text())
assert cfg['sha']==hashlib.sha256(Path(__file__).with_name('width_tone.py').read_bytes()).hexdigest()
assert cfg['primary']=='Mix' and cfg['beta']==.25
fields=['psnr','ssim','lpips']
for t in ['tone_dev','tone_test']:
    source=load(t+'_views')
    groups=defaultdict(list)
    for row in source:groups[row['view'],row['region'],row['group'],row['scene']].append(row)
    for r in load(t+'_macro'):
        gs=[v for k,v in groups.items() if k[:3]==(r['view'],r['region'],r['group'])]
        assert len(gs)==int(r['scenes']) and sum(map(len,gs))==int(r['views'])
        for m in fields:
            assert abs(mean(round(mean(float(z[m]) for z in v),7) for v in gs)-float(r[m]))<1.1e-7
    print(t,len(source),'rows verified')
out=[]
for t in ['test','tone_test']:
    sq=[r for r in load(t+'_scenes') if r['view']=='outer' and r['region']=='unseen']
    for omit in sorted({r['scene'] for r in sq}):
        for g in sorted({r['group'] for r in sq}):
            data=[r for r in sq if r['group']==g and r['scene']!=omit]
            assert len(data)==8
            out.append(dict(experiment=t,omitted=omit,transition=int(omit=='674dabef8f53b566'),group=g,
                            **{m:round(mean(float(r[m]) for r in data),7) for m in fields}))
with (base/'width_sensitivity.csv').open('w') as fp:
    w=csv.DictWriter(fp,fieldnames=list(out[0]),lineterminator='\n')
    w.writeheader();w.writerows(out)
print('All nine one-scene omissions included')
