"""Post-hoc diagnostics only. All nine scenes remain in original tables."""
import csv,sys,statistics as st,json
from pathlib import Path
base=Path(sys.argv[1])
with (base/'held_outer_scenes.csv').open() as fp:
    full=[r for r in csv.DictReader(fp) if r['view']=='held']
ids=sorted(set(r['scene'] for r in full))
transition='674dabef8f53b566'
assert len(ids)==9 and transition in ids
rows=[]
for key in ids:
    for reg in ['new','full','visible','edge']:
        for g in sorted(set(r['group'] for r in full)):
            rs=[r for r in full if r['scene']!=key and r['group']==g and r['region']==reg]
            assert len(rs)==8
            row=dict(omitted=key,transition=int(key==transition),region=reg,group=g)
            row.update({m:round(st.mean(float(r[m]) for r in rs),7) for m in ('psnr','ssim','lpips')})
            rows.append(row)
            if row['transition'] and reg=='new':print(g,row['psnr'],row['ssim'],row['lpips'])
with (base/'outer_leave_one_out.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
