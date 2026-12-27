"""Run only for packaging, from inspect59. Input is a checkout of inspect58."""
from pathlib import Path
import csv,json
old=Path('../inspect58')
with open('contrast/history.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    keys=[k+'_'+a for k in ['met3r','lpips','iou'] for a in 'AFK']
    w.writerow(['id','seed','name','gap_counts',*keys])
    for r in csv.DictReader(open(old/'delta.csv')):
        i=r['id'];g=json.loads((old/'confirm'/i/'prep.json').read_text())['gaps']
        w.writerow([i,r['seed'],r['object'],' '.join(map(str,g)),*[r[k] for k in keys]])
    for r in csv.DictReader(open('../inspect59/pairs.csv')):
        if r['group']!='previous' or r['seed']=='42':continue
        i,n=r['id'],r['seed'];d=old/'repeatK'/(i+'-'+n)
        g=json.loads((d/'mask.json').read_text())['gaps']
        w.writerow([i,n,r['name'],' '.join(map(str,g)),*[r[k] for k in keys]])
