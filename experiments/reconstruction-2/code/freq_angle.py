"""Post-hoc paired difference between 9 matched scenes, avoiding a 9 vs 10 confound."""
import csv,sys,statistics as st
from pathlib import Path
base=Path(sys.argv[1])
def read(tag):
    with (base/('held_'+tag+'_scenes.csv')).open() as inp:
        return {(r['scene'],r['region'],r['group']):r for r in csv.DictReader(inp) if r['view']=='held'}
inner,outer=read('recheck'),read('outer')
assert outer.keys()<=inner.keys() and len(outer)==9*4*9
ids=sorted({k[0] for k in outer})
rows=[]
for region in ['new','visible','full','edge']:
    for g in sorted({k[2] for k in outer}):
        for met in ['psnr','ssim','lpips']:
            v=lambda data,method:[float(data[i,region,method][met]) for i in ids]
            i,o=v(inner,g),v(outer,g)
            row=dict(region=region,group=g,metric=met,n=len(o),inner=st.mean(i),outer=st.mean(o),difference=st.mean(o)-st.mean(i))
            for ref in ['A','B_60']:
                for label,dset,values in [('in',inner,i),('out',outer,o)]:
                    d=[x-y for x,y in zip(values,v(dset,ref))]
                    row[label+'_'+ref+'_delta']=st.mean(d)
                    row[label+'_'+ref+'_wins']=sum(x*(-1 if met=='lpips' else 1)>0 for x in d)
            rows.append(row)
with (base/'same_nine.csv').open('w',newline='') as out:
    w=csv.DictWriter(out,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for row in rows:
    if row['region']=='new' and row['group'] in ('A','B_60','KTarget_60','Detail_50','KHalf_60'):
        print(row['group'],row['metric'],round(row['inner'],5),round(row['outer'],5),row['out_A_wins'],row['out_B_60_wins'])
