"""Characterize the generality check on input files distinct from the 14-case paired study."""
from summary import *
data=json.load(open('additional.json'))
origins={t['id']:t['original_asset'] for t in rows('additional_inputs.csv')}
test={sha(base/'data'/t['id']/'input.png') for t in rows('primary.csv')}
assert len(test)==14 and not (test&{r['input'] for r in data.values()})
tab=[];lines=[]
for i,x in data.items():
    row=dict(id=i,source=origins[i],seed=x['seed'])
    for a in 'AF':
        for m in ['met3r','lpips','iou','err1']:row[m+'_'+a]=mean(x[a][m])
    lines.append(row)
save('additional_pairs.csv',lines)
for grouped in (False,True):
    key='source' if grouped else 'id'
    ids=sorted(set(t[key] for t in lines))
    vals=lambda k,m,a:mean(t[m+'_'+a] for t in lines if t[key]==k)
    for m in ['met3r','lpips','iou','err1']:
        a=[vals(i,m,'A') for i in ids];b=[vals(i,m,'F') for i in ids]
        wins=sum((v-u)*(1 if m=='iou' else -1)>1.e-7 for u,v in zip(a,b))
        tab.append(dict(group=key,n=len(ids),metric=m,A=mean(a),F=mean(b),improved=wins))
        print(key,len(ids),m,round(mean(a),5),round(mean(b),5),wins)
save('additional_summary.csv',tab)
