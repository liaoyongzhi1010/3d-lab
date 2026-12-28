import csv
from statistics import mean
from summary import rows,save
data=rows('visibility.csv')
assert len(data)==4620
ids=sorted(set(r['id'] for r in data))
assert len(ids)==49
out=[];groups=[]
for mode in ['camera','box']:
    for i in ids:
        line=[r for r in data if r['mode']==mode and r['id']==i]
        g=line[0]['group']
        if g=='YCB':continue
        a=dict(mode=mode,id=i,group=g)
        for role in ['dispute','support','reject','unknown','occluded_only']:
            sub=[t for t in line if t['role']==role]
            a[role]=sum(int(t['n']) for t in sub)
            a[role+'_gt']=sum(int(t['true_object']) for t in sub)
        assert a['support']+a['reject']+a['unknown']==a['dispute']
        a.update(base_rate=a['dispute_gt']/max(1,a['dispute']),supported_rate=a['support_gt']/a['support'] if a['support'] else None,rejected_rate=a['reject_gt']/a['reject'] if a['reject'] else None)
        out.append(a)
    for g in ['GSO','synthetic','additional','all']:
        block=[r for r in out if r['mode']==mode and (g=='all' or r['group']==g)]
        denom=sum(t['dispute'] for t in block)
        print(mode,g,len(block))
        for key in ['dispute','support','reject','unknown','occluded_only']:
            v=[r for r in block if r[key]]
            n=sum(t[key] for t in v)
            ok=sum(t[key+'_gt'] for t in v)
            macro=mean(t[key+'_gt']/t[key] for t in v)
            up=sum(t[key+'_gt']/t[key]>t['base_rate'] for t in v)
            groups.append(dict(mode=mode,group=g,subset=key,images=len(v),n=n,coverage=n/denom,pooled=ok/n,macro=macro,above=up))
            if key in ['support','reject','dispute']:print(key,len(v),round(n/denom*100,1),round(ok/n*100,1),round(macro*100,1),up)
save('evidence.csv',out);save('evidence_groups.csv',groups)
for r in out:
    if r['mode']=='camera' and r['id'] in ['T10','X215','X082','X106','X230','N24','X216','G09','H14','H19','N18','X210','X124','g07']:
        print(r['id'],r['dispute'],r['support'],r['reject'],*(round(100*(r[k] or 0),1) for k in ['base_rate','supported_rate','rejected_rate']))
