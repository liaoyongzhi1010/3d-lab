from statistics import mean
from summary import rows,save
data=rows('interior.csv')
assert len(data)==1540
details=[]
for mode in ['camera','box']:
 for group in ['GSO','additional','synthetic','all']:
    block=[a for a in data if a['mode']==mode and a['group']!='YCB' and group in ('all',a['group'])]
    ids=sorted({a['id'] for a in block})
    denominator=sum(int(r['n']) for r in block if r['role']=='dispute')
    for arm in ['dispute','support','reject']:
        subset=[a for a in block if a['region']=='inside' and a['role']==arm]
        w=[]
        for i in ids:
            sub=[a for a in subset if a['id']==i]
            p=sum(int(a['true_object']) for a in sub)
            q=sum(int(a['n']) for a in sub)
            if q:w.append((p/q,p,q))
        q=sum(z[2] for z in w)
        macro=mean(z[0] for z in w)
        pooled=sum(z[1] for z in w)/q
        details.append(dict(mode=mode,group=group,subset=arm,n=q,images=len(w),coverage=q/denominator,macro=macro,pooled=pooled))
        if group in ['GSO','all']:print(mode,group,arm,len(w),*(round(100*x,2) for x in [q/denominator,macro,pooled]))
save('interior_groups.csv',details)
