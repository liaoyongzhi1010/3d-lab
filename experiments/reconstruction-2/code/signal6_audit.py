"""Audit paired scene metrics, rendering coverage and topology counts without model imports."""
import csv,sys,math
from pathlib import Path
from statistics import mean
root=Path(sys.argv[1])
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (root/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
def collect(s):
    return [r for stage in ('pilot','fixed','grow','rim','detail','long','factor') if (root/stage/s).exists()
            for r in read(root/stage/s)]
stats=collect('timing.csv')
events=collect('events.csv')
allrows=collect('scores.csv')
groups=list(dict.fromkeys(x['group'] for x in allrows))
methods=['psnr','ssim','lpips','f1']
ns=['13','30','38']
scenes={(r['n'],r['scene']) for r in allrows}
assert len(scenes)==3
for k in stats:
    n,g=k['n'],k['group']
    assert int(k['seed'])==123 and int(k['original'])==491520
    assert int(k['steps'])==(360 if 'Long' in g else 120)
    es=[e for e in events if (e['n'],e['group'])==(n,g)]
    assert len(es)==(2 if 'Grow' in g else 0)
    count=int(k['initial'])
    for event in es:
        assert count==int(event['before'])
        count+=int(event['cloned'])+int(event['split'])-int(event['pruned'])
        assert count==int(event['after'])
    assert count==int(k['final'])
assert len(stats)==(len(groups)-3)*3
data={(r['group'],r['n'],r['view'],r['region']):r for r in allrows}
assert len(data)==len(allrows)
for g in groups:
    for n in ns:
        for v in ['end20','held18']:
            for part in [('seen','not_seen'),('risk','reliable','unseen')]:
                rr=[data[g,n,v,x] for x in part]
                assert sum(int(t['pixels']) for t in rr)==163840
                mse=sum(int(t['pixels'])*10**(-float(t['psnr'])/10) for t in rr)/163840
                assert abs(-10*math.log10(mse)-float(data[g,n,v,'full']['psnr']))<1e-6
means=[];paired=[]
for r in collect('means.csv'):
    g,v,a=r['group'],r['view'],r['region']
    cur=[data[g,n,v,a] for n in ns]
    assert all(abs(mean(float(t[key]) for t in cur)-float(r[key]))<1e-6 for key in methods)
    means.append(r)
    refs=['W','Equal' if 'Long' not in g else 'Equal_Long']
    if 'Grow' in g:refs.append(g.replace('_Grow',''))
    for base in dict.fromkeys(refs):
        if base==g or base not in groups:continue
        rec=dict(group=g,baseline=base,view=v,region=a)
        for key in methods:
            diff=[float(t[key])-float(data[base,t['n'],v,a][key]) for t in cur]
            rec[key+'_delta']=round(mean(diff),7)
            rec[key+'_wins']=sum(d<0 if key=='lpips' else d>0 for d in diff)
        paired.append(rec)
assert len(means)*3==len(allrows)
for s,rows in [('means',means),('scores',allrows),('timing',stats),('events',events),('paired',paired)]:
    write(s+'.csv',rows)
print(len(groups),'groups,',len(stats),'fits,',len(events),'density events,',len(allrows),'rows; passed')
