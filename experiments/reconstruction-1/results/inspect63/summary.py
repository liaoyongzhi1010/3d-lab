"""Only A/F/J in the chapter. Pair all trials by identity, camera and seed."""
import csv,hashlib,json,random
from pathlib import Path
from statistics import mean
base=Path('../inspect61')
def rows(f):
    with open(f) as h:return list(csv.DictReader(h))
def save(f,q):
    with open(f,'w') as h:
        w=csv.DictWriter(h,fieldnames=q[0],lineterminator='\n');w.writeheader();w.writerows(q)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def ci(values):
    r=random.Random(6301)
    draws=sorted(sum(r.choices(values,k=len(values)))/len(values) for _ in range(10000))
    return draws[249],draws[9749]
def report():
    full=rows(base/'tables/pairs.csv');assert len(full)==42
    data=[]
    for r in full:
        for a in 'AFJ':
            p=base/'runs'/(r['id']+'-'+r['seed'])
            j=json.loads((p/('score_'+a+'.json')).read_text())
            assert sha(p/(a+'.png'))==j['rgb']
            q={k:r[k] for k in ['collection','id','seed']};q.update(arm=a,sha256=j['rgb'])
            q.update({k:float(r[k+'_'+a]) if r[k+'_'+a] else None for k in ['met3r','lpips','overlap','err1']})
            data.append(q)
    save('scores.csv',data)
    save('counts.csv',[r for r in rows(base/'tables/counts.csv') if r['arm'] in ['A','F','J','GT']])
    records=[]
    for g in ['GSO','YCB','real','synthetic']:
        sub=[r for r in data if r['collection']==g or g=='real' and r['collection']!='synthetic']
        table={(r['id'],r['seed'],r['arm']):r for r in sub}
        pairs=sorted(set((r['id'],r['seed']) for r in sub))
        print(g,len(pairs),'J=F',sum(table[i,s,'J']['sha256']==table[i,s,'F']['sha256'] for i,s in pairs))
        for metric in ['met3r','lpips','overlap','err1']:
            xy=[(i,s) for i,s in pairs if table[i,s,'J'][metric] is not None]
            if not xy:continue
            ids=sorted({i for i,s in xy})
            q=dict(group=g,objects=len(ids),pairs=len(xy),metric=metric)
            q.update({a:mean(table[i,s,a][metric] for i,s in xy) for a in 'AFJ'})
            for a,b in [('F','A'),('J','F'),('J','A')]:
                diff=lambda i,s,k:table[i,s,a][k]-table[i,s,b][k]
                changes=[diff(i,s,metric) for i,s in xy]
                keep=[(i,s) for i,s in xy if diff(i,s,metric)<-1e-7]
                joint=[(i,s) for i,s in xy if table[i,s,a]['lpips']!=None and all(diff(i,s,m)<-1e-7 for m in ('met3r','lpips'))]
                lo,hi=ci([mean(diff(i,s,metric) for u,s in xy if u==i) for i in ids])
                records.append(dict(**q,compare=a+'-'+b,delta=mean(changes),lo=lo,hi=hi,lower=len(keep),same=sum(abs(x)<=1e-7 for x in changes),higher=sum(x>1e-7 for x in changes),both_lower=len(joint) if metric=='lpips' else '',stable_both=sum(sum(j==i for j,_ in joint)==3 for i in ids) if metric=='lpips' else ''))
    save('historical.csv',records)
    save('ablation.csv',[{k:v for k,v in r.items() if k!='J'} for r in records if r['compare']=='F-A'])
    save('primary.csv',[x for x in data if x['arm'] in 'AF'])
    save('primary_views.csv',[x for x in rows(base/'tables/views.csv') if x['arm'] in 'AF'])
    save('primary_counts.csv',[x for x in rows(base/'tables/counts.csv') if x['arm'] in ['A','F','GT']])
    slots=rows('slots.csv')
    assert len(slots)==1080
    local=[]
    for mode in ['camera','box']:
        for cat in ['GSO','synthetic']:
            ids=sorted(set(r['id'] for r in data if r['collection']==cat))
            for i in ids:
                q=dict(mode=mode,group=cat,id=i)
                for a in 'AFJ':
                    sub=[r for r in slots if r['mode']==mode and r['id']==i and r['arm']==a]
                    assert len(sub)==18
                    t=lambda x:sum(int(r[x]) for r in sub)
                    q.update(inside=t('inside')//3,rim=t('rim')//3)
                    q['fill_'+a]=t('filled')/t('inside')
                    q['loss_'+a]=t('missing')/t('rim')
                local.append(q)
            b=local[-len(ids):]
            print(mode,cat,*(round(mean(r[k+'_'+a] for r in b)*100,2) for a in 'AFJ' for k in ['fill','loss']),sum(r['fill_J']<r['fill_F'] and r['loss_J']<=r['loss_F'] for r in b))
    save('openings.csv',local)
if __name__=='__main__':report()
