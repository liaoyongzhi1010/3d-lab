"""Run from inspect59. No evaluation signal enters decide()."""
import csv,sys,hashlib,json,random
sys.dont_write_bytecode=True
from angle import decide
from statistics import mean
from pathlib import Path
d=Path('contrast')
def rd(p):return json.loads(p.read_text())
def table(p):return list(csv.DictReader(open(p)))
def output(name,z):
    with open(d/name,'w') as f:
        w=csv.DictWriter(f,list(z[0]),lineterminator='\n');w.writeheader();w.writerows(z)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ci(z):
    if not z:return (None,None)
    ran=random.Random(5903)
    x=sorted(sum(ran.choices(z,k=len(z)))/len(z) for _ in range(10000))
    return x[249],x[9749]
out=[]
keys=('met3r','lpips','iou')
def append(g,i,n,name,gaps,x):
    rule=decide(gaps)
    tag='K' if rule['active'] else 'F'
    z=dict(origin=g,id=i,seed=n,name=name,gap_counts=' '.join(map(str,gaps)),**rule,route=tag)
    for k in keys:
        for a in 'AFK':
            v=x.get(k+'_'+a)
            z[k+'_'+a]=float(v) if v is not None else ''
        z[k+'_R']=v=z[k+'_'+tag]
        for a in 'AF':z[k+'_R'+a]=v-z[k+'_'+a]
    for a in 'AF':z['both_'+a]=int(max(z[k+'_R'+a] for k in keys[:2])< -1e-7)
    z['dual']=z['both_A']*z['both_F']
    out.append(z)
for j,r in enumerate(table(d/'history.csv')):
    append('old26' if j<26 else 'old_extra',r['id'],int(r['seed']),r['name'],list(map(int,r['gap_counts'].split())),r)
for r in table('pairs.csv'):
    g,i,n=r['group'],r['id'],int(r['seed'])
    if g=='previous':continue
    b=Path('supplement' if g=='supplement' else '.')
    append(g,i,n,r['name'],rd(b/'runs'/f'{i}-{n}'/'mask.json')['gaps'],r)
names={r['id']:r['name'] for r in out}
for i in rd(d/'plan.json')['repeat'][0]['ids']:
    p=d/'runs'/(i+'-5903');src=Path('data')/i
    if not (p/'score_F.json').exists() and '--partial' in sys.argv:continue
    dec=rd(p/'route.json');mask=rd(p/'mask.json')
    assert dec['seed']==mask['seed']==5903 and dec['mask']==sha(p/'mask.json')
    assert dec['input']==sha(src/'input.png') and dec['A']==sha(p/'A.png')==mask['A'] and dec['depth']==sha(src/'raw.png')
    for k,v in decide(mask['gaps']).items():assert dec[k]==v
    x={}
    for a in ('AFK' if dec['active'] else 'AF'):
        t=rd(p/(a+'.json'));s=rd(p/('score_'+a+'.json'))
        assert t['id']==i and t['seed']==s['seed']==5903 and t['steps']==36 and t['device']=='NVIDIA RTX A6000'
        assert t['reference']==sha(src/'reference.png') and t['input']==dec['input'] and t['arm']==s['arm']==a
        assert t['rgb']==s['sha']==sha(p/(a+'.png')) and s['gt']==sha(src/'GT.png')
        assert [v['v'] for v in s['views']]==list(range(1,7))
        if a!='A':assert t['depth']==dec['depth']
        if a=='K':assert t['trace']==[13]*36 and t['strength']==mask['strength']
        for k in keys:
            assert abs(s['avg'][k]-mean(v[k] for v in s['views'])) < 1e-6
            x[k+'_'+a]=s['avg'][k]
    append('fresh',i,5903,names[i],mask['gaps'],x)
assert len(set((r['id'],r['seed']) for r in out))==len(out)
assert '--partial' in sys.argv or len(out)==72
output('routes.csv',out)
summ=[]
def report(label,rows):
    ids=sorted(set(r['id'] for r in rows))
    if not rows:return
    count=lambda k:sum(r[k] for r in rows)
    z=dict(group=label,objects=len(ids),pairs=len(rows),active=count('active'),both_F=count('both_F'),both_A=count('both_A'),dual=count('dual'))
    z['KbothF']=sum(max(r[m+'_K']-r[m+'_F'] for m in keys[:2])< -1e-7 for r in rows if r['met3r_K']!='') if label!='fresh' else ''
    z['Kdual']=sum(all(r[m+'_K']+1e-7<min(r[m+'_A'],r[m+'_F']) for m in keys[:2]) for r in rows if r['met3r_K']!='') if label!='fresh' else ''
    for k in keys:
        for a in ('AFR' if any(r[k+'_K']=='' for r in rows) else 'AFRK'):
            z[k+'_'+a]=mean(mean(r[k+'_'+a] for r in rows if r['id']==i) for i in ids)
        z.setdefault(k+'_K','')
        for method,base in ['RF','RA','KF','KA']:
            dk=k+'_'+method+base
            if label=='fresh' and method=='K':
                for suff in ('','_lo','_hi','_wins','_ties'):z[dk+suff]=''
                continue
            def diff(r):return r[k+'_'+method]-r[k+'_'+base]
            diffs=[diff(r) for r in rows]
            vals=[mean(diff(r) for r in rows if r['id']==i) for i in ids]
            z[dk]=mean(vals)
            z[dk+'_lo'],z[dk+'_hi']=ci(vals)
            z[dk+'_wins']=sum(x*(-1 if k=='iou' else 1)<-1e-7 for x in diffs)
            z[dk+'_ties']=sum(abs(x)<=1e-7 for x in diffs)
    print(label,len(ids),len(rows),z['active'],z['both_F'],z['dual'],*[round(z[k+'_'+a],5) for k in keys[:2] for a in 'AFR'])
    summ.append(z)
for a in ('old26','screen','supplement','fresh'):
    report(a,[r for r in out if r['origin']==a])
report('all_first',[r for r in out if r['origin']=='old26' or r['seed']==42])
report('unseen_at_lock',[r for r in out if r['origin']=='supplement' and r['seed']!=42])
rep=rd(Path('plan.json'))['repeat'][0]['ids']
report('repeat',[r for r in out if r['id'] in rep and r['seed']!=5903])
report('anchors',[r for r in out if r['id'] in ('N10','N24') and r['seed']!=5903])
report('all_repeat',[r for r in out if r['origin']!='fresh' and (r['id'] in rep+['N10','N24'] or r['origin']=='supplement')])
output('summary.csv',summ)

# Full leave-one-input-out results. Two additional post hoc exclusions check dependence on lamp examples.
rep_rows=[r for r in out if r['origin']!='fresh' and (r['id'] in rep+['N10','N24'] or r['origin']=='supplement')]
ids=sorted(set(r['id'] for r in rep_rows))
sensitivity=[]
for drop in [[]]+[[i] for i in ids]+[['N10','N26']]:
    keep=[r for r in rep_rows if r['id'] not in drop]
    row={'excluded':'+'.join(drop) or 'none','inputs':len(ids)-len(drop),'pairs':len(keep)}
    for k in keys:
        for a in 'KR':
            row[k+'_'+a+'F']=mean(mean(r[k+'_'+a]-r[k+'_F'] for r in keep if r['id']==i) for i in ids if i not in drop)
    sensitivity.append(row)
output('leave_out.csv',sensitivity)
