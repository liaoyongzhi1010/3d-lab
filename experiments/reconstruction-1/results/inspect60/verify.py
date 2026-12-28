"""Verify original grids, metadata, annotations, and numeric tables offline."""
from source import read, sha, Path, csv
from collections import defaultdict
def rows(name):
    with open(name) as f:return list(csv.DictReader(f))
index={(r['id'],r['seed']):r for r in rows('audit.csv')}
assert len(index)==72 and len(set(k[0] for k in index))==42
points=defaultdict(list)
for r in rows('counts.csv'):
    assert int(r['count'])==len(r['xy'].split())
    points[r['id'],r['arm'],r['view']].append(int(r['count']))
assert len(points)==24
expect={'X106':[6,7,6,7,6,6,6,6],'X082':[5,4,6,7,6,6,6,6],'N24':[4,5,5,5,5,5,5,5]}
def plate(name):
    for file in ('figures/'+name+'.png','paper/'+name+'.svg','paper/'+name+'@2x.png'):
        assert Path(file).stat().st_size>10000
for obj in [*expect,'H05']:
    root=Path('raw')/obj
    ref=index[obj,'42']
    for tag in ['input','A','F','K','GT','raw','reference']:
        assert sha(root/(tag+'.png'))==ref[tag]
    for a in 'AFK':
        j=read(root/(a+'.json'))
        assert j['rgb']==ref[a] and j['arm']==a and j['seed']==42 and j['steps']==36
        assert j['reference']==ref['reference']
        if a!='A':assert j['depth']==ref['raw'] and j['device']=='NVIDIA RTX A6000'
    assert sha(root/'prep.json')==j['prep'] and read(root/'prep.json')['A']==ref['A']
    plate(obj)
    if obj not in expect:continue
    plate(obj+'-detail')
    for i,a in enumerate(['A','F','K','GT']):
        for j,v in enumerate(['2','5']):
            seq=points[obj,a,v]
            assert len(seq)==3 and seq[1]==expect[obj][2*i+j]
            if (obj,a,v)!=('X082','F','2'):assert len(set(seq))==1
            else:assert seq==[5,6,6]
assert len(rows('metrics.csv'))==12
print('OK: 72 unique input/seed pairs, 4 archived comparisons, 24 primary counts, 48 checks, 7 figures in 3 formats.')
