"""Validate the pilot and calculate paired changes with equal object weights."""
from collections import defaultdict
import csv
import itertools
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / 'results/four-way'
ARMS = ['A','perview1','fused4','C','fused1','fused2','fused3','B']
CASES = list(itertools.product(range(4), (42,123,2026)))
NAMES = ['Room_Essentials_Mug_White_Yellow', 'TURBOPROP_AIRPLANE_WITH_PILOT',
         'Melissa_Doug_Cart_Turtle_Block', 'BEDROOM_CLASSIC']
HIGH = {'fscore','true_iou','covered','loo'}
METRICS = 'reject reject6 reject_rgb co_diff covered rgb_l1 loo true_iou cd fscore'.split()


def read(path):
    with (ROOT/path).open() as f:
        return list(csv.DictReader(f))


def calculate():
    rows=read('four-scores.csv')
    data={(int(r['object']),int(r['seed']),r['arm']):
          {k:float(v) for k,v in r.items() if k not in ('object','seed','arm')} for r in rows}
    assert len(data)==len(rows)==len(ARMS)*len(CASES)
    assert set(data)=={(*c,a) for c in CASES for a in ARMS}
    prev={(NAMES.index(r['object']),int(r['seed']),r['arm']):r
          for r in read('../pilot-v1/evaluation.csv') if r['object'] in NAMES}
    for c in CASES:
        for a in ('A','B','C'):
            for k,m in [('consistency','loo'),('iou','true_iou'),('cd','cd'),('fscore','fscore')]:
                assert abs(float(prev[c+(a,)][k])-data[c+(a,)][m])<1e-7
    tests=defaultdict(list)
    for r in read('audit.csv'):
        key=(int(r['object']),int(r['seed']) if r['seed']!='-' else 0,r['arm'])
        m='reject_rgb' if r['source']=='rgb12' else ('reject6' if r['pad']=='6' else 'reject')
        tests[key,m].append((int(r['view']),int(r['rejected'])/int(r['foreground'])))
    assert len(tests)==len(data)*3+4*2
    for (key,m),pairs in tests.items():
        assert sorted(v for v,_ in pairs)==list(range(1,7))
        if key[2]!='scan':
            data[key][m]=mean(x for _,x in pairs)
    print('scan',mean(x for (k,m),l in tests.items() if k[2]=='scan' and m=='reject' for _,x in l))
    for c in CASES:
        assert len({data[c+(a,)]['shared'] for a in ARMS})==1
    with (ROOT/'means.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['object','arm',*METRICS])
        for i in ('all',0,1,2,3):
            for a in ARMS:
                subset=[data[c+(a,)] for c in CASES if i=='all' or c[0]==i]
                w.writerow([i,a]+[f'{mean(r[m] for r in subset):.7f}' for m in METRICS])
    with (ROOT/'paired.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['object','seed','method','comparator']+['gain_'+m for m in METRICS])
        for method,a in itertools.product(ARMS[4:7]+['fused4'], ('A','perview1','B')):
            wins=defaultdict(int)
            for c in CASES:
                gain={m:(data[c+(method,)][m]-data[c+(a,)][m])*(1 if m in HIGH else -1)
                      for m in METRICS}
                w.writerow([*c,method,a]+[f'{gain[m]:.7f}' for m in METRICS])
                for m in METRICS:
                    wins[m]+=int(gain[m]>1.e-9)
                wins['joint']+=int(min(gain['reject'],gain['fscore'])>1.e-9)
            print(method,a,*(str(v) for v in wins.values()))
    print('cols',*METRICS,'joint')
    for r in read('means.csv')[:len(ARMS)]:
        print(r['arm'],*(f"{float(r[m]):.5f}" for m in METRICS))
    for m in ('overlap','mean_abs_change'):
        vals=[float(r[m]) for r in read('corrections.csv')]
        assert len(vals)==12
        print(m,mean(vals),min(vals),max(vals))


if __name__=='__main__':
    calculate()
