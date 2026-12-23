"""Summarize the paired case series without treating the screen as a new test."""
import csv
from itertools import product
from statistics import mean
from pathlib import Path
from math import isfinite

HERE=Path(__file__).resolve().parents[1]/'results/repair-v1'
ARMS=['A','repairG','repairL']
METRICS='loo co_diff covered iou cd fscore reject_rate alpha_rate outside'.split()
CASES=['兔子车','粉笔盒','木偶家庭','玩具马']


def main():
    with (HERE/'scores.csv').open() as f:
        raw=list(csv.DictReader(f))
    with (HERE/'screen.csv').open() as f:
        screen=list(csv.DictReader(f))
    selection=(HERE/'selection.txt').read_text().splitlines()
    assert len(screen)==46 and len({r['object'] for r in screen})==46
    assert selection==[r['split']+'/'+r['object'] for r in screen[:4]]
    data={(int(r['case']),int(r['seed']),r['arm']):
          {m:float(r[m]) for m in METRICS+['scan','screen_component','reject','alpha']} for r in raw}
    assert len(data)==len(raw)==36
    assert set(data)==set(product(range(4),[42,123,2026],ARMS))
    assert all(all(map(isfinite,r.values())) and r['scan']==0 for r in data.values())
    for i in range(4):
        assert data[i,42,'A']['screen_component']==int(screen[i]['pixels'])
    with (HERE/'summary.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['group','arm','n',*METRICS,'f_wins','joint_wins'])
        for label,seeds in [('screen',[42]),('repeat',[123,2026]),('all',[42,123,2026])]:
            for arm in ARMS:
                pairs=[(data[i,s,'A'],data[i,s,arm]) for i,s in product(range(4),seeds)]
                f_wins=sum(y['fscore']>x['fscore'] for x,y in pairs)
                joint=sum(y['fscore']>x['fscore'] and y['reject_rate']<x['reject_rate']
                          and y['alpha_rate']<x['alpha_rate'] for x,y in pairs)
                avg=[f'{mean(y[m] for x,y in pairs):.8f}' for m in METRICS]
                w.writerow([label,arm,len(pairs),*avg,*([f_wins,joint] if arm!='A' else ['',''])])
    with (HERE/'cases.csv').open('w',encoding='utf-8-sig') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['物体','种子','用途','最大冲突区像素数（基线筛查）']+
                   [m+' · '+a for m in ['留一轮廓IoU','共见前景分歧率','网格F@0.02','灰底分割无支持率','前景掩膜无支持率']
                    for a in ['无引导','全局','局部']])
        for i,s in product(range(4),[42,123,2026]):
            w.writerow([CASES[i],s,'选样' if s==42 else '复测',int(data[i,s,'A']['screen_component'])]+
                [f'{data[i,s,a][m]:.7f}' for m in ['loo','co_diff','fscore','reject_rate','alpha_rate'] for a in ARMS])


if __name__=='__main__':
    main()
