"""Summarize the preselected few cases. No image or condition chosen by score."""
from pathlib import Path
import csv
from statistics import mean
import math

BASE=Path(__file__).resolve().parents[1]/'results/parts-v2'
NAMES='平衡仙人掌 木制小狗 几何插柱板 捞网玩具 小鸡车 海岸救援艇 兔子车 粉笔盒 木偶家庭 玩具马'.split()
ARMS=['A','repairG','keepRays','jointRays']
LABELS=['无引导','全局引导','输入保留','相邻支持']
METRICS='visible_recall precision recall co_diff covered loo iou cd fscore rgb_rate mask_rate'.split()
GROUPS={
    'new6':[(i,42) for i in range(6)],
    'repeat2':[(i,s) for i in [0,1] for s in (123,2026)],
    'previous4':[(i,s) for i in range(6,10) for s in (42,123,2026)]
}


def main():
    rows=[]
    for name,n in [('scores.csv',66),('joint.csv',11)]:
        with (BASE/name).open() as f:
            subset=list(csv.DictReader(f))
        assert len(subset)==n
        rows.extend(subset)
    d={(int(r['case']),int(r['seed']),r['arm']):{k:float(r[k]) for k in METRICS} for r in rows}
    keys={(*c,a) for g in GROUPS.values() for c in g for a in ARMS[:3]}
    keys.update((*c,'jointRays') for c in GROUPS['new6']+GROUPS['repeat2']+[(9,2026)])
    assert len(d)==77 and set(d)==keys
    assert all(0<=v<=1 and math.isfinite(v) for row in d.values() for v in row.values())
    with (BASE/'summary.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['cohort','arm','n',*METRICS,'F_wins_vs_A','co_diff_wins_vs_A','lower_diff_higher_F_vs_A',
                    'lower_diff_higher_F_and_visible_recall_vs_A'])
        for name,g in GROUPS.items():
            for a in ARMS if name!='previous4' else ARMS[:3]:
                p=[(d[(i,s,'A')],d[(i,s,a)]) for i,s in g]
                vals=[f'{mean(y[k] for x,y in p):.7f}' for k in METRICS]
                good=[(y['fscore']>x['fscore'],y['co_diff']<x['co_diff'],y['visible_recall']>x['visible_recall']) for x,y in p]
                counts=[sum(f for f,c,v in good),sum(c for f,c,v in good),
                        sum(f and c for f,c,v in good),sum(f and c and v for f,c,v in good)]
                w.writerow([name,a,len(g),*vals,*(counts if a!='A' else ['']*4)])
    with (BASE/'cases.csv').open('w',encoding='utf-8-sig') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['物体','种子','条件','可见表面前景召回率','前景精确率','前景召回率','共见前景分歧率','共见覆盖率',
                    '留一轮廓IoU','扫描参考IoU','CD','F@0.02','无支持率（灰底）','无支持率（分割）'])
        for (i,s,a) in sorted(d,key=lambda x:(x[0],x[1],ARMS.index(x[2]))):
            w.writerow([NAMES[i],s,LABELS[ARMS.index(a)],*[f'{d[(i,s,a)][k]:.7f}' for k in METRICS]])


if __name__=='__main__':
    main()
