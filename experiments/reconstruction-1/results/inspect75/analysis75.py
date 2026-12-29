"""Analyse only fixed-F probe75 records. Run python3 -B inspect75/analysis75.py.

The primary statistic uses per-query conditional attention averaged over 5
layers and steps 11/15/19/23. All masses are percentages. Contrasts are
bad minus good in percentage points. Missing records or no co-visible
support give no estimate, never zero. Per-step/layer data are exploratory.

eye_pct and control_pct have all keys as denominator. *_in_ref_pct uses
only reference keys. near_in_covis_pct divides attention inside a Euclidean
1.5-token-radius window by the mass in the SAME co-visible query/view
pairs. near_in_other_pct instead uses all 5 other views on eligible queries.
The four-input comparison averages ratios by seed and view within each
status, then gives each input equal weight. profile75.csv separately
averages per-step, per-layer ratios and requires all four inputs.
"""
import csv
import numpy as np
from maps75 import P, ARCH, read, sha, split

MAIN = ('H05','H01','H14','H15')
EXTRA = ('X082','X162')
SEEDS = (42,123,2026)
MIDDLE = [11,15,19,23]
REG = read(P/'regions.json')
LAB = {(x['id'],x['view']): x for x in read(P/'labels.json')}
NAN = float('nan')

def save(name, rows):
    with (P/name).open('w',newline='',encoding='utf-8-sig') as f:
        if not rows: return
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:('' if not np.isfinite(v) else format(v,'.9g'))
                        if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    print(name,len(rows))

def rect(box):
    x,y,w,h=box
    assert 0<=x<x+w<=320 and 0<=y<y+h<=320
    e=np.arange(32)*10
    def overlap(a,length):
        return np.maximum(0,np.minimum(e+10,a+length)-np.maximum(e,a))/10
    z=np.outer(overlap(y,h),overlap(x,w))
    assert np.isclose(z.sum()*100,w*h)
    return z

def control(i,eye):
    # Fixed translation into an adjacent non-eye region, no attention input.
    x,y,w,h=eye
    if i=='H01': return [x,y+h,w,h]
    return [x+(w if i=='H19' else -w),y,w,h]

def reference(i,r):
    total=r.sum()
    eye=REG[i].get('ref')
    assert total>0
    if eye:
        ctrl=control(i,eye)
        a=(r*rect(eye)).sum()
        c=(r*rect(ctrl)).sum()
    else:
        ctrl=[];a=c=NAN
    return dict(eye_roi=str(eye or []),control_roi=str(ctrl),
                ref_pct=100*total,eye_pct=100*a,control_pct=100*c,
                eye_minus_control_pct=100*(a-c),eye_in_ref_pct=100*a/total,
                control_in_ref_pct=100*c/total,contrast_in_ref_pct=100*(a-c)/total)

def geometry(i,v,index,vis,metadata):
    # index is view-major. Keys have been rearranged by maps75.split.
    assert np.all(index//400==v-1)
    out={key:NAN for key in ('n_fg','n_ref_occ','n_covis_q','n_covis_pairs','n_ref_occ_covis_q',
                               'covis_pct','near_pct','near_in_covis_pct','far_in_covis_pct',
                               'uniform_near_pct','near_in_other_pct','occ_ref_near_in_covis_pct')}
    path=P/'geo'/f'{i}-20.npz'
    if not path.exists():return out
    m=read(P/'geo'/f'{i}.json')
    assert m['depth']==metadata['depth'] and m['reference']==metadata['reference']
    with np.load(path) as g:
        state=g['state'][index]
        fg=g['fg'][index]
        xy=g['xy'][index,:6]
    valid=(state[:,:6]==1)&fg[:,None]
    valid[:,v-1]=False
    q,k=np.nonzero(valid)
    hidden=(state[:,6]==-1)&fg if state.shape[1]==7 else np.zeros(len(fg),bool)
    eligible=valid.any(axis=1)
    out.update(n_fg=int(fg.sum()),n_ref_occ=int(hidden.sum()),
               n_covis_q=int(eligible.sum()),n_covis_pairs=len(q),
               n_ref_occ_covis_q=int((hidden&eligible).sum()))
    if not len(q):return out
    xy=xy[q,k]
    y,x=np.mgrid[:20,:20]
    inside=(x-xy[:,0,None,None])**2+(y-xy[:,1,None,None])**2<=1.5**2
    masses=vis[q,k]
    near=(masses*inside).sum((1,2))
    allkeys=masses.sum((1,2))
    other=vis[eligible][:,np.arange(6)!=v-1].sum()
    assert (allkeys>0).all() and other>0 and np.all(inside.sum((1,2))>0)
    frac=100*near.sum()/allkeys.sum()
    assert 0<=frac<=100
    out.update(covis_pct=100*allkeys.sum()/eligible.sum(),
               near_pct=100*near.sum()/eligible.sum(),
               near_in_covis_pct=frac, far_in_covis_pct=100-frac,
               uniform_near_pct=100*inside.mean(),
               near_in_other_pct=100*near.sum()/other)
    if hidden[q].any():
        out['occ_ref_near_in_covis_pct']=100*near[hidden[q]].sum()/allkeys[hidden[q]].sum()
    return out

def record(i,n,rows,layers):
    t=f'{i}-{n}'
    d=P/'records'/t
    if not (d/'result.json').exists():return
    m=read(d/'result.json')
    assert (m['id'],m['seed'],m['middle'],m['steps'],m['strength'])==(i,n,MIDDLE,36,.75)
    if m['maximum']:
        assert i not in MAIN and (d/'replay.png').exists()
    assert m['script']==sha(P/'probe75.py') and 'A6000' in m['device']
    assert set(m['sha'])=={f'v{v}.npz' for v in REG[i]['query']}
    if not all((d/f).exists() for f in m['sha']):return
    b=ARCH/'bases'/i
    assert m['rgb']==sha(ARCH/'runs'/t/'F.png') and m['depth']==sha(b/'raw.png') and m['reference']==sha(b/'reference.png')
    for f,h in m['sha'].items():
        assert sha(d/f)==h
        with np.load(d/f) as z:
            v=int(z['view']);roi=z['roi'].tolist();index=z['index']
            raw=z['raw'].astype('d');mid=z['mid'].astype('d');steps=z['steps']
        assert f==f'v{v}.npz' and roi==REG[i]['query'][str(v)]
        l,top,w,ht=roi
        y,x=np.mgrid[8:320:16,8:320:16]
        expect=np.flatnonzero((x>=l)&(x<l+w)&(y>=top)&(y<top+ht))+400*(v-1)
        assert np.array_equal(index,expect)
        assert mid.shape==(len(index),3424) and raw.shape==(9,5,3424)
        assert steps.tolist()==m['probe_steps']
        assert np.allclose(raw.sum(-1),1,atol=.001) and np.allclose(mid.sum(-1),1,atol=.001)
        raw/=raw.sum(-1,keepdims=True)
        mid/=mid.sum(-1,keepdims=True)
        assert np.abs(mid.mean(0)-raw[np.isin(steps,MIDDLE)].mean((0,1))).sum()<.001
        vis,r=split(mid)
        label=LAB.get((i,v))
        status='unlabelled'
        if label and label['roi']==roi:
            assert n in label['bad']+label['good']
            status='bad' if n in label['bad'] else 'good'
        elif label:status='different_roi'
        key=dict(id=i,seed=n,view=v,roi=str(roi),n_query=len(index),status=status)
        rows.append({**key,**reference(i,r.mean(0)),**geometry(i,v,index,vis,m)})
        if i in MAIN:
            _,ref=split(raw)
            for it,s in enumerate(steps):
                for j,name in enumerate(m['layer']):
                    layers.append({**key,'step':s,'layer':name,**reference(i,ref[it,j])})

def paired(rows):
    metrics=['ref_pct','eye_pct','control_pct','eye_minus_control_pct','eye_in_ref_pct',
             'control_in_ref_pct','contrast_in_ref_pct','near_pct','near_in_covis_pct',
             'far_in_covis_pct','near_in_other_pct','occ_ref_near_in_covis_pct']
    out=[]
    def emit(scope,i,nv,nb,ng,values):
        for k,(b,g) in values.items():
            out.append(dict(scope=scope,id=i,n_views=nv,n_bad_seeds=nb,n_good_seeds=ng,
                            metric=k,bad_pct=b,good_pct=g,bad_minus_good_pp=b-g))
    for scope,ids in [('eyes',MAIN),('eyes_without_H01_123',MAIN),('exploratory',EXTRA)]:
        vals={}
        for i in ids:
            labels=[r for (oid,v),r in LAB.items() if oid==i and r['bad'] and r['good']]
            rr=[r for r in rows if r['id']==i and r['status'] in ('bad','good')]
            if len(rr)!=3*len(labels) or not labels:continue
            if scope=='eyes_without_H01_123' and i=='H01':rr=[r for r in rr if r['seed']!=123]
            def means(s):
                sr=[r for r in rr if r['status']==s]
                nums=len(set(r['seed'] for r in sr))
                assert nums*len(labels)==len(sr)
                return nums,{k:np.mean([r[k] for r in sr]) for k in metrics}
            nb,b=means('bad');ng,g=means('good')
            vals[i]={k:(b[k],g[k]) for k in metrics if np.isfinite(b[k]+g[k])}
            emit(scope,i,len(labels),nb,ng,vals[i])
        if scope!='exploratory' and len(vals)==len(ids):
            joint={k:np.mean([vals[i][k] for i in ids],axis=0)
                   for k in metrics if all(k in vals[i] for i in ids)}
            emit(scope,'equal_object_mean',8,'','',joint)
    return out

def profile(layers):
    if len(layers)!=len(MAIN)*2*3*9*5:return []
    out=[]
    for by in ('step','layer'):
        for level in dict.fromkeys(x[by] for x in layers):
            group=[x for x in layers if x[by]==level and (by=='step' or x['step'] in MIDDLE)]
            for key in ('ref_pct','eye_pct','control_pct','eye_in_ref_pct','contrast_in_ref_pct'):
                bg=np.array([[np.mean([x[key] for x in group if x['id']==i and x['status']==s])
                              for s in ('bad','good')] for i in MAIN])
                d=bg[:,0]-bg[:,1]
                out.append(dict(by=by,level=level,metric=key,bad_pct=bg[:,0].mean(),
                                good_pct=bg[:,1].mean(),bad_minus_good_pp=d.mean(),
                                objects_positive=int((d>0).sum()),**dict(zip(MAIN,d))))
    return out

def main():
    rows=[];layers=[]
    for i in REG:
        for n in SEEDS:record(i,n,rows,layers)
    save('diagnostic75.csv',rows)
    save('per_layer75.csv',layers)
    save('profile75.csv',profile(layers))
    estimates=paired(rows)
    save('paired75.csv',estimates)
    print('Complete probes',len(set((r['id'],r['seed']) for r in rows)),'/',3*len(REG))
    for r in estimates:
        if r['scope']=='eyes_without_H01_123' and r['id'] not in ('H01','equal_object_mean'):continue
        if r['metric'] in ('eye_pct','eye_in_ref_pct','contrast_in_ref_pct','near_in_covis_pct'):
            print(r['scope'],r['id'],r['metric'],'bad %.5f good %.5f delta %+.5f pp' %
                  (r['bad_pct'],r['good_pct'],r['bad_minus_good_pp']))
if __name__=='__main__':main()
