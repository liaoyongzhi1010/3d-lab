"""Evaluation only. Z is in camera coordinates. Missing prediction is accounted via coverage only."""
import os,sys,json,csv,hashlib,shutil
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from PIL import Image
from pipeline import cameras
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def divide(a,b):return float(a)/b if b else None
def mean(values):
    v=[float(x) for x in values if x is not None]
    return float(np.mean(v)) if v else None
def auc(x,y):
    n=int(y.sum());m=len(y)-n
    return divide(rankdata(x)[y].sum()-n*(n+1)*.5,n*m)
def save(p,rows):
    with open(p,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def gen_target(i,d):
    a=Path(os.environ['PRE'])/i
    h=read(a/'source.json')
    f=a/'truth.npz'
    if not f.exists():f=Path(os.environ['PREV'])/i/'truth.npz'
    if not f.exists() and h['split']=='visible31':f=Path('../depth35')/('W'+h['object'])/'gt.npz'
    if not f.exists():f=Path(os.environ['LAB'])/'datasets/pilot-v1'/h['split']/h['object']/'gt.npz'
    with np.load(f) as z:
        if 'view' in z:
            assert np.allclose(z['view'],cameras()[0]) and np.allclose(z['K'],cameras()[1])
        gt=np.ascontiguousarray(np.where(z['mask'],z['depth'],0),dtype='<f4')
    m=np.asarray(Image.open(a/'gt-mask.png').convert('L')).reshape(3,320,2,320).transpose(0,2,1,3).reshape(6,320,320)>0
    assert np.array_equal(m,gt>0),i
    shutil.copyfile(a/'input.png',d/'input.png')
    np.savez_compressed(d/'truth.npz',gt=gt)
    (d/'truth.json').write_text(json.dumps(dict(id=i,source=str(f.resolve().relative_to(Path(os.environ['LAB']).resolve())),original=sha(f),archive=sha(d/'truth.npz')),indent=2)+'\n')
    return gt
def arrays(i,group):
    gen=group=='generation'
    d=Path('gen' if gen else 'data')/i
    meta=read(d/'record.json')
    assert meta['result']==sha(d/'confidence.npz') and meta['code']==sha(Path('reliability.py'))
    with np.load(d/'confidence.npz') as q:a=dict(q)
    if gen:
        gt=gen_target(i,d)
        assert meta['input']==sha(d/'input.png')
    else:
        prev=Path('../inspect55/data')/i
        assert sha(prev/'input.png')==meta['input'] and sha(prev/'signals.npz')==meta['archive']
        assert sha(prev/'truth.npz')==read(prev/'truth.json')['archive']
        with np.load(prev/'signals.npz') as q:a.update(tgs=q['tgs'],thin=-q['thick'])
        with np.load(prev/'truth.npz') as q:gt=q['gt']
        with np.load(prev/'masks.npz') as q:a['bridge']=q['bridge'].astype(bool)
    assert np.isfinite(gt).all() and gt.shape==(6,320,320)
    return a,gt
def summary(x,y,err,mask,bridge):
    # Equal-size groups, ties straddling a cutoff share that bin proportionally.
    order=np.argsort(x,kind='stable')
    quint=[]
    for idx in np.array_split(order,5):
        l,h=x[idx[0]],x[idx[-1]]
        if (x==l).sum()>(x[idx]==l).sum() or (x==h).sum()>(x[idx]==h).sum():
            w=((x>l)&(x<h)).astype(float)
            for val in set((l,h)):
                w[x==val]=(x[idx]==val).sum()/(x==val).sum()
            assert abs(w.sum()-len(idx))<1.e-4
            quint.append((np.average(y,weights=w),np.average(x,weights=w),np.average(mask,weights=w),divide((w*err).sum(),(w*mask).sum()),float((w*bridge).sum())))
        else:
            quint.append((y[idx].mean(),x[idx].mean(),mask[idx].mean(),mean(err[idx][mask[idx]]),float(bridge[idx].sum())))
    return quint
extra_score=None
def row(i,g,v,obj,t):
    d=obj['tgs'][v];gt=t[v];fg=d>0;truth=gt>0
    m=truth[fg];z=d[fg].astype('d');u=gt[fg].astype('d')
    e=np.zeros(len(z));e[m]=np.abs(z[m]-u[m])/u[m]
    y=m&(e<=.05)
    b=obj['bridge'][v][fg] if 'bridge' in obj else np.zeros(len(y),bool)
    assert not (b&m).any()
    rec=dict(id=i,group=g,view=v+1,fg=len(z),truth=int(truth.sum()),overlap=int(m.sum()),extra=int((~m).sum()),
        missing=int((truth&~fg).sum()),coverage=m.sum()/truth.sum(),valid=float(y.mean()),mae_rel=float(e[m].mean()),bridge=int(b.sum()))
    a=obj['alpha'][v][fg];s=obj['support'][v][fg];sd=obj['dispersion'][v][fg];conf=obj['confidence'][v][fg]
    assert np.allclose(conf,a*s*np.exp(-sd/.105),rtol=2.e-5,atol=1e-6)
    methods=dict(confidence=conf,opacity=a,concentration=-sd,support=s)
    if 'thin' in obj:methods.update(thin=obj['thin'][v][fg])
    if extra_score is not None:methods=extra_score(a,sd)
    out=[]
    for key,x in methods.items():
        q=summary(x,y,e,m,b)
        r=dict(**rec,method=key,auc=auc(x,y),auc_surface=auc(x[m],y[m]),auc_mask=auc(x,m),
            auc025=auc(x,m&(e<=.025)),auc10=auc(x,m&(e<=.1)))
        for j,(acc,c,frac,mae,count) in enumerate(q,1):
            r.update({f'good{j}':float(acc),f'level{j}':float(c),f'overlap{j}':float(frac),f'rel{j}':mae,f'bridge{j}':count})
        r['gain']=r['good5']-r['good1']
        r['surface_acc_low']=divide(r['good1'],r['overlap1'])
        r['surface_acc_high']=divide(r['good5'],r['overlap5'])
        out.append(r)
    return out
def merge(rows,group):
    keys=tuple(rows[0])
    fields=keys[keys.index('coverage'):]
    a={k:mean([r[k] for r in rows]) for k in fields if k!='method' and not k.startswith('bridge')}
    a.update({k:sum(r[k] for r in rows) for k in keys if k.startswith('bridge') or k in ['fg','truth','overlap','extra','missing']})
    a.update(good_order=sum(r['gain']>0 for r in rows),above_chance=sum(r['auc'] is not None and r['auc']>.5 for r in rows),n=len(rows))
    return dict(**group,**a)
def evaluate(g):
    ids=list(read(g+'.json')) if g!='generation' else (os.environ['DEV47']+' '+os.environ['ADD47']).split()
    images=[];cases=[]
    for i in ids:
        a,t=arrays(i,g)
        rows=[r for v in range(6) for r in row(i,g,v,a,t)]
        images.extend(rows)
        for key in dict.fromkeys(r['method'] for r in rows):
            cases.append(merge([r for r in rows if r['method']==key],dict(id=i,group=g,method=key)))
    save(g+'_views.csv',images);save(g+'_cases.csv',cases)
    subsets={g:ids}
    if g=='test':
        subsets.update(scan=[i for i in ids if i[0]=='G'],synthetic=[i for i in ids if i[0]!='G'],clear=[i for i in ids if read('../inspect55/data/'+i+'/boxes.json')['clear']])
    if g=='generation':subsets.update(diagnostic=os.environ['DEV47'].split(),supplement=os.environ['ADD47'].split())
    res=[]
    for name,sub in subsets.items():
        for key in dict.fromkeys(r['method'] for r in cases):
            z=merge([r for r in cases if r['method']==key and r['id'] in sub],dict(group=name,method=key))
            assert z['n']==len(sub)
            if name==g or key=='confidence':print(name,key,len(sub),*(round(z[k],4) if z[k]!=None else '-' for k in ('auc','auc_surface','good1','good5','gain','good_order','above_chance')),flush=True)
            res.append(z)
    return res
if __name__=='__main__':
    groups=sys.argv[1:] or ['dev','test','generation']
    result=[r for g in groups for r in evaluate(g)]
    save('summary.csv',result)
