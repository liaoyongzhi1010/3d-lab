"""Additional comparisons. Route by pre-existing gap area rule, not by the measured scores."""
from tables import *
from angle import decide
import struct
def strength(f):
    a=Path(f).read_bytes()
    assert a[:6]==b'\x93NUMPY' and b'<f4' in a[:128]
    x=struct.unpack('<9600f',a[-9600*4:])
    assert min(x)>-1.e-6 and max(x)<.750001
    return x
def compute(strict=True):
    _,p,_=readtrials(strict)
    info=[];robust=[];ab=[]
    for x in p:
        d=root/'runs'/(x['id']+'-'+str(x['seed']))
        j,k=[strength(d/(a+'strength.npy')) for a in ('J-','')]
        assert all(v>=u-1e-6 for u,v in zip(j,k))
        rule=decide(get(d/'mask.json')['gaps'])
        choice='K' if rule['active'] else 'F'
        for m in ['met3r','lpips','err1','overlap']:x[m+'_R']=x[m+'_'+choice]
        info.append(dict(id=x['id'],seed=x['seed'],J_pixels=x['gap_J'],K_pixels=x['gap_K'],J_mean=mean(j),K_mean=mean(k),affected=sum(v<.749999 for v in k)/9600,K_diff_J=sum(u!=v for u,v in zip(j,k)),same_KF=x['same_KF'],same_KJ=x['same_KJ'],**rule,route=choice))
    for group in ['real','synthetic','GSO','YCB']:
        items=[r for r in p if r['collection']==group or (group=='real' and r['collection']!='synthetic')]
        ids=sorted({x['id'] for x in items})
        if not ids:continue
        for a,b in ['FA','KA','KF','KJ','JF','RF','RK']:
            block=dict(group=group,method=a,baseline=b,n=len(items),n_obj=len(ids))
            for m in ['met3r','lpips','err1','overlap']:
                use=[x for x in items if x[m+'_'+a] is not None]
                if not use:continue
                def delta(x):return x[m+'_'+a]-x[m+'_'+b]
                obs={i:mean(delta(x) for x in use if x['id']==i) for i in sorted({x['id'] for x in use})}
                lows=[mean(w for j,w in obs.items() if i!=j) for i in obs] if len(obs)>1 else list(obs.values())
                lo,hi=ci(list(obs.values()))
                freq=Counter(outcome(delta(x)) for x in use)
                robust.append(dict(group=group,method=a,baseline=b,metric=m,n=len(use),n_obj=len(obs),mean_delta=mean(obs.values()),lo=lo,hi=hi,omit_min=min(lows),omit_max=max(lows),below=freq['win'],equal=freq['tie'],above=freq['loss'],obj_below=sum(outcome(v)=='win' for v in obs.values())))
            use=[x for x in items if x['lpips_A'] is not None]
            both=lambda x:all(x[m+'_'+a]<x[m+'_'+b]-1e-7 for m in ('met3r','lpips'))
            with_gt=sorted({x['id'] for x in use})
            ok=[i for i in with_gt if all(both(x) for x in use if x['id']==i)]
            ab.append(dict(**block,n_gt=len(use),n_obj_gt=len(with_gt),both=sum(map(both,use)),stable_count=len(ok),stable=' '.join(ok)))
    put('activation.csv',info);put('sensitivity.csv',robust);put('joint.csv',ab)
    if strict:assert len(info)==42
if __name__=='__main__':compute('--partial' not in sys.argv)
