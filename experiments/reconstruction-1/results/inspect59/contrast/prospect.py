from common import *
from angle import decide
mode=sys.argv[1]
if mode=='predict':
    from generate import emit,load_pipe
    pipe=load_pipe(True)
    pipe.set_progress_bar_config(disable=True)
elif mode=='evaluate':
    import score
    models=score.build()
for i,n in items('repeat'):
    d=trial(i,n)
    mask=read(d/'mask.json')
    route=decide(mask['gaps'])
    if mode=='lock':
        assert mask['A']==sha(d/'A.png') and mask['seed']==n
        dump(d/'route.json',{**route,'input':sha(d/'input.png'),'A':mask['A'],'depth':sha(d/'raw.png'),'mask':sha(d/'mask.json'),'seed':n})
        print(i,'gate',route,flush=True)
        continue
    r=read(d/'route.json')
    assert r['mask']==sha(d/'mask.json') and r['active']==route['active']
    if mode=='predict':
        for arm in ('FK' if route['active'] else 'F'):emit(pipe,i,n,d,arm)
    elif mode=='evaluate':
        for fn in ['GT.png','gt-mask.png']:copy(base(i)/fn,d/fn)
        for arm in ('AFK' if route['active'] else 'AF'):
            f=d/('score_'+arm+'.json')
            if not f.exists():score.score(d,arm,*models)
            assert read(f)['sha']==sha(d/(arm+'.png')) and read(f)['seed']==n
        print('scored',i,n,flush=True)
    else:raise ValueError(mode)
