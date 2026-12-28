"""Freeze a single choice on development; evaluate all eligible cameras. No silent retries or frame changes."""
from key20_color import *
from key20_data import root
import key20_ref as cf,key20_sweep as sw
from region500_metrics import dump,cuts,load as table
from key20_summary import summary
import key20_score as score
label='Ours'
lock=base/'decision.json'
def digestfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def methods():
    b,t,m,s=vdev['Short']
    assert (b,t,m,s)==(.16,.75,'scale',2)
    return {label:(b,t,m,s),'NoPrior':(0,t,m,s),'NoDetail':(b,0,m,s),
        'Fixed':(b,t,'static',s),'NoFlow':(b,t,'noflow',s),'NoAgree':(b,t,'noagree',s),'NoSize':(b,t,'noscale',s),
        'Copy':(0,0,'copy',s),'Paste':(0,1,'raw',s)}
controls=['W','Uniform','Zone','Blend','Key']
def sources():
    return {fn.name:digestfile(fn) for fn in [Path(__file__).with_name('key20_'+k+'.py') for k in ['sweep','data','fit','size','polish','color','video','trust','score','cohort','fresh']]+[cf.aux,cf.lockfile,base/'dev20.json',root/'results/single15/review/cameras.json']}
def get():
    v=json.loads(lock.read_text())
    assert v['hashes']==sources() and v['groups']==json.loads(json.dumps(methods())) and v['controls']==controls
    return v
def freeze():
    rows0=[r for j in ['dev','sweep_dev','screen_dev','guard_dev','size_dev','polish_dev','color_dev'] for r in table(base/(j+'_macro.csv')) if r['region']=='unseen']
    scores={r['group']:r for r in rows0}
    winners=[g for g in scores if all((float(scores[g][m])-float(scores[b][m]))*s>0 for m,s in [('psnr',1),('ssim',1),('lpips',-1)] for b in ('W','Uniform'))]
    print('development simultaneous wins',winners)
    assert winners==['Short']
    decision=dict(hashes=sources(),controls=controls,primary=label,from_dev=winners,groups=methods(),
        region='unseen',additional=['original','visible','edge','full'],protocol='Four development scenes, nine known scenes, six disjoint source videos selected from initial geometry.',
        dev=[r['scene'] for r in rows(False)],review=[r['scene'] for r in rows(True)],structure=[r['scene'] for r in cf.sel()])
    assert len(set(decision['dev']+decision['review']+decision['structure']))==19
    lock.open('x').write(json.dumps(decision,indent=2))
def track(split):return cf.sel() if split=='structure' else rows(split=='review')
def ready(r):
    folder=base/r['scene']
    return (folder/'reliability/timer.json').is_file() and (folder/'Key.json').is_file()
def one(split,r):
    cfg=get()
    test=split=='review'
    folder=base/r['scene']
    assert ready(r)
    assert r['scene'] in cfg[split]
    assert all(json.loads((folder/(g+'.json')).read_text())['sha']==sw.sha for g in sw.groups)
    with patch.object(f,'paths',cf.paths if split=='structure' else f.paths):
        run(test,r,methods(),True)
        if split=='structure':
            ext=next(q for q in cf.secondary() if q['scene']==r['scene'])
            cf.render18(ext,controls+list(methods()))
            (folder/'W_0.png').write_bytes((out/r['scene']/'W/00.png').read_bytes())
        else:
            (folder/'W_0.png').write_bytes((out/r['scene']/'W/00.png').read_bytes())
    for g in methods():
        p=json.loads((folder/(g+'.json')).read_text())
        assert p['sha']==hashcode and p['added']==json.loads((folder/'Ours.json').read_text())['added']
    (folder/'done20.json').write_text(json.dumps(dict(lock=digestfile(lock),scene=r['scene'])))
def finished(r):
    fn=base/r['scene']/'done20.json'
    return fn.is_file() and json.loads(fn.read_text())['lock']==digestfile(lock)
def verify(split):
    get()
    cost=[]
    for r in track(split):
        assert finished(r)
        k=r['scene']
        folder=base/k
        src,tra,meta=inputs(folder,k)
        assert abs(r['angle']-20)<=.5 and np.min(np.linalg.norm(tra['T']-np.array(r['T']),axis=(1,2)))>.0001
        assert not (src/'GT.png').exists()
        rng=np.random.default_rng(123)
        seq=np.concatenate([rng.permutation(np.arange(1,25)) for _ in range(5)]).tolist()
        for g in sw.groups:
            stats=json.loads((folder/(g+'.json')).read_text())
            assert stats['inputs']==meta['sha256_inputs'] and stats['steps']==len(seq)
            assert [int(z['frame']) for z in table(folder/(g+'_trace.csv'))]==seq
        for g in ['points','video','W']+sw.groups+list(methods()):
            fn={'points':src/'A.json','video':src/'video/complete.json','W':out/k/'ready.json'}.get(g,folder/(g+'.json'))
            st=json.loads(fn.read_text())
            cost.append(dict(scene=k,group=g,seconds=st['seconds'],peak_alloc_MiB=st['peak_alloc_MiB'],shared_seconds=st.get('shared_seconds',''),
                      added=st.get('added',''),frame=r['frame'],angle=r['angle'],condition=meta['sha256_inputs']))
    dump(base/(split+'_timing.csv'),cost)
def evaluate(split):
    verify(split)
    names=controls+list(methods())
    if split=='structure':
        cf.reference(names)
        cf.audit(names)
    else:
        score.score(split=='review',names,'training' if split=='dev' else split,True)
    summary('training' if split=='dev' else split,label,['W','Uniform'])
    import key20_album as album
    album.primary=label
    for part in (['fresh','extra'] if split=='structure' else ['test' if split=='review' else 'dev']):
        for g in [label,'Key']:album.build(part,g)
    (base/(split+'_complete')).write_text(digestfile(lock))
def stage():
    get()
    for split in ('training','review','structure'):
        label0='dev' if split=='training' else split
        for r in track(label0):
            if ready(r) and not finished(r):print(label0,r['scene'])
if __name__=='__main__':
    op=sys.argv[1]
    if op=='freeze':freeze()
    elif op=='stage':stage()
    elif op=='run':
        split=sys.argv[2]
        for r in track(split):
            if ready(r) and not finished(r):one(split,r)
    elif op=='score':evaluate(sys.argv[2])

