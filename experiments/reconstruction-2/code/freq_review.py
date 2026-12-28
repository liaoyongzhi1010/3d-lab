"""Offline camera selection, scoring, and external-view audit. Run one command per process."""
import sys, json, hashlib, gzip, pickle
import numpy as np
import torch
import freq_fit as q
from freq_fit import f,rep,idx
import prepare as p
import single_score as s
from region500_metrics import load,dump
from gate import project
from PIL import Image
import cv2
dev=['Low','Detail','Strong']
def select():
    meta=pickle.load(gzip.open(p.data/'test.pickle.gz'))
    rows=[]
    for n in idx(True):
        k,b,d,a,gen,held=f.paths(n,True)
        m=meta[k]
        p.ids=range(len(m['poses']))
        E,T,K=p.camera(m)
        T[:,:3,3]*=a['scale']
        assert np.allclose(a['T'],T[:gen[-1]+1]) and np.allclose(a['K'],K[:gen[-1]+1])
        degree=np.degrees(np.arccos(np.clip((np.trace(T[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
        use=np.flatnonzero((np.arange(len(T))>gen[-1])&(abs(degree-20)<=.5))
        row=dict(n=n,scene=k,end=gen[-1],length=len(T),frame=-1,angle=None)
        if len(use):
            i=int(use[np.argmin(abs(degree[use]-20))])
            row.update(frame=i,angle=float(degree[i]),K=K[i].tolist(),T=T[i].tolist(),timestamp=int(m['timestamps'][i]))
        rows.append(row)
    assert len(rows)==10
    with (rep/'cameras.json').open('x') as fp:json.dump(rows,fp,indent=2)
    print([(r['frame'],r['angle']) for r in rows])
def lock():
    results={r['group']:r for r in load(rep/'held_dev_macro.csv') if r['region']=='new'}
    # Fixed development rule. Minimize sum of shortfalls in units 1 dB, .02 SSIM, .03 LPIPS.
    def score(g):
        return sum(max(0.,max(float(results[b][m])*v for b in ['A','B_32'])-float(results[g+'_50'][m])*v)
                   for m,v in zip(['psnr','ssim','lpips'],[1.,50.,-1/.03]))
    scores={g:score(g) for g in dev}
    best=min(scores,key=scores.get)
    config=dict(sha=q.sha,primary=best+'_50',scores=scores,groups=list(dict.fromkeys([best,'OnlyA','Raw','Low','Detail'])),
                cameras=hashlib.sha256((rep/'cameras.json').read_bytes()).hexdigest())
    with (rep/'lock.json').open('x') as fp:json.dump(config,fp,indent=2)
    print(config)
def config():
    lock=json.loads((rep/'lock.json').read_text())
    assert lock['sha']==q.sha and lock['cameras']==hashlib.sha256((rep/'cameras.json').read_bytes()).hexdigest()
    return lock
def rows():
    return [r for r in json.loads((rep/'cameras.json').read_text()) if r['frame']>0]
def groups():
    return ['A','B_60','D_60','KHalf_60','KTarget_60']+[g+'_50' for g in config()['groups']]
def validate(test):
    g=groups() if test else ['A','B_32','D_60','KTarget_60']+[x+'_50' for x in dev]
    costs=s.prepare_eval(test,idx(test),g[1:])
    for n in idx(test):
        k,b,d,a,gen,held=f.paths(n,test)
        for tag in g:
            if tag.endswith('_50'):
                stat=json.loads((b/'single'/tag/'stats.json').read_text())
                assert stat['frequency_sha']==q.sha and stat['added']>0
        video_hash=hashlib.sha256(b''.join((f.pcdir(b)/'video'/f'{i:02}.png').read_bytes() for i in gen[1:])).hexdigest()
        assert video_hash==json.loads((b/'single/maps/info.json').read_text())['video_hash']
    return g,costs
def score(test,outer=False):
    tag='held_outer' if outer else 'held_recheck' if test else 'held_dev'
    g,costs=validate(test)
    s.rep=s.ev.reports=rep
    if outer:
        cam={r['n']:r for r in rows()}
        s.ev.indices=list(cam)
        def paths(n):
            k,b,d,a,gen,held=f.paths(n,True)
            return k,b,rep/k,a,gen,[cam[n]['frame']]
        original=s.ev.path
        def path(n,tag,i):
            return rep/cam[n]['scene']/(tag+'.png') if i else original(n,tag,i)
        s.ev.paths=paths
        s.ev.path=path
    else:dump(rep/(tag+'_cost.csv'),costs)
    s.ev.score(tag,g)
    if test:s.summarize(tag,config()['primary'])
    for r in load(rep/(tag+'_macro.csv')):
        if r['region']=='new':print(r,flush=True)
@torch.no_grad()
def render():
    g,_=validate(True)
    f.start('render',9000)
    for r in rows():
        k,b,d,a,gen,held=f.paths(r['n'],True)
        assert k==r['scene'] and r['frame']>max(gen)
        K,T=np.array(r['K']),np.array(r['T'])
        _,seen,edge=project(f.rgb(b/'source.png'),np.load(b/'depth_layers.npy')[0],a['K'][0],K,T)
        out=rep/k
        out.mkdir(exist_ok=True)
        np.savez(out/f"{r['frame']:02}.npz",new=~seen&~edge,visible=seen&~edge,edge=edge)
        for tag in g:
            pc=torch.load(b/'layers.pt' if tag=='A' else b/'single'/tag/'final.pt',map_location='cuda',weights_only=True)
            f.save(f.render(pc,K,T),out/(tag+'.png'))
        print(k,flush=True)
def decode():
    import final_tracks as ft
    for r in rows():
        for tag in groups():assert (rep/r['scene']/(tag+'.png')).exists()
    ft.f.active=lambda:[r['n'] for r in rows()]
    for n,k,j,e in ft.f.entries():
        r=next(r for r in rows() if r['scene']==k)
        i=r['frame']
        assert int(e['timestamps'][i])==r['timestamp'] and j<i
        assert np.allclose(e['cameras'][i,:4].numpy(),(np.linalg.inv(p.A)@np.array(r['K']))[[0,1,0,1],[0,1,2,2]]/np.array(p.cfg['input_wh']*2),atol=1e-5)
        p.frame(e,i).save(rep/k/'GT.png')
if __name__=='__main__':
    {'select':select,'lock':lock,'dev':lambda:score(False),'recheck':lambda:score(True),'outer':lambda:score(True,True),
     'render':render,'decode':decode}[sys.argv[1]]()
