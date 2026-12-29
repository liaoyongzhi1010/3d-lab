"""Exploratory follow-up: test physical track plus texture on 512 and exact 1024 endpoints."""
from trust7_tracks import *
from hq25_post import center
def plus(h):
    # Apply the same product on both tracks. Pixel ranking is measured only on new edges.
    h['joint']=h['strength']*h['rigid']
    h['local_flow']=h['strength']*h['flow']
    return h
def go():
    src=json.loads((dest/'tracks.json').read_text())
    for r in src:
        if r['pool']==0:continue
        p=dest/'tracks'/r['k']/('%02d.npz'%r['idx'])
        assert r['sha']==digest(p)
        with np.load(p) as f:h=dict(f)
        pp=p.with_suffix('.extra.npz')
        np.savez(pp,**plus(h))
        r['keys']+=['joint','local_flow']
        r['sha']=digest(pp)
    (dest/'extra.json').write_text(json.dumps(src))
    logs=[]
    for r in trials():
        if r['tag']!='high':continue
        k=r['scene'];folder=base/k
        v=rgb(r['V']);a=rgb(r['A'])
        new=np.load(dest/r['name']/'policy.npz')['zones']==2
        e,grad=edges(v)
        y,x=np.where(e&new&(distance(edges(a)[0])>2))
        direction=grad[y,x]
        z=np.load(prev/'init'/k/'wide_depth.npy')
        lo,hi=np.quantile(z[np.isfinite(z)&(z>.1)],[.02,.98])
        dep=np.geomspace(.5*lo,2*hi,32)
        c=np.load(folder/'poses.npz')
        cams=dict(K=c['center'],T=c['T'])
        support=[(24-u,center(folder/'video'/('%02d.png'%(24-u)))) for u in [1,2,4]]
        rigid=verify(cams,24,np.stack([x+.5,y+.5,np.ones(len(x))]),direction,support,dep)
        q=np.load(dest/r['name']/'policy.npz')
        maps=plus(dict(strength=gradient(v)[y,x],flow=q['temporal'][y,x],quality=q['quality'][y,x],
                   margin=q['margin'][y,x],rigid=rigid,near=q['near'][y,x]))
        p=dest/'tracks'/k/'24.extra.npz'
        p.parent.mkdir(exist_ok=True,parents=True)
        np.savez(p,y=y,x=x,direction=direction,**maps)
        logs.append(dict(set='high',k=k,idx=24,pool=len(y),keys=list(maps),sha=digest(p)))
    (dest/'high.json').write_text(json.dumps(logs))
if __name__=='__main__':go()
