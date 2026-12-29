"""Offline only: how much of the missing structure can the video supply?"""
from trust7_report import *
from trust7_tracks import distance

def supported(gt,gd,pred,pd,radius=2):
    y,x=np.where(gt)
    ok=np.zeros(len(x),bool)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            if dx**2+dy**2>radius**2:continue
            u,w=(x+dx).clip(0,511),(y+dy).clip(0,319)
            ok |= pred[w,u]&((pd[w,u]*gd[y,x]).sum(-1)>=np.cos(np.pi/6))
    hit=np.zeros_like(gt)
    hit[y,x]=ok
    return hit

def audit():
    rows=[]
    for t in trials():
        if t['tag']!='high':continue
        a,v=rgb(t['A']),rgb(t['V'])
        q=np.load(dest/t['name']/'policy.npz')
        new=q['zones']==2
        z=np.load(dest/'tracks'/t['scene']/'24.extra.npz')
        xe,ye=z['x'],z['y']
        ix=np.random.default_rng(123).permutation(len(xe))
        ix=ix[np.argsort(-z['joint'][ix],kind='stable')[:max(1,round(.2*len(xe)))]]
        ev,vd=edges(v)
        novel=new&(distance(edges(a)[0])>2)
        fresh=ev&novel
        assert len(xe)==fresh.sum() and fresh[ye,xe].all()
        selected=np.zeros_like(new)
        selected[ye[ix],xe[ix]]=True
        assert not (selected&~fresh).any()
        w,h=160,140
        area=cv.integral(selected.astype('uint8'))
        val=area[h:,w:]+area[:-h,:-w]-area[h:,:-w]-area[:-h,w:]
        Y,X=np.where(val==val.max())
        i=np.argmin(abs(X-np.median(X))+abs(Y-np.median(Y)))
        l,u=X[i],Y[i]
        box=np.zeros_like(new);box[u:u+h,l:l+w]=True
        g=readref(t)
        eg,gd=edges(g)
        miss=eg&novel
        recovered=supported(miss,gd,fresh,vd)
        kept=supported(miss,gd,selected,vd)
        sensitivity={r:supported(miss,gd,fresh,vd,r) for r in [4,8]}
        assert np.all(~recovered|sensitivity[4]) and np.all(~sensitivity[4]|sensitivity[8])
        correct=supported(selected,vd,eg,gd)
        assert not (kept&~recovered).any()
        for which,mask in [('frame',np.ones_like(new)),('redbox',box)]:
            count=lambda x:int((x&mask).sum())
            den=count(miss)
            rows.append(dict(scene=t['scene'],name=t['name'],where=which,x=l,y=u,
                area=count(new),video_edges=count(fresh),selected=count(selected),
                verified=count(correct),missing=den,recovered=count(recovered),retained=count(kept),
                recall=count(recovered)/den if den else '',
                recall_selected=count(kept)/den if den else '',
                within4=count(sensitivity[4]),within8=count(sensitivity[8]),
                recall4=count(sensitivity[4])/den if den else '',
                recall8=count(sensitivity[8])/den if den else '',
                recall_any_video=count(supported(miss,gd,ev,vd))/den if den else ''))
    dump('missing_edges',rows)
    for k in ['recall','recall_selected','recall_any_video','recall4','recall8']:
        print(k,np.mean([r[k] for r in rows if r['where']=='frame' and r[k]!='']))
if __name__=='__main__':audit()
