"""Single-video depth-sweep contour support. Frozen before any matching to reference images."""
from trust7_common import *
from trust7_freeze import rgb,gradient,cv,gate
import time
from facade_data import paths as facade
from wide15 import paths as wide
from extend_inputs import pcdir
def batches():
    for kind,fn,idx in [('wide15-v1',wide,range(3)),('facade15',facade,[0,1,3,4,5])]:
        for i in idx:
            k,b,d,a,gen,held=fn(i)
            for folder in [b,pcdir(b)]:
                c=np.load(folder/'video/cameras.npz')
                assert json.loads((folder/'video/complete.json').read_text())['seed']==123
                assert all(np.allclose(c[key],a[key][gen]) for key in ['K','T'])
            assert not set(gen)&set(held)
            yield kind,k,b,d,a,gen
def edges(im):
    g=cv.cvtColor(np.rint(255*im).astype('uint8'),cv.COLOR_RGB2GRAY)
    sm=cv.GaussianBlur(g,(5,5),1.)
    e=cv.Canny(sm,50,100,L2gradient=True)>0
    grad=np.dstack([cv.Sobel(sm,cv.CV_32F,dx,dy,ksize=3) for dx,dy in [(1,0),(0,1)]])
    return e,grad/np.maximum(np.linalg.norm(grad,axis=2,keepdims=True),1e-5)
def distance(e):
    return cv.distanceTransform((~e).astype('uint8'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
def orientation(im):
    edge,direction=edges(im)
    _,idx=cv.distanceTransformWithLabels((~edge).astype('uint8'),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    vec=np.zeros((idx.max()+1,2),'f')
    vec[idx[edge]]=direction[edge]
    return (vec[idx]*np.exp(-distance(edge)[:,:,None]**2/8)).astype('f')
def verify(c,j,pts,direction,others,depth):
    # One candidate depth per pixel, shared by all support cameras.
    rays=np.linalg.inv(c['K'][j])@pts
    inv=np.linalg.inv(c['T'][j])
    score=[]
    for frame,img in others:
        t=c['T'][frame]@inv
        u=c['K'][frame]@t[:3,:3]@rays
        shift=c['K'][frame]@t[:3,3]
        p=u[None]+shift[None,:,None]/depth[:,None,None]
        grid=(p[:,:2]/np.maximum(.001,p[:,2:3])-.5).transpose(0,2,1).astype('f')
        near=cv.remap(orientation(img),grid,None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
        score.append(np.maximum(0.,np.sum(near*direction,axis=2))*(p[:,2]>.001))
    return np.max(np.mean(score,axis=0),axis=0)
def freeze():
    logs=[]
    for kind,k,b,d,c,gen in batches():
        path=dest/'tracks'/k
        path.mkdir(parents=True,exist_ok=True)
        tic=time.monotonic()
        srcz=np.load(b/'depth_layers.npy')[0]
        lo,hi=np.quantile(srcz[np.isfinite(srcz)&(srcz>.1)],[.02,.98])
        depths=np.geomspace(.5*lo,2.*hi,32)
        frames={i:rgb(pcdir(b)/'video'/f'{i:02}.png') for i in gen[-10:]}
        for pos in range(19,25):
            j=gen[pos]
            v=frames[j]
            a=rgb(b/'A'/f'{j:02}.png')
            other=rgb(b/'video'/f'{j:02}.png')
            new=np.load(d/f'{j:02}.npz')['new']
            e,grad=edges(v)
            y,x=np.where(e&new&(distance(edges(a)[0])>2))
            if len(x)==0:
                logs.append(dict(set=kind,k=k,idx=j,pool=0))
                continue
            pts=np.stack([x+.5,y+.5,np.ones(len(y))])
            direction=grad[y,x]
            support=[(gen[pos-u],frames[gen[pos-u]]) for u in [1,2,4]]
            rigid=verify(c,j,pts,direction,support,depths)
            other_support=np.maximum(0,(orientation(other)[y,x]*direction).sum(-1))
            flow=gate.temporal(v[:,:,::-1],frames[gen[pos-1]][:,:,::-1])[y,x]
            strength=gradient(v)[y,x]
            relative=strength-gradient(a)[y,x]
            near=-distance(np.load(d/f'{j:02}.npz')['visible'])[y,x]
            maps=dict(flow=flow,strength=strength,relative=relative,rigid=rigid,near=near,
                      second_clip=other_support)
            assert all(np.isfinite(z).all() for z in maps.values())
            p=path/f'{j:02}.npz'
            np.savez(p,y=y,x=x,direction=direction,**maps)
            logs.append(dict(set=kind,k=k,idx=j,pool=len(x),keys=list(maps),sha=digest(p),lower=.5*lo,upper=2*hi))
        print(k,'frozen',time.monotonic()-tic)
    assert len(logs)==48
    (dest/'tracks.json').write_text(json.dumps(logs,indent=2))
if __name__=='__main__':freeze()
