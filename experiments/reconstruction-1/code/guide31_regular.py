"""Single-image fitting of two other regular structures. All geometry parameters are estimated
from the source RGBA using the calibrated input camera. No GT access in the fitter.
"""
import numpy as np
import itertools,sys
import trimesh as tm
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from PIL import Image
import guide31_fit as chair
from pipeline import cameras
from guide31_fit import runs

def fit(input_file,si):
    rgba=np.asarray(Image.open(input_file)).astype(float)
    r,g,b,a=rgba.transpose(2,0,1)
    ctr=len(a)/2
    f=cameras(size=len(a))[1][0,0,0]
    blue=(b>1.35*r)&(a>127)
    red=(r>2*g)&(a>127)
    rest=(a>127)&~(red|blue)
    corners=np.array(list(itertools.product([-.5,.5],repeat=3)))
    def rot(t):
        return np.array([[np.cos(t),np.sin(t),0],[-np.sin(t),np.cos(t),0],[0,0,1]])
    def project(x):
        return x[...,[1,2]]*[f,-f]/(2-x[...,:1])+ctr
    def bounds(m):
        yy,xx=np.where(m)
        return np.array([xx.min(),xx.max()+1,yy.min(),yy.max()+1],float)
    def span(q):
        lo=q.min(0);hi=q.max(0)
        return np.array([lo[0],hi[0],lo[1],hi[1]])
    def box(p,s,t):
        return project((p+corners*s)@rot(t))
    start=np.array([.65,.34])
    if si:
        with np.load(si) as h:cloud=h['xyz'][h['opacity'].reshape(-1)>.15]
        ax=np.linalg.eigh(np.cov(cloud[:,:2].T))[1][:,-1]
        if ax[1]<0:ax*=-1
        start=np.array([np.clip(np.arctan2(-ax[0],ax[1]),.07,1.4),np.ptp(np.quantile(cloud[:,:2]@ax,[.05,.95]))/2])
    meshes=[]
    def add(m,p):
        m.apply_translation(p)
        meshes.append(m)
    def makebox(p,s):add(tm.creation.box(s),p)
    if red.sum()<100:
        # Two rails and a run of horizontal bars.
        bands=[(l,h) for l,h in runs(blue.any(0)) if h-l>3]
        assert len(bands)==2,bands
        targets=np.stack([bounds(blue & ((np.arange(len(a))>=l)&(np.arange(len(a))<h))) for l,h in bands])
        def err(par):
            t,l,d,w,h=par
            pr=np.stack([span(box([0,y,0],[d,w,h],t)) for y in [-l,l]])
            return np.r_[(pr-targets).ravel(),(par[:2]-start)*[2,4],(d-w)*22]
        par=least_squares(err,np.clip([*start,.08,.08,.92],[.02,.09,.02,.02,.45],[1.42,.43,.18,.18,1.4]),
                          bounds=([0,.05,.025,.025,.2],[1.52,.65,.18,.18,1.6]),loss='soft_l1').x
        t,l,d,w,h=par
        for y in (-l,l):makebox([0,y,0],[d,w,h])
        x=int(ctr)
        bars=[(i,j) for i,j in runs(rest[:,x]) if j-i>=3]
        assert len(bars)>=2
        z=np.array([2*(ctr-(i+j)/2)/f for i,j in bars])
        widths=np.array([2*(j-i)/f for i,j in bars])
        dh=np.median(widths-np.abs(z)*d/(2*np.cos(t)))
        dh=np.clip(dh,.025,.15)
        for level in z:makebox([0,0,level],[d,2*l,dh])
        result=dict(family="ladder",count=len(z),spacing=z.tolist(),thickness=float(dh))
    else:
        # Red caps define the shaft locations even if nearby blue silhouettes touch.
        top=np.where(red.any(0),red.argmax(0),len(a))
        peaks=find_peaks(-top,distance=6,prominence=1.5,plateau_size=1)[0]
        count=len(peaks)
        assert 2<=count<=16,count
        target=np.stack([peaks+.5,top[peaks]],axis=-1)
        limits=bounds(red)
        def err(par):
            t,l,height,radius=par
            origin=np.array([[0,y,height] for y in np.linspace(-l,l,count)])@rot(t)
            hh=project(origin)
            size=f*radius/(2-origin[:,0])
            return np.r_[(hh[:,0]-target[:,0]),hh[:,1]-size-target[:,1],
                         hh[0,0]-size[0]-limits[0],hh[-1,0]+size[-1]-limits[1],
                         (hh[:,1]+size).max()-limits[3],(par[:2]-start)*[1,3]]
        par=least_squares(err,np.clip([*start,.23,.06],[.02,.12,.1,.025],[1.35,.6,.48,.11]),
                          bounds=([0,.08,.04,.012],[1.48,.65,.55,.19]),loss='soft_l1').x
        t,l,height,radius=par
        targets=bounds(rest)
        bottom=rest[rest.nonzero()[0].max()]
        center=np.where(bottom)[0].mean()+.5
        def slab(par):
            d,w,z,h=par
            q=box([0,0,z],[d,w,h],t)
            return np.r_[span(q)-targets,q[np.argmax(q[:,1]),0]-center]
        d,w,z,h=least_squares(slab,[.31,.92,-.2,.12],bounds=([.08,.4,-.55,.025],[.65,1.5,-.02,.3]),loss='soft_l1').x
        makebox([0,0,z],[d,w,h])
        low=z+h*.4
        origins=np.array([[0,y,0] for y in np.linspace(-l,l,count)])@rot(t)
        shaft=blue[int(ctr)].sum()/np.sum(2*f/(2-origins[:,0]))
        shaft=np.clip(shaft,.38*radius,.94*radius)
        for y in np.linspace(-l,l,count):
            add(tm.creation.cylinder(shaft,height-low,sections=36),[0,y,(low+height)/2])
            add(tm.creation.icosphere(subdivisions=3,radius=radius),[0,y,height])
        result=dict(family="pegs",count=count,shaft=float(shaft),base=[d,w,z,h])
    geom=tm.util.concatenate(meshes)
    geom.vertices=geom.vertices@rot(t)
    result.update(parameters=par.tolist(),initial=start.tolist())
    return geom,result

if __name__=='__main__':
    chair.fit=fit
    for c in sys.argv[1:]:
        if c.startswith('W'):chair.render(c,'--ablate' in sys.argv)
