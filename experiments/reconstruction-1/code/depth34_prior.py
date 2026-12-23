"""Optional structural ablation for calibrated high-contrast furniture only.
Use the RGB layout solver from guide31_fit up to its estimated parameters, and
track_fit's radial layout solver. No template meshes are rendered or built.
The SI field supplies all non-target regions. Never pass a GT part count.
"""
from depth34_refine import F,np,Image,sys,torch,cameras,json,transform,render,fp
from scipy.optimize import minimize
import cv2
# Radial support fitting logic from the original track_fit experiment.
def blue(x):
    r,g,b=x[:,:,:3].astype(float).transpose(2,0,1)
    return (b>r+50)&(b>g+32)
def red(x):
    r,g,b=x[:,:,:3].astype(float).transpose(2,0,1)
    return (r>g+62)&(r>b+68)&(g<115)
def stool(im):
    # Measure projected radius and visible heights from source. Use pinhole intrinsics.
    H=len(im)
    f=cameras(size=H)[1][0,0,0]
    m=blue(im)&(im[:,:,3]>128)
    ys,xs=np.nonzero(m)
    width=np.ptp(np.nonzero(im[:,:,3])[1])
    R=width/f
    top=(H/2-ys.min())*2/f
    bottom=(ys.max()-H/2)*2/f
    y=round(H*.5)
    edges=np.diff(np.r_[0,m[y],0].astype(int)).nonzero()[0].reshape(-1,2)
    rad=np.percentile(np.diff(edges,axis=1),30)/f
    # Soft raster error optimized over a regular radial family. The number is latent.
    small=cv2.resize(m.astype('uint8'),(160,160),interpolation=cv2.INTER_NEAREST)
    def layout(n,v):
        phase,rin,rout,bot,thick=v
        a=(phase+np.arange(n))*2*np.pi/n
        u=np.stack([np.cos(a),np.sin(a),np.zeros(n)],1)
        return R*rin*u+[0,0,top*.94],R*rout*u-[0,0,bottom*bot],thick*rad
    def energy(n,v):
        st,en,r=layout(n,v)
        pts=np.stack([st,en],1)
        s=(f*160/H)/(2-pts[:,:,0:1])
        xy=(16*(80+pts[:,:,1:]*[1,-1]*s)).round().astype('i')
        out=np.zeros_like(small)
        for (p,q),w in zip(xy,s.mean(1)[:,0]):
            cv2.line(out,p,q,1,max(1,int(w*2*r)-1),cv2.LINE_AA,4)
        return np.count_nonzero(out^small)/small.sum()+.007*n
    def solve(n):
        bounds=[(0,1),(.35,.83),(.56,1.03),(.54,.99),(.51,1.48)]
        vs=[[a,r-.18,r,b,1.] for a in np.arange(0,1,1/48) for r in [.72,.86] for b in [.76,.86]]
        v=min(vs,key=lambda v: energy(n,v))
        res=minimize(lambda z:energy(n,z),v,bounds=bounds,method='Powell',options={'maxiter':5,'xtol':.002})
        return (float(res.fun),n,res.x)
    loss,n,v=min(solve(n) for n in range(3,8))
    a,b,r=layout(n,v)
    return a,b,r,dict(n=n,loss=loss,radius=float(r),phase=float(v[0]),model='radial legs')

import itertools
from scipy.optimize import least_squares
def runs(m):
    return (np.flatnonzero(np.diff(np.r_[False,m,False])).reshape(-1,2))
def fit(input_file,si,allow_merge=True,init_angle=.25):
    x=np.asarray(Image.open(input_file)).astype(float)
    sz=len(x);r,g,b,a=x.transpose(2,0,1)
    red=(r>2*g)&(a>127); blue=(b>1.35*r)&(a>127); wood=(a>127)&~(red|blue)
    def bounds(m):
        v,u=np.where(m)
        return np.array([u.min(),u.max()+1,v.min(),v.max()+1],float)
    rail=bounds(red);seat=bounds(wood)
    # Bright plane transitions identify front faces, even where projected parts touch.
    y0,y1=rail[2:].astype(int)
    ids=[]
    for v in range(int(.3*y0+.7*y1),int(.1*y0+.9*y1)):
        sample=r[v]*red[v]
        bright=sample>0.93*sample.max()
        ids.append(len([1 for u,vv in runs(bright) if vv-u>=3]))
    n=int(np.median(ids));assert 2<=n<=12
    legs=[]
    for lo,hi in runs(blue.any(0)):
        if hi-lo>4:legs.append([lo,hi,np.where(blue[:,lo:hi])[0].max()+1])
    assert len(legs)==4 or (allow_merge and len(legs)==3),legs
    legs=np.asarray(legs)
    f=cameras(size=sz)[1][0,0,0];ctr=sz/2
    if si is None:
        dims=np.array([init_angle,.35,.2])
    else:
        with np.load(si) as h:cloud=h['x'][h['op'].reshape(-1)>.15]
        top=cloud[cloud[:,2]>np.quantile(cloud[:,2],.69)]
        u=np.linalg.eigh(np.cov(top[:,:2].T))[1][:,-1];u*=np.sign(u[0])
        theta=np.arctan2(-u[1],u[0])
        lo,hi=np.quantile(cloud[:,:2]@u,[.04,.96])
        dims=np.array([theta,(hi-lo)*.48,np.ptp(np.quantile(cloud[:,:2]@[np.sin(theta),np.cos(theta)],[.05,.95]))*.42])
    # Camera points along -x. Fit leg projections using their horizontal intervals and bottoms.
    corners=np.array(list(itertools.product([-.5,.5],repeat=3)))
    def frame(t):return np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1.]])
    def project(P):
        return np.stack((P[...,1],-P[...,2]),axis=-1)*f/(2-P[...,:1])+ctr
    def proj(center,size,t):
        xy=project((center+corners*size)@frame(t))
        return np.array([xy[:,0].min(),xy[:,0].max(),xy[:,1].min(),xy[:,1].max()])
    def resid(par,pair=None):
        t,w,l,th,h=par
        spans=sorted([proj([sx*w,sy*l,-h/2],[th,th,h],t)[[0,1,3]].tolist() for sx,sy in itertools.product([-1,1],repeat=2)])
        if pair is not None:
            # The union of two touching projected legs is one blue interval.
            a,b=spans[pair:pair+2]
            joint=[a[0],max(a[1],b[1]),max(a[2],b[2])]
            gap=max(0,b[0]-a[1]-1)
            seen=spans[:pair]+[joint]+spans[pair+2:]
            return np.r_[(np.array(seen)-legs).ravel(),gap,(par[:3]-dims)*[5,6,6]]
        return np.r_[(np.array(spans)-legs).ravel(),(par[:3]-dims)*[5,6,6]]
    pair=None
    if len(legs)==3:
        # Enumerate the occluded pair and possible initial poses using only the input.
        trials=[]
        for i,ang in itertools.product(range(3),[dims[0],.2,.5,.9,1.23]):
            t0=np.clip([ang,*dims[1:],.07,.4],[.01,.15,.07,.03,.18],[1.4,.55,.27,.13,.6])
            trial=least_squares(resid,t0,args=(i,),bounds=([0,.1,.04,.02,.12],[1.56,.7,.4,.18,.75]),loss='soft_l1',max_nfev=150)
            trials.append((trial.cost,i,trial.x))
        _,pair,par=min(trials,key=lambda x:x[0])
    else:
        par=least_squares(resid,np.clip(np.r_[dims,.07,.4],[.05,.15,.07,.03,.18],[.8,.55,.27,.13,.6]),bounds=([0,.1,.04,.02,.12],[1.15,.7,.4,.18,.75]),loss='soft_l1').x
    theta,w,l,t,h=par
    def seat_obj(p):
        sw,sl,zt,zb=p
        return np.r_[proj([0,0,(zt+zb)/2],[2*sw,2*sl,zt-zb],theta)-seat,10*(sw-w-.7*t),10*(sl-l-.7*t)]
    sw,sl,zt,zb=least_squares(seat_obj,[w+t,l+t,0,-.1]).x
    # Fit rail and slats by matching their visible silhouette and first upper edge.
    def railobj(p):
        rw,off,up=p
        top=proj([0,-off,up-t/2],[rw*2,t,t],theta)
        return np.r_[top[:3]-rail[:3],(off-l)*48,(rw-sw)*36]
    rw,off,up=least_squares(railobj,[sw,l,.4]).x
    edge=np.where(red[:,int(rail[0])+2])[0]
    ht=np.clip(len(edge)*(2-w*np.cos(theta))/f,.75*t,1.5*t)
    width=min(.89*t,.58*2*rw/n)
    st=[];end=[];rads=[]
    def line(a,b,r):
        st.append(np.array(a)@frame(theta));end.append(np.array(b)@frame(theta));rads.append(float(r))
    line([-rw,-off,up-ht/2],[rw,-off,up-ht/2],ht*.49)
    for p in np.linspace(-rw+.65*t,rw-.65*t,n):
        line([p,-off,zt-.012],[p,-off,up-.66*ht],width*.5)
    return np.array(st),np.array(end),rads,dict(n=n,model='parallel posts',angle=theta,seat_top=zt,width=width,seat=[sw,sl,zt,zb],leg=par.tolist())
def points(a,b,r):
    # Equal-area samples along a support. Gaussian centres are placed on its cylindrical envelope.
    u=b-a;L=np.linalg.norm(u);u=u/L
    x=np.eye(3)[np.argmin(np.abs(u))];x=np.cross(u,x);x/=np.linalg.norm(x);y=np.cross(u,x)
    t=np.arange(22)*2*np.pi/22
    off=(np.cos(t[:,None])*x+np.sin(t[:,None])*y)*r*.84
    return (np.linspace(a,b,int(np.ceil(L/.009)))[:,None,:]+off[None]).reshape(-1,3)
@torch.inference_mode()
def run(c,contact=False):
    d=F/c;x,q,s,op=transform(d)
    if c.startswith('T'):
        a,b,r,meta=stool(np.array(Image.open(d/'input.png')))
        r=[r]*len(a)
        # Suppress only the lower SI support region. Retain the seat and its SI depth variation.
        cut=a[:,2].mean()
        keep=x[:,2]>cut-.008
        a[:,2]+=.035
    else:
        a,b,r,meta=fit(d/'input.png',d/'si/points.npz')
        keep=x[:,2]<(meta['seat_top']+.015)
    # Preserve the remaining SI field. No adjustment of the output RGBs or of GT masks.
    centers=fp(np.concatenate([points(i,j,k) for i,j,k in zip(a,b,r)]))
    n=len(centers)
    rot=fp([1,0,0,0]).repeat(n,1)
    scale=torch.ones_like(centers)*.005
    opacity=torch.full((n,),.80,device='cuda')
    params=[torch.cat([p[keep],v]).contiguous() for p,v in zip((x,q,s,op),(centers,rot,scale,opacity))]
    if contact:
        assert not c.startswith('T')
        # Anchor the SI seat in the same frame as the repaired back. The only size observations
        # are silhouette extrema and the constrained source fit. No generated views or GT.
        sw,sl,zt,zb=meta['seat'];theta,w,l,th,h=meta['leg']
        co,si=np.cos(theta),np.sin(theta)
        R=fp([[co,si,0],[-si,co,0],[0,0,1]])
        pts=x[keep]@R.T
        valid=(op[keep]>.16)&(pts[:,2]>zb-.06)
        lo,hi=torch.quantile(pts[valid,:2],fp([.025,.975]),dim=0)
        pts[:,:2]=((pts[:,:2]-(lo+hi)*.5)*fp([2*sw,2*sl])/(hi-lo)).clamp(-fp([sw,sl]),fp([sw,sl]))
        params[0][:len(pts)]=pts@R
        # Two regularized layers of new splats only at the seat perimeter and back junction.
        v=torch.cartesian_prod(torch.linspace(-sw,sw,round(2*sw/.009),device='cuda'),
                              torch.linspace(-sl,sl,round(2*sl/.009),device='cuda'),fp([zt-.012,zb+.012]))
        v=v[(v[:,0].abs()>sw-.045)|(v[:,1].abs()>sl-.087)]
        bridge=v@R;nn=len(bridge)
        params=[torch.cat([a,b],0).contiguous() for a,b in zip(params,[bridge,fp([1,0,0,0]).repeat(nn,1),
                   torch.full_like(bridge,.008),torch.full((nn,),.84,device='cuda')])]
        meta['rim']=nn
    render(d,*params,'K' if contact else 'P')
    meta.update(kept=int(keep.sum()),support_points=n)
    (d/('contact.json' if contact else 'prior.json')).write_text(json.dumps(meta,indent=2,default=float))
    print('FIT',c,meta,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in sys.argv[1:] or ['T10','W116','W118','T11','W117','W101','T12']:run(c.removesuffix('+'),c.endswith('+'))
