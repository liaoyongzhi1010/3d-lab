"""Read only C2W matrices, never silhouettes, GT, RGB or evaluation metrics."""
import numpy as np
ANGLES=[(90,0),(270,0),(115,12),(190,15),(305,0),(40,0)]
RIG=[(30,30),(90,-20),(150,30),(210,-20),(270,30),(330,-20)]
def world2cams(angles):
    out=[]
    for az,el in np.deg2rad(angles):
        forward=-np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0.,0.,-1.],forward)
        right/=np.linalg.norm(right)
        e=np.eye(4)
        e[:3,:3]=[right,np.cross(forward,right),forward]
        e[2,3]=2
        out.append(e)
    return np.array(out)
def project(q):
    u,_,vt=np.linalg.svd(q)
    return u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
def residual(q,r):
    return np.degrees(np.arccos(np.clip((np.trace(q@r.T,axis1=1,axis2=2)-1)/2,-1,1)))
def align(camera):
    cam=camera.astype(float)
    target=np.linalg.inv(world2cams(RIG))
    q=target[:,:3,:3]@cam[:,:3,:3].transpose(0,2,1)
    old=project(q.sum(0))
    r=project(q[0])
    for _ in range(8):
        w=1/(1+(residual(q,r)/8)**2)
        r=project((w[:,None,None]*q).sum(0))
    support=int(np.sum(residual(q,r)<=8.))
    if support<3:
        r=project(q[0])
    # Closest point to six camera axes. Keep the first camera orbit at radius 2.
    z=cam[:,:3,2].copy()
    z/=np.linalg.norm(z,axis=1,keepdims=True)
    p=np.eye(3)-z[:,:,None]*z[:,None,:]
    c=np.linalg.lstsq(p.reshape(-1,3),(p@cam[:,:3,3:4]).ravel(),rcond=None)[0]
    scale=2/np.linalg.norm(c-cam[0,:3,3])
    assert np.isfinite(c).all() and .45 < scale < 2.2
    out={}
    for name,rot in [('center',old),('full',r)]:
        t=-scale*(rot@c)
        es=world2cams(ANGLES)
        es[:,:3,3]=(es[:,:3,:3]@t+es[:,:3,3])/scale
        es[:,:3,:3]=es[:,:3,:3]@rot
        out[name]=dict(center=c.tolist(),scale=float(scale),rotation=rot.tolist(),translation=t.tolist(),
             errors=residual(q,rot).tolist(),support=support,fallback=bool(name=='full' and support<3),
             render=np.linalg.inv(es).astype('f'))
    return out,residual(q,old)
