"""Reproject a common 3D point cloud with depth agreement and occlusion checks."""
import json
import numpy as np
from pipeline import cameras


def refine(a):
    # Reuse only scale and shift, not the occupied volume of v1.
    folder=a.out/'fused1'/str(a.seed)
    fits=json.loads((folder/'fuse.json').read_text())['affine']
    with np.load(a.out/'perview1'/str(a.seed)/'proxy.npz') as z:
        mask,rel=z['mask'],z['depth']
    v,k=cameras()
    f=np.array(fits,dtype='f')
    assert (f[:,0]>0).all()
    d=f[:,0,None,None]*rel+f[:,1,None,None]
    clouds=[]
    for valid,z,view,intr in zip(mask,d,v,k):
        y,x=np.where(valid)
        rays=np.column_stack([x+.5,y+.5,np.ones(len(x))])@np.linalg.inv(intr).T
        clouds.append(((rays*z[y,x,None]-view[:3,3])@view[:3,:3]).astype('f'))
    # One world frame. Source IDs let a pixel receive at most one vote per camera.
    points=np.concatenate(clouds)
    camera_id=np.repeat(np.arange(6),list(map(len,clouds)))
    fields=[]
    ratios=[]
    for i,(view,intr) in enumerate(zip(v,k)):
        cam=points@view[:3,:3].T+view[:3,3]
        uvz=cam@intr.T
        u,w=np.floor(uvz[:,:2]/uvz[:,2:]).astype(int).T
        valid=(u>=0)&(u<320)&(w>=0)&(w<320)&(cam[:,2]>0)&(camera_id!=i)
        buf=np.full((6,320*320),np.inf,'f')
        np.minimum.at(buf,(camera_id[valid],w[valid]*320+u[valid]),cam[valid,2])
        reproj=buf.reshape(6,320,320)
        # Discard occluded samples and front floaters. Keep the original estimate
        # when there are no compatible 3D points in any of the other five views.
        delta=reproj-d[i]
        radius=min(.105,.18*float(f[i,0]))
        compatible=np.abs(delta)<radius
        dz=np.where(compatible,delta,0)
        weight=compatible*(1.-(dz/radius)**2)**2
        total=weight.sum(0)
        correction=(weight*dz).sum(0)/(1.+total)
        ratios.append(float((total[mask[i]]>.05).mean()))
        fields.append(np.clip(rel[i]+correction/f[i,0],0,1))
    maps=np.stack(fields)
    assert np.isfinite(maps).all()
    np.savez_compressed(a.dest/'proxy.npz',depth=maps,mask=mask)
    return dict(points=len(points),overlap=ratios,mean_abs_change=float(abs(maps-rel)[mask].mean()))


if __name__=='__main__':
    import sys
    from four_way import runs,record,verify
    from repro_run import guided
    from cup_probe import reconstruct
    stage=sys.argv[1]
    for a in runs(['fused3']):
        if stage=='prepare':
            record(a,'refine',refine)
        elif stage=='generate':
            record(a,'generate',guided)
            verify(a)
        elif stage=='mesh':
            reconstruct(a)
        else:
            raise ValueError(stage)
