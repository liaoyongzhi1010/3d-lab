"""Single-image geometry. No access to GT depth, target RGB, generated RGB or metrics."""
from pathlib import Path
import json, hashlib, os, sys
import numpy as np
from PIL import Image
here=Path(__file__).resolve().parent
project=Path(os.environ.get('CH3_PROJECT',str(here.parent)))
if not (project/'inspect70'/'splat.py').exists():project=Path.home()/'Documents/ChatGPT/3dgs'
sys.path.insert(0,str(project))
from inspect70.splat import render_arrays
from inspect70.common import encode
from inspect69.oracle import cameras
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
E,K=cameras()
e=np.array([[[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]]],'f')
allE=np.concatenate((e,E)); allK=np.concatenate((K[:1],K))
C=np.array([2.,0.,0.],dtype='f')
f=float(K[0,0,0])
root=Path(os.environ.get('THESIS3',str(Path.home()/'thesis'/'第三章')))
PIX=8.0
CAP=.07
PILOT=['H05','X214','X082','N10','X212','X162']

def robust(z,source,mask):
    # positive affine fit with Huber IRLS, shared physical coordinates
    x,y=z[mask].astype(float),source[mask].astype(float)
    X=np.stack([x,np.ones_like(x)],1)
    w=np.ones(len(x))
    for _ in range(6):
        a,b=np.linalg.lstsq(X*w[:,None], y*w, rcond=None)[0]
        r=np.abs(x*a+b-y)
        w=np.sqrt(np.minimum(1,max(.012,1.5*np.median(r))/(r+1e-7)))
    return (a*z+b).astype('f'),[float(a),float(b)]

def box(x,r):
    z=np.pad(x.astype('d'),r).cumsum(0).cumsum(1)
    z=np.pad(z,((1,0),(1,0)))
    k=2*r+1
    return (z[k:,k:]-z[k:,:-k]-z[:-k,k:]+z[:-k,:-k]).astype('f')

def evidence(src,mo,m,local=True):
    # Source-space evidence shared by both arms. Never use target truth.
    fused=mo.mean(0)
    diff=fused-src
    stable=m & (np.abs(mo[0]-mo[1])<.035)
    yes=np.zeros_like(src)
    for dy,dx in [(0,8),(8,0),(0,16),(16,0)]:
        a=(slice(0,320-dy),slice(0,320-dx))
        b=(slice(dy,None),slice(dx,None))
        dg=mo[(slice(None),)+b]-mo[(slice(None),)+a]
        direction=np.sign(dg.mean(0))
        sep=np.minimum(dg[0]*direction,dg[1]*direction)
        ds=(src[b]-src[a])*direction
        valid=stable[a]&stable[b]&(sep>.04)&(ds<.6*sep)
        for idx,sign in [(a,-direction),(b,direction)]:
            yes[idx]+=valid & (diff[idx]*sign>.012)
    # Pool like-signed proposals locally. The average is clipped at each pixel's evidence.
    vote=(yes>0) if local else (stable&(np.abs(diff)>.012))
    step=np.zeros_like(src)
    for s in (-1,1):
        use=vote&(diff*s>0)
        mass=box(use,3); smooth=box(np.minimum(np.abs(diff),CAP)*use,3)/np.maximum(mass,1)
        apply=stable&(mass>=3)&(diff*s>.012)
        step[apply]=s*np.minimum(smooth[apply],np.abs(diff[apply]))
    return step,vote

def visibility(x,z,scale,base):
    # d pixel position / d source camera Z for a displacement along the input ray
    ray=(x-C)/z[:,None]
    jac=[]
    for j,v in enumerate(E):
        q=x@v[:3,:3].T+v[:3,3]; r=ray@v[:3,:3].T
        uv=f*q[:,:2]/q[:,2:]+160
        ii=np.floor(uv).astype(int); u,w=ii.clip(0,319).T
        zz=base[j,w,u]
        valid=((ii>=0)&(ii<320)).all(1)&(zz>0)&(np.abs(zz-q[:,2])<np.clip(2*scale,.035,.085))
        derivative=f*(r[:,:2]*q[:,2:]-q[:,:2]*r[:,2:])/(q[:,2:]**2)
        jac.append(np.where(valid,np.linalg.norm(derivative,axis=1),0))
    return np.sort(np.stack(jac),axis=0)[-2]

def process(i):
    b=project/'inspect69/archive/inspect65/bases'/i
    rec=read(project/'inspect57/gen'/i/'record.json')
    p=next(root.glob(f'07-*/raw/{i}/gs_raw.npz'),None) or next(root.glob(f'02-*/geometry/{i}/gs_raw.npz'))
    assert sha(p)==rec['gs'] and sha(b/'input.png')==rec['input']
    mdir=here/'mono'/i
    mm=read(mdir/'meta.json')
    assert sha(mdir/'z.npz')==mm['sha'] and mm['source']==rec['input']
    out=here/'conditions'/i
    out.mkdir(parents=True,exist_ok=True)
    info=dict(id=i,reference=sha(b/'reference.png'),depth=sha(b/'raw.png'),raw=rec['archive'],gs=rec['gs'],mono=mm['sha'],code=sha(Path(__file__)))
    with np.load(p) as gs:x,q,s,o=[gs[k] for k in ('xyz','rotation','scale','opacity')]
    Z,A=render_arrays(x,q,s,o,allE,allK)
    src=Z[0]
    ref=np.array(Image.open(b/'raw.png').convert('RGBA'))
    replay=encode(Z[1:],A[1:],.5)
    assert np.array_equal(ref[...,3],replay[...,3])
    info['cpu_replay_mae']=float(np.abs(ref[...,0].astype('i')-replay[...,0]).mean())
    mask=np.array(Image.open(b/'input.png').getchannel('A')).reshape(320,2,320,2).mean((1,3))>127.5
    m=mask&(A[0]>.70)
    fits=[robust(z,src,m) for z in np.load(mdir/'z.npz')['z']]
    mo=np.stack([v[0] for v in fits])
    info['affine']=[v[1] for v in fits]
    step,vote=evidence(src,mo,m)
    no_filter,_=evidence(src,mo,m,False)
    if min(t[1][0] for t in fits)<=0:
        step[:]=0
        no_filter[:]=0
    z=2-x[:,0]
    uv=np.floor(160+f*x[:,1:]*np.array([1,-1])/z[:,None]).astype(int)
    a,b0=uv.clip(0,319).T
    radius=np.median(s,axis=1)
    vis=visibility(x,z,radius,Z[1:])
    ok=((uv>=0)&(uv<320)).all(1)&(o>.025)&(np.abs(src[b0,a]-z)<np.clip(2*radius,.035,.085))&(vis>0)
    desire=step[b0,a]*ok
    info.update(evidence_pixels=int(vote.sum()),visible_candidates=int((desire!=0).sum()))
    arrays={'source':src,'mono':np.where(mask,mo.mean(0),0),'evidence':vote,'proposal':step}
    # 2 x 2: local screening on/off, nominal vs per-Gaussian projected sensitivity.
    nominal=np.full_like(z,f/2)
    for arm,gain in [('B',nominal),('P',vis),('U',vis),('G',nominal)]:
        desire=(no_filter if arm in 'UG' else step)[b0,a]*ok
        dz=np.sign(desire)*np.minimum(np.abs(desire),np.minimum(CAP,PIX/np.maximum(gain,1)))
        active=np.flatnonzero(dz)
        for t in (1.,.5,0.):
            lam=1.+t*dz/z
            new_x=x.copy(); new_s=s.copy()
            new_x[active]=C+(x[active]-C)*lam[active,None]
            new_s[active]*=lam[active,None]
            zz,aa=render_arrays(new_x,q,new_s,o,allE,allK) if t and len(active) else (Z,A)
            support_drift=float(np.logical_xor(aa[0]>.5,A[0]>.5).sum()/mask.sum())
            new_loss=np.mean(np.abs((zz[0]-mo.mean(0))[m]))
            old_loss=np.mean(np.abs((src-mo.mean(0))[m]))
            if support_drift<=.002 and new_loss<=old_loss+1e-6:break
        if not t:active=np.empty(0,dtype=int)
        encoded=encode(zz[1:],aa[1:],.5) if len(active) else ref
        img=out/(arm+'.png')
        Image.fromarray(encoded).save(img)
        info[arm]=sha(img)
        info[arm+'_stats']=dict(factor=t,count=len(active),max_delta=float(np.max(np.abs(t*dz))),support_drift=support_drift,
            changed=int(np.any(encoded!=ref,axis=-1).sum()),moved_over_8px=int((np.abs(t*dz*vis)>8.01).sum()))
        np.savez_compressed(out/(arm+'-edit.npz'),index=active,xyz=new_x[active],scale=new_s[active],dz=t*dz[active])
        arrays[dict(P='corrected',B='fixed_step',U='unscreened',G='plain')[arm]]=zz[0]
        np.savez_compressed(out/(arm+'-rays.npz'),depth=zz[1:])
    np.savez_compressed(out/'src.npz',**arrays)
    if (out/'meta.json').exists():
        earlier=read(out/'meta.json')
        assert all(info[k]==earlier[k] for k in ['P','B','U','mono','gs'] if k in earlier)
    (out/'meta.json').write_text(json.dumps(info,ensure_ascii=False,indent=1,allow_nan=False))
    print(i,info['evidence_pixels'],info['visible_candidates'],info['B_stats']['changed'],info['P_stats']['changed'],info['P_stats']['factor'],flush=True)

if __name__=='__main__':
    ids=sys.argv[1:] or [x['id'] for x in read(here/'plan.json')]
    for i in ids:
        if (here/'mono'/i/'meta.json').exists():process(i)
        else:print('pending',i)
