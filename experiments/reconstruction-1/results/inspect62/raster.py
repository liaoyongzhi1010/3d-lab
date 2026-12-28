"""Render archived pretrained Gaussian clouds without claiming these views are diffusion outputs."""
from project import *
from scipy.spatial.transform import Rotation
@njit(cache=True)
def blend(H,w,h,u,v,invcov,bounds,color,alpha):
    for i in range(len(alpha)):
        if alpha[i]<.005:continue
        a,b,c=invcov[i]
        x1=max(0,int(u[i]-bounds[i]));x2=min(w,int(u[i]+bounds[i])+1)
        y1=max(0,int(v[i]-bounds[i]));y2=min(h,int(v[i]+bounds[i])+1)
        for y in range(y1,y2):
            for x in range(x1,x2):
                if H[y,x,3]<1e-4:continue
                dx=x+.5-u[i];dy=y+.5-v[i]
                t=-.5*(a*dx*dx+2*b*dx*dy+c*dy*dy)
                if t< -7.:continue
                g=min(.999,alpha[i]*math.exp(t))
                wgt=H[y,x,3]*g
                for j in range(3):H[y,x,j]+=wgt*color[i,j]
                H[y,x,3]-=wgt
def render(pts,rot,scale,alpha,color,Rs=E[:6]):
    mats=Rotation.from_quat(rot[:,[1,2,3,0]]).as_matrix().astype('f')*scale[:,None,:]
    C=mats@mats.transpose(0,2,1)
    ans=[]
    for R in Rs:
        xyz=pts@R.T;xyz[:,2]+=2
        u,v=(xyz[:,:2]/xyz[:,2:]*f+160).T
        H=np.zeros((320,320,4),'f');H[:,:,3]=1
        JJ=(np.array(R[:2])[None]-xyz[:,0:2,None]/xyz[:,2:,None]*R[2])*f/xyz[:,2:,None]
        cov=JJ@C@JJ.transpose(0,2,1)
        a,b,c=cov[:,0,0]+.3,cov[:,0,1],cov[:,1,1]+.3
        inv=np.stack([c,-b,a],1)/(a*c-b*b)[:,None]
        radius=3*np.sqrt(a+c)
        order=np.argsort(xyz[:,2])
        blend(H,320,320,*(np.ascontiguousarray(x[order]) for x in [u,v,inv,radius,color,alpha]))
        ans.append(H)
    return np.stack(ans)
def show(ps,col,out):
    q=render(*ps,col)
    rgb=q[:,:,:,:3]+q[:,:,:,3:]*.5
    Image.fromarray(grid(np.clip(rgb*255+.5,0,255).astype('uint8'))).save(out)
if __name__=='__main__':
    import torch
    base=Path('pilot');base.mkdir(exist_ok=True)
    for name in ['W98','W101','T10','T11','T12','W118','W116','W117']:
        d=Path('../depth35')/name
        pts=[x.numpy() for x in torch.load(d/'tre-field.pt',weights_only=True,map_location='cpu')]
        c=torch.load(d/'tre-native.pt',weights_only=True,map_location='cpu')[-1].numpy()
        print(name,*np.percentile(c,[1,50,99]))
        show(pts,np.clip(.5+.28209479177*c,0,1),base/(name+'.png'))
