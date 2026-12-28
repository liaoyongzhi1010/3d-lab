"""One fixed 25-frame sweep per known motion, no GT. Hold 20 degrees between synthetic views."""
import sys,json,os
from pathlib import Path
import numpy as np
from PIL import Image
R=Path(os.environ['R'])
base=R/'results/key20'
def listrows(test):
    return [r for r in json.loads(((R/'results/single15/review/cameras.json') if test else base/'dev20.json').read_text()) if r['frame']>0]
def condition(test):
    from key20_data import f,out,project
    from scipy.spatial.transform import Rotation
    import torch
    from pytorch3d.renderer import PointsRasterizationSettings,PointsRasterizer,AlphaCompositor,PointsRenderer
    from pytorch3d.structures import Pointclouds
    from pytorch3d.utils import cameras_from_opencv_projection
    for r in listrows(test):
        k,b,d,a,gen,held=f.paths(r['n'],test)
        assert k==r['scene'] and r['frame']>gen[-1]
        folder=base/k/'sweep'
        if (folder/'A.json').exists():continue
        (folder/'A').mkdir(exist_ok=True,parents=True)
        tick=f.start('points',9000)
        src=f.rgb(out/k/'wide.png')
        z=np.load(out/k/'wide_depth.npy')
        z[:,28:-28]=np.load(b/'depth_layers.npy')[0]
        end=np.array(r['T'])
        C=-end[:3,:3].T@end[:3,3]
        rot=Rotation.from_matrix(end[:3,:3]).as_rotvec()
        lam=np.arange(25)/23.5
        T=np.tile(np.eye(4),(25,1,1))
        T[:,:3,:3]=Rotation.from_rotvec(lam[:,None]*rot).as_matrix()
        T[:,:3,3]=-np.einsum('nij,nj->ni',T[:,:3,:3],lam[:,None]*C)
        K=a['K'][0]+lam[:,None,None]*(np.array(r['K'])-a['K'][0])
        assert np.min(np.linalg.norm(T-end,axis=(1,2)))>1e-4
        np.savez(folder/'poses.npz',trajectory=np.arange(25),timestamps=lam,K=K,T=T)
        (folder/'source.png').write_bytes((b/'source.png').read_bytes())
        y,x=np.mgrid[:320,:568]
        pts=(np.stack((x-28+.5,y+.5,np.ones_like(x)),axis=-1)@np.linalg.inv(K[0]).T)*z[...,None]
        def gpu(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
        cloud=Pointclouds(points=gpu(pts).reshape(1,-1,3),features=gpu(src).reshape(1,-1,3))
        opts=PointsRasterizationSettings(image_size=(320,512),radius=.01,points_per_pixel=10,bin_size=0)
        renderer=PointsRenderer(rasterizer=PointsRasterizer(raster_settings=opts),compositor=AlphaCompositor())
        for j in range(25):
            cam=cameras_from_opencv_projection(gpu(T[j:j+1,:3,:3]),gpu(T[j:j+1,:3,3]),gpu(K[j:j+1]),gpu([[320,512]]))
            render=renderer(cloud,cameras=cam)[0].clamp(0,1)
            if j==0:
                error=float((render-gpu(src[:,28:-28])).abs().mean()*255)
                assert error<12
                render=gpu(src[:,28:-28])
            f.save(render.permute(2,0,1),folder/'A'/f'{j:02}.png')
            if j:
                _,seen,edge=project(src,z,K[0],K[j],T[j])
                np.savez_compressed(folder/f'{j:02}.npz',unseen=~seen&~edge,visible=seen&~edge,edge=edge)
        f.report(tick,folder/'A.json',scene=k,source_error=error,angle=float(np.linalg.norm(rot)*180/np.pi*lam[-1]),seed=123)
if __name__=='__main__':
    op,split=sys.argv[1:3]
    test=split=='test'
    if op=='points':condition(test)
    elif op=='list':
        for r in listrows(test):print(r['scene'])
    else:
        from sweep_engine import generate
        k=sys.argv[3]
        assert k in [r['scene'] for r in listrows(test)]
        generate(k,base/k/'sweep',list(range(25)))

