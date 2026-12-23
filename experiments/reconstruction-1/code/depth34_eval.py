"""Evaluation only. Use reference images and depth for visibility tests after generation."""
from depth34_prepare import F,CASES,origin,encode,cameras,Image,np,sys,json,sha
import cv2
from four_eval import covisible
def pack(a):
    return a.reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3)
def gt(c):
    d=F/c;img,_=origin(c)
    rgb=np.load(img/'eval_rgb.npy')
    if not (d/'truth.npz').exists():
        import open3d as o3
        from visible31 import shapes
        from track_objects import parts
        sc=o3.t.geometry.RaycastingScene(nthreads=2)
        for t,col,k in (parts if c[0]=='T' else shapes)(int(c[1:])):
            sc.add_triangles(o3.core.Tensor(np.asarray(t.vertices,'f')),o3.core.Tensor(np.asarray(t.faces,'uint32')))
        e,k=cameras();z=[]
        for ee,kk in zip(e,k):
            rays=sc.create_rays_pinhole(o3.core.Tensor(kk),o3.core.Tensor(ee),320,320)
            z.append(sc.cast_rays(rays,nthreads=2)['t_hit'].numpy())
        z=np.array(z);m=np.isfinite(z);z[~m]=0
        assert np.array_equal(m,(rgb!=127).any(-1))
        Image.fromarray(pack(rgb)).save(d/'GT.png')
        encode(z,m).save(d/'GTdepth.png')
        np.savez_compressed(d/'truth.npz',view=e,K=k,mask=m,depth=z)
    with np.load(d/'truth.npz') as f:return rgb,f['mask'],f['depth']
def iou(a,b):return (a&b).sum((1,2))/(a|b).sum((1,2))
def regions(rgb,c):
    r,g,b=rgb.astype('f').transpose(3,0,1,2)
    blue=(b>r+50)&(b>g+32)
    red=(r>g+62)&(r>b+68)&(g<115)
    return blue if c.startswith('T') else red
def ssim(a,b,m):
    # Local luminance SSIM, evaluated at target foreground pixels (11x11 neighbourhood).
    blur=lambda u:cv2.GaussianBlur(u,(11,11),1.5)
    x,y=[cv2.cvtColor(x.astype('f'),cv2.COLOR_RGB2GRAY)/255 for x in (a,b)]
    p,q=blur(x),blur(y)
    s=((2*p*q+.01**2)*(2*(blur(x*y)-p*q)+.03**2))/((p*p+q*q+.01**2)*(blur(x*x)+blur(y*y)-p*p-q*q+.03**2))
    return float(s[m].mean())
def eval_one(c):
    d=F/c;ref,m,z=gt(c);src,dst=covisible(d/'truth.npz')
    info=dict(depth={},views={})
    for tag in ['SI','R','P','K']:
        path=d/('si/geometry.npz' if tag=='SI' else tag+'.npz')
        if not path.exists():continue
        with np.load(path) as p:
            mask=p['mask'];a=p['depth'];both=m&mask
            bias=np.median((a-z)[both])
            info['depth'][tag]=dict(iou=iou(m,mask).tolist(),mae=float(np.abs((a-z)[both]-bias).mean()),coverage=float(both.sum()/m.sum()))
    for p in sorted(d.glob('[ABCDEPQK][0-9]*.png')):
        if not p.stem[1:].isdigit():continue
        x=np.asarray(Image.open(p).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3).astype('f')
        bg=np.median(np.concatenate([x[:,0],x[:,-1],x[:,:,0],x[:,:,-1]],1),axis=1)
        fg=(np.ptp(x,axis=-1)>40)|(np.abs(x-bg[:,None,None,:]).max(-1)>28)
        f=fg.ravel()
        psnr=[];sharp=[]
        for im,r,b in zip(x,ref,m):
            psnr.append(float(-10*np.log10((((im[b]-r[b])/255.)**2).mean())))
            sharp.append(float(np.abs(cv2.Laplacian(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),cv2.CV_32F))[b].mean()))
        info['views'][p.stem]=dict(sha256=sha(p),iou=iou(fg,m).tolist(),fg_psnr=psnr,edge=sharp,part_iou=iou(regions(x,c),regions(ref,c)).tolist(),
            fg_ssim=[ssim(*z) for z in zip(x,ref,m)],
            conflict=float((f[src]^f[dst]).mean()),both=float((f[src]&f[dst]).mean()),area=float(fg.sum()/m.sum()))
    (d/'scores.json').write_text(json.dumps(info,indent=2))
    print(c,*['%s %.3f %.3f %.2f'%(k,v['conflict'],np.mean(v['iou']),np.mean(v['fg_psnr'])) for k,v in info['views'].items() if k.endswith('42')],flush=True)
if __name__=='__main__':
    for c in sys.argv[1:] or CASES:eval_one(c)
