"""Single source image monocular-depth fusion. No six-view prediction, labels or GT as input."""
from depth35_core import *
from depth34_refine import transform
from transformers import AutoImageProcessor,AutoModelForDepthEstimation
def fit_inverse(predicted,reference,valid):
    # Fit relative disparity in source pixels with robustly weighted residuals.
    x=predicted[valid];x0=x.mean();xs=x.std().clamp_min(1.e-6)
    x=(x-x0)/xs;y=reference[valid].reciprocal()
    M=torch.stack([x,torch.ones_like(x)],1)
    w=torch.ones_like(x)
    for _ in range(6):
        a,b=torch.linalg.solve((M.T*w)@M+torch.eye(2,device='cuda')*.0001,(M.T*w)@y)
        a=a.clamp_min(0.)
        res=(a*x+b-y).abs()
        w=(1.+(res/(res.median()*2.5+.001))**2).reciprocal()
    robust=((predicted-x0)/xs*a+b).clamp(1/2.8,1/1.2).reciprocal()
    return robust,float(a),float(b)
def fuse(c,tag,g,disp):
    x,q,s,o=g
    v,k=ref_cam(640)
    depth,alpha=raster(g,v,k,640);z=depth[0];a=alpha[0]
    rgb,m=src(c);valid=m&(a>.88)&(z>1.0)&(z<3.)
    assert valid.sum()>300
    target,slope,bias=fit_inverse(disp,z,valid)
    uvz=(x@v[0,:3,:3].T+v[0,:3,3])@k[0].T
    uv=(uvz[:,:2]/uvz[:,2:]).long()
    u,r=uv.clamp(0,639).T
    live=m[r,u]&(uv==uv.clamp(0,639)).all(-1)
    # Correct only the front layer along the source ray, leaving the unobserved back in place.
    vis=torch.exp(-.5*((uvz[:,2]-z[r,u])/.055)**2)*a[r,u]*live
    offset=(target[r,u]-z[r,u]).clamp(-.135,.135)*.72*vis
    center=ft([2,0,0]);ratio=1+offset/uvz[:,2].clamp_min(.2)
    adjusted=center+(x-center)*ratio[:,None]
    # Low-opacity source coverage is supplemented by Gaussians on calibrated input rays only.
    y0,x0=torch.where((a<.60)&m)
    y0,x0=y0[::3],x0[::3]
    dz=target[y0,x0]
    extra=torch.stack([2-dz,(x0+.5-320)*dz/k[0,0,0],(320-y0-.5)*dz/k[0,0,0]],1)
    n=len(extra)
    fields=[torch.cat([prev,cur]).contiguous() for prev,cur in zip([adjusted,q,s*ratio[:,None],o.flatten()],
        [extra,ft([1,0,0,0]).repeat(n,1),ft([.003,.003,.003]).repeat(n,1),.68*(1-a[y0,x0])])]
    project(c,tag,fields,dict(slope=slope,bias=bias,supplement=n,support=int(valid.sum()),mean_shift=float(offset.abs().mean())))
@torch.inference_mode()
def run(c,base,processor,model):
    rgb,m=src(c)
    inp=Image.fromarray((rgb*255).round().byte().cpu().numpy())
    pix=processor(images=inp,return_tensors='pt').pixel_values.cuda()
    disp=model(pixel_values=pix).predicted_depth
    dense=torch.nn.functional.interpolate(disp[:,None],size=(640,640),mode='bicubic',align_corners=False)[0,0]
    np.save(where(c)/'da.npy',dense.cpu().numpy())
    if base=='si':
        g=transform(X/c)
        project(c,'si',g,dict(calibrated=True))
    else:g=field(c,base)
    fuse(c,base+'da',g,dense)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    root=LAB/'checkpoints/depth-anything-v2-small-hf'
    pre=AutoImageProcessor.from_pretrained(root,local_files_only=True)
    model=AutoModelForDepthEstimation.from_pretrained(root,local_files_only=True).eval().cuda()
    for c in sys.argv[2:] or CASES:run(c,sys.argv[1],pre,model)
