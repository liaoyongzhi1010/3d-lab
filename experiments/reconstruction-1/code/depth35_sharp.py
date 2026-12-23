"""SHARP monocular predictor. Retain only projected object, no reference novel views."""
from depth35_core import *
from sharp.models import PredictorParams,create_predictor
from sharp.utils.gaussians import Gaussians3D,unproject_gaussians
from scipy.spatial.transform import Rotation
@torch.inference_mode()
def predict(c,model):
    tic=time.time()
    rgb,m=src(c)
    w=1536
    f=float(cameras(size=w)[1][0,0,0])
    inp=torch.nn.functional.interpolate(rgb.permute(2,0,1)[None],(w,w),mode='bilinear',align_corners=True)
    out=model(inp,ft([f/w]))
    # For SHARP, u,v in NDC are x/z,y/z. Project first to avoid decomposing the background.
    a=out.mean_vectors[0];o=out.opacities.reshape(-1)
    pix=((a[:,:2]/a[:,2:3]+1)*320).floor().long()
    valid=(pix>=0).all(-1)&(pix<640).all(-1)&(a[:,2]>0)&(o>1/255)
    u,v=pix.clamp(0,639).T
    keep=valid&m[v,u]
    assert keep.sum()>1000
    near,far=torch.quantile(a[keep,2],ft([.025,.975]))
    # Remove very distant scene layers that happen to project inside the input alpha.
    mid=torch.median(a[keep,2]);keep &= (a[:,2]>.5*mid)&(a[:,2]<1.65*mid)
    gauss=Gaussians3D(*[t[:,keep].contiguous() for t in out])
    K=ft([[f,0,w/2,0],[0,f,w/2,0],[0,0,1,0],[0,0,0,1]])
    g=unproject_gaussians(gauss,torch.eye(4,device='cuda'),K,(w,w))
    p=g.mean_vectors[0]
    lo,hi=torch.quantile(p[:,2],ft([.025,.975]))
    scale=float(4/(lo+hi))
    # Coordinate transform from OpenCV optical axes to the calibrated input camera.
    R=ref_cam(640)[0][0,:3,:3]
    xx=(p@R)*scale+ft([2,0,0])
    rr=Rotation.from_matrix(R.T.cpu().numpy())*Rotation.from_quat(g.quaternions[0].cpu().numpy()[:,[1,2,3,0]])
    q=ft(rr.as_quat()[:,[3,0,1,2]].copy())
    params=(xx,q,g.singular_values[0]*scale,g.opacities.reshape(-1))
    # Analytic check of point projections and independent silhouette check in the source view.
    rec=(xx[:,1:]*ft([1,-1])/(2-xx[:,:1]))*(f*640/w)+320
    err=float((rec-(a[keep,:2]/a[keep,2:3]+1)*320).abs().max())
    assert err<.02
    srcz,srca=raster(params,*ref_cam(640),640)
    mask=srca[0]>.5
    score=float((mask&m).sum()/(mask|m).sum())
    meta=dict(scale=scale,depth_bounds=[float(lo),float(hi)],seconds=time.time()-tic,projection_max_px=err,source_iou=score)
    print('CHECK',c,score,err,len(p),flush=True)
    Image.fromarray(np.round(srca[0].cpu().numpy()*255).astype('uint8')).save(where(c)/'sharp-source.png')
    project(c,'sharp',params,meta)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    seed_all(42)
    model=create_predictor(PredictorParams())
    w=LAB/'checkpoints/SHARP/sharp_2572gikvuh.pt'
    model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
    model.cuda().eval()
    for c in sys.argv[1:] or CASES:predict(c,model)
