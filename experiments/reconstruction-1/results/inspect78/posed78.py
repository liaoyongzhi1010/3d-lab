"""Secondary diagnostic on the eight pre-listed pilot inputs. No GT data in the model."""
import os,time
from guard import unsafe
while unsafe(os.getpid()):time.sleep(1.)
from pathlib import Path
import numpy as np
import torch
import json
from depth_anything_3.utils.geometry import affine_inverse,as_homogeneous
from depth_anything_3.utils.pose_align import batch_align_poses_umeyama
import fields78 as base
from pipeline import cameras
DEST=base.ROOT/'conditioned'
locate0=base.locate

def locate(part,r,a):
    f,m,d=locate0(part,r,a)
    return f,m,DEST/d.relative_to(base.ROOT)

class PoseWrapper:
    def __init__(self,model):
        self.model=model
        model.gs_adapter.register_forward_pre_hook(self.record,with_kwargs=True)
    def record(self,module,args,kw):
        # DA3 learns a displacement from each pixel centre before unprojection.
        assert module.pred_offset_xy and module.pred_offset_depth
        self.offset=kw['raw_gaussians'][0,:,::12,::12,:2].float().clone()
    def __call__(self,image,**kwargs):
        with torch.autocast('cuda',enabled=False):
            e,k=[torch.from_numpy(i).cuda()[None] for i in cameras(size=base.RES)]
            norm=e@affine_inverse(e[:,:1])
            centre=affine_inverse(norm)[...,:3,3]
            norm[...,:3,3]/=torch.median(centre.norm(dim=-1)).clamp(min=.1)
        z=self.model(image,extrinsics=norm,intrinsics=k,**kwargs)
        with torch.autocast('cuda',enabled=False):
            # gs_adapter scales the decoded camera centres and depths internally.
            # Preserve the decoded rig rather than replacing it with the supplied angles.
            pred=as_homogeneous(z.extrinsics).float().clone()
            factor=batch_align_poses_umeyama(norm.float(),pred)[2].clamp(1/3,3)
            pred[...,:3,3]*=factor[:,None,None]
            z.extrinsics=pred
            self.factor=float(factor.item())
            # Reproject the emitted world means into their own camera, before any
            # registration/foreground filtering. Quantify possible coordinate errors.
            means=z.gaussians.means[0].reshape(6,base.RES,base.RES,3)[:,::12,::12].float()
            local=torch.einsum('vij,vhwj->vhwi',pred[0,:,:3,:3],means)+pred[0,:,None,None,:3,3]
            px=torch.einsum('vij,vhwj->vhwi',z.intrinsics[0],local)
            uv=px[...,:2]/px[...,2:3]
            axis=torch.arange(0,base.RES,12,device=means.device)+.5
            grid=torch.stack(torch.meshgrid(axis,axis,indexing='xy'),-1)
            self.displacement=float(self.offset.norm(dim=-1).median().item())
            self.median=float((uv-grid-self.offset).norm(dim=-1).median().item())
            print("ROUNDTRIP",self.factor,self.displacement,self.median,flush=True)
            assert np.isfinite(self.median) and self.median<5, self.median
        return z
if __name__=='__main__':
    base.cv2.setNumThreads(1)
    base.locate=locate
    model=PoseWrapper(base.load_model())
    for key,part,row,a in base.jobs():
        if key not in base.PRIORITY:continue
        out=locate(part,row,a)[2]/(a+'-field.json')
        if out.exists():
            doc=base.read(out)
            if doc.get('mode')=='pose-conditioned':
                assert doc['pilot_script']==base.sha(__file__)
                continue
            raise ValueError('Partial pose diagnostic, check '+str(out))
        base.make(model,key,part,row,a)
        t=base.read(out)
        t.update(mode='pose-conditioned',pilot_script=base.sha(__file__),adapter_scale=model.factor,
                 median_ray_error_px=model.median,offset_px=model.displacement)
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(t,indent=2,allow_nan=False));tmp.replace(out)
    print('PILOT COMPLETE',flush=True)
