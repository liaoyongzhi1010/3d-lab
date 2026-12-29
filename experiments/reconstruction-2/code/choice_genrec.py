"""One real input + seven requested cameras. No target RGB path or evaluator."""
import csv,os,sys,json,time,hashlib,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
import cv2 as cv
import torch
from genrec.models.geo_model import GeometryModel
from genrec.models.model import GenerativeReconstructionDiffusionModel
from genrec.models.recon_branch import SparseGeometricCrossAttention
from genrec.utils.config import load_experiment_config
from safetensors.torch import load_file
cv.setNumThreads(2)
R=Path(os.environ['R'])
base=R/'results/choice8'
is_extra=os.environ.get('CHOICE_EXTRA')=='1'
srcroot=base/'extra' if is_extra else R/'results/trust7'
hq=srcroot/'hq25' if is_extra else R/'results/hq25'
mem_cap=.46 if is_extra else .59
weights=R/'models/genrec'
seed=123
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
assert revision=='8e6ae6fe1631b46cb6a1dca4d40289eca4ab4513'
def jobs():
    for entry in csv.DictReader((srcroot/'calibration.csv').open()):
        name=entry['name'];key=entry['scene']
        if len(sys.argv)>2 and name not in sys.argv[2:]:continue
        folder=base/name/'genrec';folder.mkdir(parents=True,exist_ok=True)
        p=srcroot/'preflight'/name
        assert sha(p/'source.png')==entry['source_sha']
        path=hq/key/'poses.npz'
        assert sha(path)==entry['input_pose_sha']
        with np.load(p/'calibration.npz') as f:c=dict(f)
        with np.load(path) as f:t=f['T'][c['indices']].astype('f')
        assert np.allclose(np.linalg.inv(t[1:]),c['target_c2w_scene_units'],atol=1.e-5)
        assert np.allclose(t[0],np.eye(4)) and c['indices'][-1]==24
        img=np.asarray(Image.open(p/'source.png').convert('RGB')).copy()
        assert img.shape==(336,616,3)
        yield name,folder,img,c,t,entry

def lockseed():
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.monotonic()

def write_info(path,tic,entry,**kw):
    torch.cuda.synchronize()
    r=dict(entry,seconds=time.monotonic()-tic,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
           peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,seed=seed,commit=revision,
           code_sha=sha(Path(__file__)),**kw)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(r,indent=2))
    tmp.replace(path)
    print(path,'seconds',round(r['seconds'],3),'memory MiB',round(r['peak_reserved_MiB'],1),flush=True)

@torch.inference_mode()
def depth():
    # Run DA3 on one frame only. No dummy target reaches this model.
    start=lockseed()
    net=GeometryModel.from_pretrained(str(weights/'da3')).eval().cuda()
    print('DA3 prepared',time.monotonic()-start,torch.cuda.max_memory_reserved()/2**20)
    for name,folder,img,c,t,entry in jobs():
        path=folder/'depth.json'
        if path.exists():continue
        tic=lockseed()
        print('source depth',name)
        x=torch.from_numpy(img).cuda().float().permute(2,0,1)/255
        x=(x-x.new_tensor([.485,.456,.406])[:,None,None])/x.new_tensor([.229,.224,.225])[:,None,None]
        K=torch.from_numpy(c['K_616'][:1]).cuda().float()[None]
        W=torch.eye(4,device='cuda')[None,None]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=net.model(x[None,None],W,K,[],False)
        z=pred['depth'][0,0].float().cpu().numpy()
        assert z.shape==(336,616) and np.isfinite(z).all() and (z>0).all()
        # Fit ONE scale using the same source-only Z reference as the archived camera trajectory.
        ref_path=R/'results/detail20/init'/entry['scene']/'wide_depth.npy'
        zf=np.load(ref_path)[:,28:-28]
        assert zf.shape==(320,512)
        y,x=np.mgrid[0:320,0:512]
        M=c['common_to_616']
        dz=cv.remap(z,((x+.5)*M[0,0]+M[0,2]-.5).astype('f'),
                    ((y+.5)*M[1,1]+M[1,2]-.5).astype('f'),cv.INTER_LINEAR)
        ok=c['valid']&(zf>.1)&(dz>.1)&np.isfinite(zf)
        assert ok.mean()>.7
        ratio=zf[ok]/dz[ok]
        scale=float(np.median(ratio))
        assert np.isfinite(scale) and scale>0
        np.savez_compressed(folder/'depth.npz',raw=z,aligned=z*scale)
        write_info(path,tic,entry,depth_sha=sha(folder/'depth.npz'),source_ref_sha=sha(ref_path),
                   median_ratio=scale,quantiles=np.quantile(ratio,[.1,.9]).tolist(),pixels=int(ok.sum()))
        del pred

class GeometryOnly(torch.nn.Module):
    batched_forward=GeometryModel.batched_forward
    unproject_depth_to_world_coords=staticmethod(GeometryModel.unproject_depth_to_world_coords)
    render_views_gpu=staticmethod(GeometryModel.render_views_gpu)
class FixedCameras(GenerativeReconstructionDiffusionModel):
    def _create_geometry_model(self,opt):return GeometryOnly()
    def process_geometry(self,*a,**kw):
        with torch.autocast('cuda',enabled=False):
            return super().process_geometry(*a,**kw,precomputed_depths=self.source_z.clone())

def split_attention():
    # Split independent pixel queries. Keep unabridged keys, neighbors and views.
    orig=SparseGeometricCrossAttention.forward
    def split(self,query,source,indices,valid_mask,geo_weights,T_out):
        size=8192
        if query.shape[1]<=size:return orig(self,query,source,indices,valid_mask,geo_weights,T_out)
        seq=[]
        for i in range(0,query.shape[1],size):
            s=slice(i,i+size)
            seq.append(orig(self,query[:,s],source,indices[:,:,s],valid_mask[:,:,s],geo_weights[:,:,s],T_out))
        return torch.cat(seq,dim=1)
    SparseGeometricCrossAttention.forward=split

def build():
    cfg,opt,_=load_experiment_config(Path('configs/re10k.yaml'),['model.num_views=8','model.num_input_views=1'])
    model=FixedCameras(opt,mp_mode='bf16').eval()
    model.load_state_dict(load_file(str(weights/'genrec.safetensors')),strict=True)
    model.image_vae.float()
    if model.depth_vae is not None:model.depth_vae.float()
    assert not model.use_geometry_cache
    return model

@torch.inference_mode()
def generate():
    start=lockseed()
    split_attention()
    model=build().cuda().eval()
    print('GenRec ready',time.monotonic()-start,torch.cuda.max_memory_reserved()/2**20)
    for name,folder,img,c,t,entry in jobs():
        done=folder/'complete.json'
        if done.exists():
            assert json.loads(done.read_text())['output']==sha(folder/'final.png')
            continue
        info=json.loads((folder/'depth.json').read_text())
        assert info['depth_sha']==sha(folder/'depth.npz') and info['source_sha']==entry['source_sha']
        tic=lockseed()
        print('generating',name)
        z=np.load(folder/'depth.npz')['aligned']
        model.source_z=torch.zeros((1,8,336,616),device='cuda')
        model.source_z[0,0]=torch.from_numpy(z)
        rgb=torch.zeros((1,8,336,616,3),dtype=torch.uint8,device='cuda')
        rgb[0,0]=torch.from_numpy(img)
        K=torch.from_numpy(c['K_616'].astype('f'))[None].cuda()
        T=torch.from_numpy(t)[None].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=model.evaluate_with_raw_images(raw_images=rgb,scene_ids=[name],T_in=1,T_out=7,
                gt_extrinsics=T.clone(),gt_intrinsics=K.clone(),source_only_da3=True,depth_filter_thresh=0.05,
                guidance_scale=1.5,num_inference_steps=25)
        assert torch.allclose(out['extrinsics'],T) and torch.allclose(out['intrinsics'],K)
        assert torch.allclose(out['depth'],model.source_z)
        pics=out['imgs'][0].float().permute(0,2,3,1).cpu().numpy()
        assert pics.shape==(7,336,616,3) and np.isfinite(pics).all() and pics[-1].std()>.01
        for i,pic in enumerate(pics):
            Image.fromarray(np.rint(255*pic.clip(0,1)).astype('uint8')).save(folder/f'{i+1:02}.png')
        M=c['common_to_616']
        y,x=np.mgrid[0:320,0:512]
        dx,dy=((x+.5)*M[0,0]+M[0,2]-.5),((y+.5)*M[1,1]+M[1,2]-.5)
        final=cv.remap(pics[-1],dx.astype('f'),dy.astype('f'),cv.INTER_LANCZOS4,borderMode=cv.BORDER_REPLICATE)
        Image.fromarray(np.rint(final.clip(0,1)*255).astype('uint8')).save(folder/'final.png')
        np.save(folder/'valid.npy',c['valid'])
        np.savez(folder/'poses.npz',T=t,K=c['K_616'],K_common=c['K_common'],indices=c['indices'])
        for key in ['coords','coord_norm_min','coord_norm_max','output_warp_masks']:
            if key in out:np.save(folder/(key+'.npy'),out[key].float().cpu().numpy())
        write_info(done,tic,entry,output=sha(folder/'final.png'),depth=info['depth_sha'],
                   num_steps=25,guidance=1.5,depth_filter=0.05,attention_query_chunk=8192,
                   peak_cap=mem_cap,config=sha(Path('configs/re10k.yaml')),source_only=True)
        del out,rgb,T,K,pics
        torch.cuda.empty_cache()

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='check':
        print('inputs', [n[0] for n in jobs()])
        print('model keys verified',len(build().state_dict()))
    else:
        assert mode in ['depth','generate']
        torch.cuda.set_per_process_memory_fraction(mem_cap)
        print(torch.__version__,torch.cuda.get_device_name(0),mode)
        if mode=='depth':depth()
        else:generate()
