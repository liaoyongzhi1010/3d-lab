from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
from PIL import Image
import torch

LAB = Path(os.environ['LAB'])
CKPT = LAB / 'checkpoints'
ANGLES = [(30, 30), (90, -20), (150, 30), (210, -20), (270, 30), (330, -20)]


def cameras(radius=2., size=320, fov=47.1):
    matrices = []
    for az, el in np.deg2rad(ANGLES):
        z = -np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
        x = np.cross([0., 0., -1.], z)
        x /= np.linalg.norm(x)
        r = np.stack([x, np.cross(z, x), z])
        view = np.eye(4)
        view[:3, :3] = r
        view[2, 3] = radius
        matrices.append(view)
    f = size / (2 * np.tan(np.deg2rad(fov) / 2))
    k = np.array([[f, 0, size/2], [0, f, size/2], [0, 0, 1.]])
    return np.array(matrices, np.float32), np.repeat(k[None], 6, axis=0).astype('f')


def encode(depth, mask, shared=False, shift=False):
    if not np.all(mask.any(axis=(1, 2))) or not np.isfinite(depth[mask]).all():
        raise ValueError('Invalid or empty foreground')
    tiles = np.zeros((6, 320, 320, 4), np.uint8)
    for i, (d, m) in enumerate(zip(depth, mask)):
        vals = depth[mask] if shared else d[m]
        lo, hi = vals.min(), vals.max()
        if hi <= lo:
            raise ValueError('Degenerate depth range')
        tiles[i, m, :3] = np.round(255*(d[m]-lo)/(hi-lo)).clip(0,255).astype('uint8')[:, None]
        tiles[i, m, 3] = 255
    if shift:
        tiles = np.roll(tiles, 2, axis=0)
    return Image.fromarray(tiles.reshape(3,2,320,320,4).transpose(0,2,1,3,4).reshape(960,640,4))


@torch.inference_mode()
def predict(a):
    import rembg
    from gsplat import rasterization
    root = LAB/'repos/splatter-image'
    sys.path.insert(0, str(root))
    from scene.gaussian_predictor import GaussianSplatPredictor
    from utils.app_utils import get_source_camera_v2w_rmo_and_quats, set_white_background
    from omegaconf import OmegaConf
    img = Image.open(a.image)
    if img.mode != 'RGBA' or img.getchannel('A').getextrema()[0] == 255:
        img = rembg.remove(img.convert('RGB'), session=rembg.new_session('u2net'))
    bounds = img.getchannel('A').point(lambda p: 255 if p > 127 else 0).getbbox()
    if not bounds:
        raise ValueError('Empty input mask')
    fg = img.crop(bounds)
    n = round(max(fg.size) / a.foreground)
    ref = Image.new('RGBA', (n,n))
    ref.paste(fg, ((n-fg.width)//2, (n-fg.height)//2))
    ref.save(a.out/'reference.png')
    model = GaussianSplatPredictor(OmegaConf.load(root/'gradio_config.yaml'))
    path = CKPT/'splatter-image-multi-category-v1/model_latest.pth'
    # The original checkpoint also serializes OmegaConf metadata. Only load the pinned release.
    if hashlib.sha256(path.read_bytes()).hexdigest() != '9f7aaf451fcbf655dc7ac2e1bd84751153957ac0b75eb7670b489bc88fd22832':
        raise ValueError('Unexpected Splatter Image checkpoint')
    from omegaconf import DictConfig, ListConfig
    from omegaconf.nodes import AnyNode
    from omegaconf.base import ContainerMetadata, Metadata
    from collections import defaultdict
    from typing import Any
    torch.serialization.add_safe_globals([ListConfig, DictConfig, AnyNode, Metadata,
                                          ContainerMetadata, Any, list, dict, int, defaultdict])
    weights = torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(weights['model_state_dict'])
    model.eval().cuda()
    source, q = get_source_camera_v2w_rmo_and_quats()
    rgb = set_white_background(ref).resize((128,128),Image.Resampling.LANCZOS)
    x = torch.from_numpy(np.array(rgb)).permute(2,0,1).cuda().float()/255
    pred = model(x[None,None],source.cuda(),q.cuda(),None,activate_output=True)
    g = {k:v[0].contiguous() for k,v in pred.items()}
    v, k = cameras(a.radius)
    z, alpha, _ = rasterization(g['xyz'],g['rotation'],g['scaling'],g['opacity'].flatten(),
                                torch.zeros_like(g['xyz']),torch.from_numpy(v).cuda(),torch.from_numpy(k).cuda(),
                                320,320,render_mode='ED')
    d = z[...,0].cpu().numpy()
    mask = alpha[...,0].cpu().numpy() > a.alpha
    np.savez_compressed(a.out/'geometry.npz',depth=d,mask=mask,view=v,K=k)
    encode(d,mask).save(a.out/'depth.png')
    return dict(gaussians=len(g['xyz']),pixels=mask.sum(axis=(1,2)).tolist())


@torch.inference_mode()
def generate(a):
    from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler, ControlNetModel
    pipe = DiffusionPipeline.from_pretrained(
        str(CKPT/'zero123plus-v1.1'), custom_pipeline=str(CKPT/'zero123plus-pipeline'),
        torch_dtype=torch.float16,local_files_only=True)
    cond = {}
    if a.arm != 'A':
        data = np.load(a.gt if a.arm == 'C' else a.out/'geometry.npz')
        depth = encode(data['depth'],data['mask'],a.shared,a.shift)
        depth.save(a.dest/'condition.png')
        cond['depth_image'] = depth
        pipe.add_controlnet(ControlNetModel.from_pretrained(str(CKPT/'controlnet-zp11-depth-v1'),
                            torch_dtype=torch.float16,local_files_only=True), conditioning_scale=a.scale)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config,timestep_spacing='trailing')
    pipe.to('cuda')
    pipe.set_progress_bar_config(disable=True)
    seed_all(a.seed)
    image = pipe(Image.open(a.out/'reference.png'),num_inference_steps=a.steps,**cond).images[0]
    assert image.size == (640,960)
    image.save(a.dest/'views.png')
    return dict(size=image.size)


from functools import lru_cache


@lru_cache(None)
def mesh_assets():
    import rembg
    from safetensors.torch import load_file
    from omegaconf import OmegaConf
    root=LAB/'repos/FreeSplatter'
    sys.path.insert(0,str(root))
    from freesplatter.utils.infer_util import instantiate_from_config
    model=instantiate_from_config(OmegaConf.load(root/'configs/freesplatter-object-2dgs.yaml').model)
    model.load_state_dict(load_file(CKPT/'FreeSplatter/freesplatter-object-2dgs.safetensors'))
    return model.eval().cuda(), rembg.new_session('u2net')


@torch.inference_mode()
def mesh(a):
    import cv2
    import rembg
    import trimesh
    from safetensors.torch import load_file
    from omegaconf import OmegaConf
    root=LAB/'repos/FreeSplatter'
    sys.path.insert(0,str(root))
    from freesplatter.utils.infer_util import instantiate_from_config
    from freesplatter.utils.camera_util import normalize_cameras
    from freesplatter.utils.recon_util import get_fibonacci_cameras, rgbd_to_mesh
    cv2.setRNGSeed(a.seed)
    _,session=mesh_assets()
    grid=Image.open(a.dest/'views.png').convert('RGB')
    images, masks = [], []
    for i in range(6):
        x, y = (i%2)*320, (i//2)*320
        img=rembg.remove(grid.crop((x,y,x+320,y+320)),session=session)
        img.save(a.dest/f'view-{i}.png')
        tile=torch.from_numpy(np.array(img.resize((512,512),Image.Resampling.LANCZOS))).float()/255
        rgb,alpha=tile[:,:,:3],tile[:,:,3:]
        images.append((rgb*alpha+(1-alpha)).permute(2,0,1))
        masks.append((alpha>0.5).permute(2,0,1).float())
    images,masks=torch.stack(images).cuda(),torch.stack(masks).cuda()
    model,_=mesh_assets()
    from freesplatter.utils.recon_util import estimate_focal
    # Estimate the shared focal directly from the first view of the same forward pass.
    with torch.autocast('cuda',dtype=torch.float16,enabled=getattr(a,'amp',False)):
        g=model.forward_gaussians(images[None]).float()
    if not torch.isfinite(g).all():
        raise ValueError('Non-finite Gaussian parameters')
    points=g[0,:512*512,:3].reshape(512,512,3)
    first=estimate_focal(points,pp=model.pp.to(images),mask=masks[0])
    cams,focals=model.estimate_poses(images,g,masks=masks,focals=first.reshape(1).repeat(6),pnp_iter=10)
    # The upstream rasterizer ignores all contributions below 1/255.
    g=g[:,torch.sigmoid(g[0,:,3+model.sh_dim])>=1/255].contiguous()
    if not (torch.isfinite(cams).all() and (focals>0).all() and torch.isfinite(focals).all()):
        raise ValueError('Invalid camera estimates')
    np.savez(a.dest/'cameras.npz',c2w=cams.cpu().numpy(),focals=focals.cpu().numpy())
    c=get_fibonacci_cameras(N=a.fusion,radius=2.)
    c,_=normalize_cameras(c,camera_position=torch.tensor([0.,-2.,0.]),camera_system='opencv')
    c=c.cuda()
    relative=torch.linalg.inv(c[:1])@c
    f=focals.mean().item()/512
    k=torch.tensor([f,f,0.5,0.5],device='cuda').repeat(a.fusion,1)
    colors, depths = [], []
    for chunk, intr in zip(relative.split(8),k.split(8)):
        out=model.forward_renderer(g,chunk[None],intr[None])
        colors.append((255*out['image'][0].clamp(0,1).permute(0,2,3,1)).byte().cpu().numpy())
        depths.append(torch.where(out['alpha'][0]>0.01,out['depth'][0],-1.).permute(0,2,3,1).cpu().numpy())
    path=a.dest/'mesh.obj'
    rgbd_to_mesh(np.concatenate(colors),np.concatenate(depths),c.cpu().numpy(),
                 np.degrees(2*np.arctan(0.5/f)),str(path),cam_elev_thr=-90)
    mesh=trimesh.load(path,force='mesh',process=False)
    assert len(mesh.faces)>0 and np.isfinite(mesh.vertices).all()
    return dict(vertices=len(mesh.vertices),faces=len(mesh.faces),focal=f*512)


def seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['predict','generate','mesh'])
    p.add_argument('--image',type=Path,default=LAB/'repos/splatter-image/demo_examples/10_triposr_teapot.png')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=['A','B','C'],default='B')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=36)
    p.add_argument('--scale',type=float,default=0.5)
    p.add_argument('--radius',type=float,default=2.0)
    p.add_argument('--alpha',type=float,default=0.5)
    p.add_argument('--foreground',type=float,default=0.65)
    p.add_argument('--shared',action='store_true')
    p.add_argument('--shift',action='store_true')
    p.add_argument('--gt',type=Path)
    p.add_argument('--fusion',type=int,default=120)
    a=p.parse_args()
    if a.arm=='C' and not a.gt: p.error('C requires --gt with calibrated depth and mask')
    if a.arm!='B' and (a.shared or a.shift): p.error('ablations apply only to B')
    seed_all(a.seed)
    tag = a.arm if a.arm=='A' else f'{a.arm}-s{a.scale}-shared{int(a.shared)}-shift{int(a.shift)}'
    a.dest=a.out if a.stage=='predict' else a.out/f'{tag}-seed{a.seed}-steps{a.steps}'
    a.dest.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    report=globals()[a.stage](a)
    torch.cuda.synchronize()
    report.update(seconds=round(time.monotonic()-start,3),peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                  options=vars(a),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                  input_sha256=hashlib.sha256(a.image.read_bytes()).hexdigest())
    print(json.dumps(report,default=str))
    (a.dest/(a.stage+'.json')).write_text(json.dumps(report,indent=2,default=str)+'\n')


if __name__ == '__main__':
    main()
