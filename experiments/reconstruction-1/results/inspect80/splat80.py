"""SplatAnything (InfiniSplat v3), posed six-view object reconstruction.

Source zju3dv/InfiniSplat 8e8c2f33b7b2e01a77d47e73a8900bb9c86a9488.
Run this backend in its own process because GeoLRM also imports a package
named src. All camera priors are the nominal rig of the six generated images.
Novel camera matrices are used only after prediction, for rasterization.
"""
from functools import partial
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'vendor/inf/InfiniSplat_v3'
RES = 504   # Square, multiple of patch size 14. No extra source images.
FLAGS = [1, 0, 1]   # Nominal poses and rays. No depth input.


def load_model():
    """Use the official strict loaders. Chunk only the per-frame decoders."""
    sys.path[:0] = [str(SRC), str(ROOT / 'pkgssplat')]
    from omegaconf import OmegaConf
    from src.models.models.gaussian_worldmirror import GaussianWorldMirror
    from src.models.models.geometry_worldmirror import GeometryWorldMirror
    from src.utils.checkpoints import load_model_weights
    cfg = OmegaConf.load(SRC / 'configs/inference.yaml').wrapper
    cfg.model.use_gt_camera = True   # release name for supplied extrinsics
    nets = []
    for cls, filename, args in [
        (GeometryWorldMirror, 'worldmirror2.safetensors', {}),
        (GaussianWorldMirror, 'SplatAnything.ckpt',
         dict(**OmegaConf.to_container(cfg.model), decode_chunk_size=1,
              filter_sky_infer=True)),
    ]:
        net = cls(enable_cond=True, **args)
        load_model_weights(net, ROOT / 'weights' / filename)
        nets.append(net.requires_grad_(False).eval().cuda())
    head = nets[0].depth_head
    head.forward = partial(head.forward, frames_chunk_size=1)
    return nets[0], nets[1], float(cfg.infer_opacity_thresh)


def _views(images, w2c, K, masks):
    """Mirror official build_views, with the same U²-Net masks as the baseline."""
    from src.utils.scene_io import preprocess_view
    from src.utils.geometry import colmap_to_opencv_intrinsics
    rgb = np.rint(np.clip(np.asarray(images), 0, 1) * 255).astype(np.uint8)
    assert rgb.shape == (6, 512, 512, 3)
    assert masks is not None and np.shape(masks) == rgb.shape[:3]
    packed = []
    for row, intrinsic, mask in zip(rgb, K, masks):
        # gsplat uses half-pixel centers. WorldMirror uses integer centers.
        calibration = colmap_to_opencv_intrinsics(intrinsic.astype(np.float32))
        # preprocess_view's optional image is nearest-resampled with RGB.
        # Its content here is exclusively the binary foreground segmentation.
        packed.append(preprocess_view(Image.fromarray(row), calibration,
                                     (RES, RES), depthmap=(mask > .5).astype(np.float32)))
    img, intr, fg = [torch.stack(items)[None].cuda() for items in zip(*packed)]
    reference = _anchored_camera(w2c[0], w2c)
    assert torch.all(fg.sum((-1, -2)) > 0)
    views = dict(img=img, camera_intrs=intr,
                 camera_poses=torch.from_numpy(reference[None]).float().cuda())
    return views, fg, reference


def _anchored_camera(first_w2c, w2c):
    """OpenCV c2w in the first input camera's coordinate system."""
    return np.asarray(first_w2c, np.float64) @ np.linalg.inv(np.asarray(w2c, np.float64))


def _render_cameras(first_w2c, reference, exported, target_w2c):
    """Recover only the scalar applied by Gaussian spacing normalization."""
    x = reference[:, :3, 3]
    scale = float((x * exported[:, :3, 3]).sum() / (x * x).sum())
    assert np.isfinite(scale) and scale > 0
    checked = reference.copy()
    checked[:, :3, 3] *= scale
    np.testing.assert_allclose(checked, exported, rtol=1e-5, atol=1e-5)
    novel = _anchored_camera(first_w2c, target_w2c)
    novel[:, :3, 3] *= scale
    return np.linalg.inv(novel), scale


def _write_ply(path, xyz, quat, size, opacity, sh):
    """Vectorized equivalent of save_gs_ply with quantile_threshold=None."""
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2',
             'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    table = torch.cat((xyz, torch.zeros_like(xyz), sh[:, 0, :],
                       torch.logit(opacity[:, None], eps=1.e-6), size.log(), quat), dim=-1)
    assert table.shape == (len(xyz), len(names)) and torch.isfinite(table).all()
    header = 'ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % len(xyz)
    header += ''.join('property float ' + key + '\n' for key in names) + 'end_header\n'
    with Path(path).open('wb') as stream:
        stream.write(header.encode('ascii'))
        table.cpu().numpy().astype('<f4', copy=False).tofile(stream)


@torch.inference_mode()
def run(model, images, w2c, K, target_w2c, target_K, outpath, masks=None):
    from gsplat import rasterization
    teacher, student, opacity_threshold = model
    views, fg, reference = _views(images, w2c, K, masks)
    geometry = teacher(views, cond_flags=FLAGS)
    # In the official exclusion-mask path, zero indicates a valid pixel and
    # minus one an ignored background pixel. No external depth is supplied.
    # Foreground controls spacing statistics and pre-merge filtering only.
    preds = student(dict(views, depthmap=fg - 1.), geometry, cond_flags=FLAGS)
    cloud = preds['splats']
    exported = preds['export_camera_poses'][0].float().cpu().numpy()
    view, scale = _render_cameras(w2c[0], reference, exported, target_w2c)
    valid = cloud['opacities'][0].flatten() >= opacity_threshold
    xyz, quat, size, opacity, sh = [
        cloud[field][0][valid].float().contiguous()
        for field in ('means', 'quats', 'scales', 'opacities', 'sh')]
    opacity = opacity.flatten()
    assert len(xyz) > 0 and sh.shape == (len(xyz), 1, 3)
    assert (size > 0).all() and (quat.norm(dim=1) > 0).all()
    _write_ply(outpath, xyz, quat, size, opacity, sh)
    rgb, alpha, _ = rasterization(
        means=xyz, quats=quat, scales=size, opacities=opacity, colors=sh,
        sh_degree=0, width=320, height=320, packed=False,
        viewmats=torch.tensor(view, device='cuda', dtype=torch.float32).contiguous(),
        Ks=torch.tensor(target_K, device='cuda', dtype=torch.float32).contiguous(),
        backgrounds=xyz.new_full((6, 3), 128/255))
    assert torch.isfinite(rgb).all() and torch.isfinite(alpha).all()
    return dict(rgb=rgb.float().clamp(0, 1).cpu().numpy(),
                alpha=alpha[..., 0].float().clamp(0, 1).cpu().numpy(), count=len(xyz),
                resolution=RES, scale=scale, opacity_threshold=opacity_threshold,
                input_c2w=exported.tolist(), target_w2c=view.tolist())
