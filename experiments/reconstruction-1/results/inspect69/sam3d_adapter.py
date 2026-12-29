"""Single-image, offline SAM 3D Objects adapter for the chapter 3 depth input.

Run with locally authorized checkpoints and an activated SAM 3D environment:
    python inspect69/sam3d_adapter.py --repo /path/sam-3d-objects \
        --config /path/checkpoints/hf/pipeline.yaml --ids N24 H19 --stage infer
Then run with the same report/output paths in the original gsplat environment:
    python inspect69/sam3d_adapter.py --ids N24 H19 --stage render
Alternatively use --stage all. Use --remote for the /home/3d-lab layout.
Only consume S.png if sam_meta.json has status=ok and a matching S digest.
No alternative pose is chosen from target views. Absolute object depth is
ambiguous in one view. A good source silhouette does not validate hidden sides.

API and convention references:
https://github.com/facebookresearch/sam-3d-objects/blob/main/notebook/inference.py
https://github.com/facebookresearch/sam-3d-objects/blob/main/sam3d_objects/pipeline/inference_pipeline_pointmap.py
https://pytorch3d.org/docs/cameras
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

if __package__:
    from . import oracle as core
else:
    import oracle as core

require = core.require
HERE = Path(__file__).resolve().parent
SOURCE_E = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [-1, 0, 0, 2], [0, 0, 0, 1]], 'f')
SOURCE_K = core.cameras()[1][0].copy()
SOURCE_K[:2] *= 2  # the source is 640 square
P3D_TO_CV = np.diag([-1., -1., 1.])
CENTRE = SOURCE_E[:3, 3].astype(float)
MIN_IOU = .65  # fixed safety gate for gross misregistration, not a quality score


def source(report, name):
    b = report/'inspect65'/'bases'/name
    info = core.read(b/'diagnosis.json')
    require(info['id'] == name, 'Input ID mismatch')
    core.verify(b/'reference.png', info['reference'])
    with Image.open(core.verify(b/'input.png', info['input'])) as im:
        require(im.size == (640, 640) and im.mode == 'RGBA', 'Expected 640x640 RGBA source')
        data = np.array(im)
    mask = data[..., 3] > 127
    require(mask.any() and not touches_edge(mask), 'Source empty or clipped')
    # Match TGS compositing. The public API multiplies its mask by 255 itself.
    alpha = data[..., 3:].astype('f') / 255
    rgb = np.rint(data[..., :3]*alpha + 255*(1-alpha)).astype('uint8')
    return rgb, mask, dict(id=name, input=info['input'], reference=info['reference'])


def touches_edge(mask):
    return bool(mask[[0, -1]].any() or mask[:, [0, -1]].any())


def checked(g):
    n = len(g['xyz'])
    require(n > 0, 'Empty Gaussian field')
    for key, shape in [('xyz', (n, 3)), ('rotation', (n, 4)), ('scale', (n, 3)), ('opacity', (n,))]:
        require(g[key].shape == shape and np.isfinite(g[key]).all(), 'Invalid field '+key)
    require((g['scale'] > 0).all(), 'Nonpositive Gaussian scales')
    require(g['opacity'].min() >= 0 and 0 < g['opacity'].max() <= 1, 'Invalid opacity')
    require(np.allclose(np.linalg.norm(g['rotation'], axis=1), 1, atol=.01), 'Invalid WXYZ rotations')
    return g


def load_model(repo, config):
    require(repo and config and config.is_file(), 'Provide authorized local --repo and --config pipeline.yaml')
    # A Hub snapshot can use symlinks into the blob cache. The other model
    # files live next to the snapshot path, not next to the underlying blob.
    repo, config = repo.resolve(), config.expanduser().absolute()
    api = repo/'notebook'/'inference.py'
    require(api.is_file() and (repo/'sam3d_objects').is_dir(), 'Missing official SAM 3D Objects checkout')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', GRADIO_ANALYTICS_ENABLED='False')
    sys.path[:0] = [str(api.parent), str(repo)]
    import inference
    import torch
    require(Path(inference.__file__).resolve() == api.resolve(), 'Wrong inference module')
    require(torch.cuda.is_available(), 'SAM 3D Objects requires a CUDA device')
    model = inference.Inference(str(config), compile=False)
    model._pipeline.decode_formats = ['gaussian']
    provenance = dict(config=core.sha(config), config_path=str(config), inference=core.sha(api),
                      torch=str(torch.__version__), device=torch.cuda.get_device_name())
    return model, inference.make_scene, provenance


def infer(engine, dest, rgb, mask, seed, meta):
    import torch
    model, make_scene, provenance = engine

    def array(t):
        return t.detach().float().cpu().numpy().copy()

    def field(gs):
        return checked(dict(xyz=array(gs.get_xyz), rotation=array(gs.get_rotation),
                            scale=array(gs.get_scaling), opacity=array(gs.get_opacity).reshape(-1)))

    with torch.no_grad():
        result = model(rgb, mask, seed=seed)
        pose = {k: array(result[k]).reshape(-1) for k in ('rotation', 'translation', 'scale')}
        q, t, s = pose['rotation'], pose['translation'], pose['scale']
        require(q.shape == (4,) and abs(np.linalg.norm(q)-1) < .01, 'Bad pose quaternion')
        require(t.shape == (3,) and np.isfinite(t).all() and t[2] > 0, 'Bad pose translation')
        require(s.shape == (3,) and np.isfinite(s).all() and s[0] > 0 and (s == s[0]).all(),
                'Expected one positive uniform object scale')
        raw = field(result['gaussian'][0])
        meta.update(model=provenance, seed=seed, pose={k: v.tolist() for k, v in pose.items()},
                    gaussians=len(raw['xyz']), infer_script=core.sha(Path(__file__)))
        np.savez_compressed(dest/'sam_raw.npz', **raw, **{'pose_'+k: v for k, v in pose.items()})
        # The official helper applies the predicted local-to-camera pose, including
        # kernel rotation and scaling. It must be called once, before any centering.
        gs = make_scene(result, in_place=True)
        scene = field(gs)
        require(len(raw['xyz']) == len(scene['xyz']), 'Unexpected change in Gaussian count')
        np.savez_compressed(dest/'sam_camera.npz', **scene)
        meta.update(raw=core.sha(dest/'sam_raw.npz'), camera=core.sha(dest/'sam_camera.npz'))


def world_field(scene, scale, shift):
    """P3D camera -> CV camera -> canonical world. Transform means and covariance."""
    require(np.isfinite(scale) and scale > 0 and np.isfinite(shift).all(), 'Invalid registration')
    cv = scale*(scene['xyz'] @ P3D_TO_CV) + shift
    xyz = (cv-CENTRE) @ SOURCE_E[:3, :3]
    # Left multiply WXYZ by (1,1,-1,-1)/2 for R_source.T @ diag(-1,-1,1).
    a = np.array([[1, -1, 1, 1], [1, 1, 1, -1], [-1, -1, 1, -1], [-1, 1, 1, 1]], 'f') / 2
    q = scene['rotation'] @ a.T
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return checked(dict(xyz=xyz.astype('f'), rotation=q, scale=(scene['scale']*scale).astype('f'),
                        opacity=scene['opacity']))


def raster(g, view, k, width):
    import torch
    from gsplat import rasterization

    def gpu(a):
        return torch.as_tensor(a, device='cuda', dtype=torch.float32).contiguous()

    with torch.no_grad():
        xyz, q, s, o = (gpu(g[j]) for j in ('xyz', 'rotation', 'scale', 'opacity'))
        z, alpha, _ = rasterization(xyz, q, s, o, torch.zeros_like(xyz), gpu(view), gpu(k),
                                    width, width, render_mode='ED', near_plane=.05, far_plane=10.)
        return z[..., 0].cpu().numpy(), alpha[..., 0].cpu().numpy()


def extent(mask):
    y, x = np.nonzero(mask)
    require(len(x) > 0, 'Empty source projection')
    lo, hi = np.percentile(np.stack((x, y), axis=1), [1, 99], axis=0)
    return (lo+hi+1)/2, np.linalg.norm(hi-lo+1)


def register(scene, target, meta, renderer=raster):
    """Keep SAM orientation. Fit a uniform scale and image-plane offset only."""
    z = scene['xyz'][:, 2]
    active = scene['opacity'] > .05
    require(active.any() and (z[active] > 0).mean() >= .99, 'Camera pose behind the lens')
    start = float(2 / np.median(z[active]))
    s, t = start, np.zeros(3)
    centre, size = extent(target)
    meta.update(source_iou_min=MIN_IOU, registration=[], source_view=SOURCE_E.tolist(),
                source_K=SOURCE_K.tolist(), axis='PyTorch3D to OpenCV via diag(-1,-1,1)')
    best = None
    for _ in range(4):
        g = world_field(scene, s, t)
        _, alpha = renderer(g, SOURCE_E[None], SOURCE_K[None], 640)
        require(alpha.shape == (1, 640, 640) and np.isfinite(alpha).all(), 'Bad source alpha')
        projected = alpha[0] > .5
        mid, span = extent(projected)
        iou = float((target & projected).sum() / (target | projected).sum())
        step = dict(scale=s, shift_cv=t.tolist(), source_iou=iou, clipped=touches_edge(projected))
        meta['registration'].append(step)
        if not step['clipped'] and (best is None or iou > best[0]['source_iou']):
            best = (step, g, projected)
        factor = float(np.clip(size/span, .6, 1.7))
        delta = centre-SOURCE_K[:2, 2]-factor*(mid-SOURCE_K[:2, 2])
        if abs(factor-1) < .001 and np.linalg.norm(delta) < .5:
            break
        s *= factor
        t = CENTRE + factor*(t-CENTRE)
        t[:2] += delta * (2 / SOURCE_K[0, 0])
        if not .33 <= s/start <= 3 or np.linalg.norm(t[:2]) > 1:
            break
    require(best is not None, 'Every source projection was clipped')
    meta['fit'] = best[0]
    return best[1], best[2]


def render(dest, mask, meta, renderer=raster):
    core.verify(dest/'sam_raw.npz', meta['raw'])
    with np.load(core.verify(dest/'sam_camera.npz', meta['camera']), allow_pickle=False) as data:
        scene = checked(dict(data))
    g, projected = register(scene, mask, meta, renderer)
    np.savez_compressed(dest/'sam_aligned.npz', **g, source_mask=mask, source_projection=projected)
    meta['aligned'] = core.sha(dest/'sam_aligned.npz')
    require(meta['fit']['source_iou'] >= MIN_IOU, 'Source silhouette fit below threshold')
    view, k = core.cameras()
    z, alpha = renderer(g, view, k, 320)
    require(np.isfinite(z).all() and np.isfinite(alpha).all(), 'Nonfinite depth/alpha')
    support = alpha > .5
    core.check_depth(z, support, 'SAM')
    require(not any(map(touches_edge, support)), 'Clipped target silhouette')
    depth = np.where(support, z, 0.).astype('f')
    pixels, ranges = core.encode(depth, support)
    np.savez_compressed(dest/'S_depth.npz', depth=depth, alpha=alpha, mask=support,
                        angles=core.ANGLES, view=view, K=k)
    meta.update(depth=core.sha(dest/'S_depth.npz'), angles_deg=core.ANGLES, ranges=np.array(ranges).tolist(),
                fg=support.sum(axis=(1, 2)).tolist(), render_script=core.sha(Path(__file__)),
                encoder=core.sha(Path(core.__file__)), mode='ED', alpha_min=.5)
    meta.update(S=core.atomic_png(dest/'S.png', pixels), status='ok')


def save(dest, meta):
    path = dest/'sam_meta.tmp'
    path.write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    path.replace(dest/'sam_meta.json')


def run(name, args, engine):
    rgb, mask, meta = source(args.report, name)
    dest = args.out/name
    if args.stage == 'render':
        old = core.read(dest/'sam_meta.json')
        require(all(old[k] == v for k, v in meta.items()), 'Changed source or reference')
        require(old['status'] in ('inferred', 'render_failed') and not (dest/'S.png').exists(),
                'Expected a saved SAM inference with no previous S.png')
        meta = old
        meta.pop('error', None)
    else:
        dest.mkdir(parents=True, exist_ok=False)
        try:
            infer(engine, dest, rgb, mask, args.seed, meta)
            meta.update(status='inferred')
            save(dest, meta)
        except Exception as exc:
            meta.update(status='infer_failed', error=str(exc))
            save(dest, meta)
            raise
    if args.stage != 'infer':
        try:
            render(dest, mask, meta)
        except Exception as exc:
            meta.update(status='render_failed', error=str(exc))
            raise
        finally:
            save(dest, meta)
    print(name, meta['status'], meta.get('fit', {}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['infer', 'render', 'all'], default='all')
    parser.add_argument('--remote', action='store_true')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--repo', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path, default=HERE/'sam_conditions')
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    args.report = args.report or (Path('/home/3d-lab/results/pilot-v1/report') if args.remote else HERE.parent)
    names = [row['id'] for row in core.read(args.report/'inspect65'/'plan.json')]
    ids = args.ids or names
    require(len(ids) == len(set(ids)) and set(ids) <= set(names), 'Invalid or duplicate input')
    engine = None if args.stage == 'render' else load_model(args.repo, args.config)
    failed = []
    for name in ids:
        try:
            run(name, args, engine)
        except Exception as exc:
            failed.append(name)
            print('FAILED', name, type(exc).__name__, str(exc), file=sys.stderr, flush=True)
    if failed:
        raise SystemExit('Failed cases: '+', '.join(failed))


if __name__ == '__main__':
    main()
