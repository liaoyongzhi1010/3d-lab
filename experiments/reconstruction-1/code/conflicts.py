"""Post-hoc consistency audit. No mesh, GT shape or measured depth in the test."""
import csv
import numpy as np
import torch
from torch.nn.functional import max_pool2d
from PIL import Image
from pipeline import cameras, LAB

ROOT = LAB / 'results/pilot-v1'
OUT = ROOT / 'report/conflicts'
W = 320


def project(res, extent=0.9, device='cuda'):
    v, k = cameras()
    grid = (2. * (torch.arange(res, device=device) + .5) / res - 1.) * extent
    xyz = torch.cartesian_prod(grid, grid, grid)
    pix = []
    for p in torch.as_tensor(k @ v[:, :3], device=device):
        uvz = xyz @ p[:, :3].T + p[:, 3]
        x, y = (uvz[:, :2] / uvz[:, 2:]).floor().int().T
        ok = (uvz[:, 2] > 0) & (x >= 0) & (x < W) & (y >= 0) & (y < W)
        pix.append(torch.where(ok, y * W + x, W * W))
    return torch.stack(pix)


def expand(m, pad):
    return max_pool2d(m.float(), 2 * pad + 1, stride=1, padding=pad).bool()


def audit(masks, pixels, pad=3, pairs=False):
    """Find foreground pixels unsupported by the other five silhouettes.

    Intersect six expanded cones, then project back with one pixel sampling
    tolerance. A query within 1 px of an original foreground pixel necessarily
    passes its own dilated mask, so only the other five masks constrain support.
    """
    assert pad >= 1
    m = torch.as_tensor(masks, device=pixels.device).bool()
    assert m.shape == (6, W, W) and m.any(dim=(1, 2)).all()
    wide = expand(m, pad)
    hits = torch.stack([torch.cat((f.ravel(), f.new_zeros(1)))[p] for f, p in zip(wide, pixels)])
    occupied = hits.all(0)
    support = torch.zeros((6, W * W + 1), device=m.device, dtype=torch.int32)
    ids = pixels[:, occupied].long()
    support.scatter_reduce_(1, ids, torch.ones_like(ids, dtype=support.dtype), 'amax')
    errors = m & ~expand(support[:, :-1].reshape_as(m), 1)
    if not pairs:
        return errors.cpu().numpy()
    # For each target view, find which of the individual other views
    # can already rule out each pixel by itself.
    rejected = []
    for i, p in enumerate(pixels):
        area = expand(errors[i:i+1], 1)
        use = torch.cat((area.ravel(), area.new_zeros(1)))[p]
        ids = p[use].expand(6, -1).long()
        valid = torch.zeros_like(support)
        valid.scatter_reduce_(1, ids, hits[:, use].int(), 'amax')
        rejected.append(errors[i] & ~expand(valid[:, :-1].reshape_as(m), 1))
    return errors.cpu().numpy(), torch.stack(rejected).cpu().numpy()


def read_masks(folder):
    return np.stack([np.asarray(Image.open(folder / f'view-{i}.png').getchannel('A')) > 127
                     for i in range(6)])

def from_rgb(folder, threshold=12):
    """Separate foreground directly from the grey canvas, including white parts."""
    import cv2
    cv2.setNumThreads(1)
    rgb = np.asarray(Image.open(folder.parent / 'views.png').convert('RGB'))
    tiles = rgb.reshape(3, 320, 2, 320, 3).transpose(0, 2, 1, 3, 4).reshape(6, 320, 320, 3)
    masks = []
    for tile in tiles:
        border = np.concatenate([tile[0], tile[-1], tile[:, 0], tile[:, -1]])
        bg = np.median(border, axis=0).astype(np.int16)
        if np.ptp(bg) > 15 or abs(bg.mean() - 127) > 20:
            raise ValueError(f'Canvas is not grey: {folder} {bg}')
        m = np.max(np.abs(tile.astype(np.int16) - bg), axis=2) > threshold
        _, ids, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        keep = stats[:, -1] >= 64
        keep[0] = False
        masks.append(keep[ids])
    return np.stack(masks)

def run(res, pad, threshold=0):
    OUT.mkdir(exist_ok=True, parents=True)
    pixels = project(res)
    print(torch.cuda.get_device_name(), res, pad, flush=True)
    method = f'rgb{threshold}-' if threshold else ''
    with (OUT / f'conflicts-{method}{res}-{pad}.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('split object arm seed view foreground rejected fraction'.split())
        def record(split, name, arm, seed, masks):
            errors = audit(masks, pixels, pad)
            for i, (m, e) in enumerate(zip(masks, errors), 1):
                writer.writerow([split, name, arm, seed, i, m.sum(), e.sum(), float(e.sum()/m.sum())])
        controls = set()
        for path in sorted(ROOT.glob('*/*/*/*/fusion48/scores.json')):
            split, name, arm, seed = path.relative_to(ROOT).parts[:4]
            if seed not in ('42', '123', '2026') or arm not in ('A', 'B', 'weak', 'profile', 'C'):
                continue
            if (split, name) not in controls:
                with np.load(LAB / 'datasets/pilot-v1' / split / name / 'gt.npz') as gt:
                    record(split, name, 'reference', '-', gt['mask'])
                controls.add((split, name))
            record(split, name, arm, seed, from_rgb(path.parent, threshold) if threshold else read_masks(path.parent))
            f.flush()
    print('complete', len(controls), flush=True)


if __name__ == '__main__':
    import sys
    run(*map(int, sys.argv[1:]))
