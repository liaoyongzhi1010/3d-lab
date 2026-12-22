"""Project conflict regions for figures and render reference views for inspection only."""
import sys
import json
from PIL import Image
import numpy as np
from conflicts import ROOT, LAB, project, from_rgb, read_masks, cameras, audit
from render_gso import load_mesh, render

OUT = ROOT / 'report/conflicts'


def reference(name):
    src = LAB / 'datasets/gso' / name
    scene = load_mesh(src / 'model.obj')
    tex = np.asarray(Image.open(src / 'texture.png').convert('RGB'))
    panels = []
    for v, k in zip(*cameras()):
        _, mask, uv, *_ = render(scene, v, k, 320)
        rgb = np.full((320, 320, 3), 127, np.uint8)
        ij = (np.clip(uv, 0, 1) * (np.array(tex.shape[1::-1])-1)).round().astype(int)
        rgb[mask] = tex[tex.shape[0]-1-ij[:, 1], ij[:, 0]]
        panels.append(rgb)
    return np.vstack([np.hstack(panels[j:j+2]) for j in range(0, 6, 2)])


def inspect(spec, pixels, use_rgb):
    fold, name, seed, arm, tag = spec.split(':')
    report = {}
    for a in ('A', arm):
        src = ROOT / fold / name / a / seed
        m = (from_rgb if use_rgb else read_masks)(src / 'fusion48')
        err, pairs = audit(m, pixels, 3, True)
        data = dict(counts=err.sum((1, 2)).tolist(), pair_counts=pairs.sum((2, 3)).tolist())
        data['foreground'] = m.sum((1, 2)).tolist()
        data['regions'] = []
        for i, e in enumerate(err):
            y, x = np.where(e)
            data['regions'].append([int(x.min()), int(y.min()), int(x.max()), int(y.max())] if len(y) else [])
        print(tag, a, data['counts'], flush=True)
        report[a] = data
        # Scientific mask colors: grey foreground, red infeasible rays, white background.
        colors = np.array([[249, 250, 251], [149, 164, 175], [231, 26, 41]], dtype=np.uint8)
        flat = (m.astype(int) + err).reshape(3, 2, 320, 320).transpose(0, 2, 1, 3).reshape(960, 640)
        Image.fromarray(colors[flat]).save(OUT / f'{tag}-{a}-audit.png')
    (OUT / f'{tag}-audit.json').write_text(json.dumps(report, indent=2))
    Image.fromarray(reference(name)).save(OUT / f'{tag}-ref.jpg', quality=95, subsampling=0)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    pixels = project(int(sys.argv[2]))
    assert sys.argv[1] in ('rgb', 'rembg')
    for spec in sys.argv[3:]:
        inspect(spec, pixels, sys.argv[1] == 'rgb')
