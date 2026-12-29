"""CPU-only geometry/IO checks. These do not exercise SAM or CUDA.

python -B -m unittest inspect69.test_sam3d_adapter
"""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

if __package__:
    from . import sam3d_adapter as adapter
else:
    import sam3d_adapter as adapter


def scene_fixture():
    xyz = np.array([[-.4, .12, 2.], [.25, .08, 2.], [-.15, -.2, 2.], [.38, -.09, 2.]])
    return dict(xyz=xyz, rotation=np.tile([1., 0., 0., 0.], (4, 1)),
                scale=np.tile([.02, .03, .06], (4, 1)), opacity=np.ones(4))


def mock_renderer(g, view, k, width):
    # Project 3D points into each camera and use a filled elliptical silhouette.
    # This intentionally tests the adapter around, not inside, the rasterizer.
    row, col = np.indices((width, width))+.5
    depths, masks = [], []
    for e, intrinsics in zip(view, k):
        points = g['xyz'] @ e[:3, :3].T + e[:3, 3]
        px = points @ intrinsics.T
        xy = px[:, :2]/px[:, 2:]
        x, y = .5*(xy.min(0)+xy.max(0))
        footprint = intrinsics[0, 0]*g['scale'].min()/points[:, 2].mean()
        a, b = np.maximum(footprint, .5*np.ptp(xy, axis=0))
        mask = ((row-y)/b)**2+((col-x)/a)**2 < 1
        masks.append(mask)
        depths.append(np.where(mask, points[:, 2].mean()+(row-y)/width, 0))
    return np.array(depths, 'f'), np.array(masks, 'f')


def source_mask(scene):
    g = adapter.world_field(scene, 1., np.zeros(3))
    _, alpha = mock_renderer(g, adapter.SOURCE_E[None], adapter.SOURCE_K[None], 640)
    return alpha[0] > .5


class Geometry(unittest.TestCase):
    def test_pose_and_quaternion(self):
        s = scene_fixture()
        g = adapter.world_field(s, 1.1, np.array([.1, .2, -.1]))
        cv = g['xyz'] @ adapter.SOURCE_E[:3, :3].T + adapter.CENTRE
        expected = s['xyz']*[-1.1, -1.1, 1.1] + [.1, .2, -.1]
        np.testing.assert_allclose(cv, expected, atol=1e-7)
        w, x, y, z = g['rotation'][0]
        r = np.array([[1-2*y*y-2*z*z, 2*x*y-2*z*w, 2*x*z+2*y*w],
                      [2*x*y+2*z*w, 1-2*x*x-2*z*z, 2*y*z-2*x*w],
                      [2*x*z-2*y*w, 2*y*z+2*x*w, 1-2*x*x-2*y*y]])
        np.testing.assert_allclose(adapter.SOURCE_E[:3, :3] @ r, np.diag([-1, -1, 1]))
        np.testing.assert_allclose(g['scale'], 1.1*s['scale'])

    def test_registration(self):
        s = scene_fixture()
        target = source_mask(s)
        s['xyz'][:, :2] = s['xyz'][:, :2]*.76 + [.05, -.08]
        s['xyz'] *= 3
        meta = {}
        _, projected = adapter.register(s, target, meta, mock_renderer)
        self.assertGreater(meta['fit']['source_iou'], .98)
        self.assertLess((projected ^ target).sum(), .02*target.sum())
        s['xyz'][:, 2] *= -1
        with self.assertRaisesRegex(ValueError, 'behind'):
            adapter.register(s, target, {}, mock_renderer)

    def test_render_and_bad_silhouette(self):
        s = scene_fixture()
        with tempfile.TemporaryDirectory() as base:
            dest = Path(base)
            for name in ['raw', 'camera']:
                np.savez_compressed(dest/('sam_'+name+'.npz'), **s)
            meta = {k: adapter.core.sha(dest/('sam_'+k+'.npz')) for k in ('raw', 'camera')}
            with self.assertRaisesRegex(ValueError, 'below threshold'):
                adapter.render(dest, source_mask(s).T, meta, mock_renderer)
            self.assertFalse((dest/'S.png').exists())
            adapter.render(dest, source_mask(s), meta, mock_renderer)
            self.assertEqual(meta['status'], 'ok')
            self.assertEqual(meta['S'], adapter.core.sha(dest/'S.png'))
            with np.load(dest/'S_depth.npz') as data, Image.open(dest/'S.png') as image:
                self.assertEqual(image.size, (640, 960))
                self.assertEqual(data['depth'].shape, (6, 320, 320))
                np.testing.assert_array_equal(data['angles'], adapter.core.ANGLES)
                np.testing.assert_array_equal(np.asarray(image)[..., 3] > 0,
                                              adapter.core.grid(data['mask'])[..., 0])


if __name__ == '__main__':
    unittest.main()
