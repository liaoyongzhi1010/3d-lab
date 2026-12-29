"""Local CPU camera-Z and alpha rendering. Requires NumPy and C++17.

    from inspect69.oracle import cameras
    from inspect70.splat import render
    z, alpha = render(path_to_gs_raw_npz, *cameras())

The extension builds once per process in a temporary directory. Pixel centers
are at half-integer coordinates. As in raw.npz, z is zero for alpha <= 0.5.
Pass masked=False to retain expected Z for low-opacity pixels too.
"""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _renderer():
    with tempfile.TemporaryDirectory(prefix='splat70-') as tmp:
        lib = Path(tmp)/'splat.so'
        subprocess.run(['c++', '-std=c++17', '-O3', '-shared', '-fPIC',
                        str(Path(__file__).resolve().with_suffix('.cpp')), '-o', str(lib)],
                       check=True)
        fn = ctypes.CDLL(str(lib)).render_z_alpha
        ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        fn.argtypes = [ctypes.c_int, ctypes.c_int] + [ptr]*8
        fn.restype = None
        return fn


def render_arrays(xyz, rotation, scale, opacity, E, K, *, masked=True):
    """Render an in-memory field, with WXYZ quaternions and world-to-camera E."""
    arrays = tuple(np.ascontiguousarray(x, dtype=np.float32)
                   for x in (xyz, rotation, scale, opacity, E, K))
    xyz, rotation, scale, opacity, E, K = arrays
    n, views = len(xyz), len(E)
    shapes = ((n,3), (n,4), (n,3), (n,), (views,4,4), (views,3,3))
    for a, shape in zip(arrays, shapes):
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f'Expected finite array {shape}, got {a.shape}')
    if (np.any(scale < 0) or np.any((opacity < 0) | (opacity > 1)) or
            np.any((rotation**2).sum(1) < 1e-12) or
            np.any(K[:, [0,1], [0,1]] <= 0)):
        raise ValueError('Invalid scales, opacity, quaternions or focal lengths')
    z = np.empty((views,320,320), dtype=np.float32)
    alpha = np.empty_like(z)
    _renderer()(n, views, *arrays, z, alpha)
    if masked:
        z[alpha <= .5] = 0.
    return z, alpha


def render(path, E, K, *, masked=True):
    """Return (Z, alpha) as float32 arrays of shape (views, 320, 320)."""
    with np.load(path, allow_pickle=False) as fields:
        return render_arrays(fields['xyz'], fields['rotation'], fields['scale'],
                             fields['opacity'], E, K, masked=masked)
