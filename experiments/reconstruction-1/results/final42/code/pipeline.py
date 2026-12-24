# Replay subset from pipeline.py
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
from functools import lru_cache
def seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
