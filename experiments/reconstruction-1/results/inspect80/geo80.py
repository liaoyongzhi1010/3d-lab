"""GeoLRM, fixed six-view Zero123++ v1.1 camera adapter.

Upstream alibaba-yuanjing-aigclab/GeoLRM da3f30fb6a52f1833f55bf422726e66670ce935f.
Use the published fp32 inference path. The two custom CUDA ops are evaluated
with torch. No module is trained. Export standard 3DGS PLY, not the upstream
viewer-specific RGB/linear-opacity format. The input has no evaluation images.
"""
from contextlib import contextmanager
from pathlib import Path
import sys
import types
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'vendor/geo'
SCALE = 1.5 / 2.0      # world units only, applied to both camera sets
MODEL_WIDTH = 448


class Rotary3D(nn.Module):
    """A rotary embedding per coordinate, splitting each axis into two halves."""
    def __init__(self, freq=100., F0=1.):
        super().__init__()
        self.base, self.factor = freq, F0

    def forward(self, x, xyz):
        b, n, h, d = x.shape
        assert d % 6 == 0 and x.dtype == torch.float32
        q = d // 6
        bands = torch.arange(q, device=x.device, dtype=x.dtype) / q
        phase = xyz[:, :, None, :, None] * (self.factor / self.base**bands)
        u, v = x.reshape(b, n, h, 3, 2, q).unbind(4)
        c, s = phase.cos(), phase.sin()
        return torch.stack((u*c-v*s, u*s+v*c), 4).reshape_as(x)


class Deformable(nn.Module):
    """Two-level deformable attention, grid_sample with zero padding."""
    def __init__(self, query_dim, value_dim, num_heads, num_levels, num_points, type):
        super().__init__()
        assert type == 'MSDeformableAttention3D'
        self.h, self.l, self.p = num_heads, num_levels, num_points
        self.sampling_offsets = nn.Linear(query_dim, 2*num_heads*num_levels*num_points)
        self.attention_weights = nn.Linear(query_dim, num_heads*num_levels*num_points)
        self.value_proj = nn.Linear(value_dim, query_dim)

    def forward(self, query, value, refs, shapes):
        b, n, d = query.shape
        h, l, p = self.h, self.l, self.p
        assert d % h == 0 and l == len(shapes)
        c = d // h
        v = self.value_proj(value).view(b, -1, h, c)
        offsets = self.sampling_offsets(query).view(b, n, h, l, p, 2)
        weights = self.attention_weights(query).view(b, n, h, l*p).softmax(-1)
        weights = weights.view(b, n, h, l, p)
        grids = refs[:, :, None, None, None, :] + offsets / shapes.flip(1)[None, None, None, :, None]
        out = query.new_zeros(b*h, c, n)
        start = 0
        for i, (ny, nx) in enumerate(shapes.tolist()):
            end = start + ny*nx
            m = v[:, start:end].permute(0, 2, 3, 1).reshape(b*h, c, ny, nx)
            grid = grids[:, :, :, i].transpose(1, 2).reshape(b*h, n, p, 2) * 2 - 1
            w = weights[:, :, :, i].transpose(1, 2).reshape(b*h, 1, n, p)
            # The full [views, heads, channels, queries, points] can exceed 1 GiB.
            for j in range(0, n, 1024):
                k = min(n, j + 1024)
                val = F.grid_sample(m, grid[:, j:k], mode='bilinear',
                                    padding_mode='zeros', align_corners=False)
                out[:, :, j:k].add_((val * w[:, :, j:k]).sum(-1))
            start = end
        assert start == v.shape[1]
        return out.reshape(b, d, n).transpose(1, 2).contiguous()


class MultiCamera(nn.Module):
    def __init__(self, query_dim, dropout, deformable_attention):
        super().__init__()
        self.deformable_attention = Deformable(**deformable_attention)
        self.output_proj = nn.Linear(query_dim, query_dim)
        self.cross_view_weight = nn.Linear(query_dim, 1)

    def forward(self, query, value, reference_points_cam, spatial_shapes, **kwargs):
        assert not self.training and kwargs.get('query_pos') is None
        b, n, d = query.shape
        views = value.shape[1]
        projected = self.deformable_attention(
            query[:, None].expand(-1, views, -1, -1).reshape(b*views, n, d),
            value.flatten(0, 1), reference_points_cam.flatten(0, 1), spatial_shapes
        ).reshape(b, views, n, d)
        w = self.cross_view_weight(projected).softmax(1)
        return query + self.output_proj((projected*w).sum(1))


@contextmanager
def _inference_imports():
    # Isolate optional dependencies during import. Only the upstream float32
    # branch and get_gaussians are used. Never silently invoke a missing op.
    def unused(*args, **kwargs):
        raise RuntimeError("This adapter requires the stock float32 path and gsplat rendering")
    binding = {
        'src.models.decoder.curope3d': dict(cuRoPE3D=Rotary3D),
        'src.models.decoder.deformable_cross_attention': dict(MSDCAWrapper=MultiCamera),
        'flash_attn': dict(flash_attn_qkvpacked_func=unused, flash_attn_func=unused),
        'diff_gaussian_rasterization': dict(GaussianRasterizationSettings=unused,
                                            GaussianRasterizer=unused),
    }
    old = {k: sys.modules.get(k) for k in binding}
    try:
        for key, attrs in binding.items():
            mod = types.ModuleType(key)
            mod.__dict__.update(attrs)
            sys.modules[key] = mod
        yield
    finally:
        for name, previous in old.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def load_model(device='cuda'):
    import yaml
    from transformers import Dinov2Backbone, Dinov2Config
    import torchvision
    sys.path.insert(0, str(SRC))
    with _inference_imports():
        from src.models.geolrm import GeoLRM
        from src.serializers.geo_srl import TransformerSerializer
    cfg = yaml.safe_load((SRC/'configs/geolrm.yaml').read_text())['model_config']['params']
    def init_dino(name):
        assert name == 'facebook/dinov2-base'
        # Both encoders are included in the checkpoint. No secondary download.
        return Dinov2Backbone(Dinov2Config(image_size=518, patch_size=14, hidden_size=768,
            num_hidden_layers=12, num_attention_heads=12, qkv_bias=True, mlp_ratio=4,
            layer_norm_eps=1e-6, layerscale_value=1., drop_path_rate=0.))
    net = nn.Module()
    with patch.object(Dinov2Backbone, 'from_pretrained', staticmethod(init_dino)):
        net.serializer = TransformerSerializer(**cfg['serializer_config']['params'])
        net.lrm_generator = GeoLRM(**cfg['lrm_generator_config']['params'])
    sd = torch.load(ROOT/'weights/geolrm.ckpt', map_location='cpu', weights_only=True)
    sd = sd.get('state_dict', sd)
    used = {k: v for k,v in sd.items() if k.startswith(('serializer.', 'lrm_generator.'))}
    assert used, list(sd)[:5]
    net.load_state_dict(used, strict=True)
    print('GeoLRM strict load:', len(used), 'keys, unused training keys:', len(sd)-len(used),
          flush=True)
    assert not net.serializer.use_bf16 and not net.lrm_generator.use_bf16
    del sd, used
    return net.eval().requires_grad_(False).to(device)


def _write_ply(outpath, g):
    # GeoLRM emits RGB, alpha, linear scale and wxyz. Save SH0, logits and log scale.
    fields = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
              'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    data = torch.cat((g[:, :3], torch.zeros_like(g[:, :3]), (g[:, 11:]-.5)/.28209479177387814,
                      torch.logit(g[:, 3:4], eps=1e-6), g[:, 4:7].log(), g[:, 7:11]), 1)
    assert data.shape[1] == len(fields) and torch.isfinite(data).all()
    header = 'ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % len(g)
    with Path(outpath).open('wb') as f:
        f.write((header + ''.join(f'property float {k}\n' for k in fields)+'end_header\n').encode())
        data.cpu().numpy().astype('<f4', copy=False).tofile(f)


@torch.inference_mode()
def run(model, images, w2c, K, target_w2c, target_K, outpath):
    from gsplat import rasterization
    device = next(model.parameters()).device
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device).contiguous().clone()
    x = tensor(images)
    assert x.shape == (6, 512, 512, 3)
    x = F.interpolate(x.permute(0, 3, 1, 2), (MODEL_WIDTH, MODEL_WIDTH),
                      mode='bicubic', antialias=True, align_corners=False).clamp_(0, 1)
    # The encoder expects OpenGL c2w, normalized intrinsics and z-up world.
    src = tensor(w2c)
    src[:, :3, 3] *= SCALE
    c2w = torch.linalg.inv(src)
    c2w[:, :3, 1:3] *= -1
    normK = tensor(K)
    normK[:, :2, :] /= 512.
    assert torch.allclose(normK[:, :2, 2], torch.full_like(normK[:, :2, 2], .5))
    x, normK, c2w = x[None], normK[None], c2w[None]
    xyzs, valid = model.serializer(x, c2w, normK)
    latents = model.lrm_generator.forward_latents(xyzs, x, normK, c2w)
    g = model.lrm_generator.renderer.get_gaussians(xyzs, latents)[0].float()
    assert g.shape[1] == 14 and torch.isfinite(g).all()
    g = g[(g[:, 3] >= 1/255) & (g[:, 4:7] > 0).all(1)].contiguous()
    assert len(g) > 0
    # gsplat uses OpenCV w2c and pixel intrinsics. Scale only translations.
    view = tensor(target_w2c)
    view[:, :3, 3] *= SCALE
    rgb, alpha, _ = rasterization(means=g[:, :3].contiguous(), scales=g[:, 4:7].contiguous(),
        quats=g[:, 7:11].contiguous(), opacities=g[:, 3].contiguous(),
        colors=g[:, 11:14].contiguous(), viewmats=view, Ks=tensor(target_K),
        width=320, height=320, backgrounds=g.new_full((6, 3), 128/255), packed=False)
    assert torch.isfinite(rgb).all() and torch.isfinite(alpha).all()
    _write_ply(outpath, g)
    return dict(rgb=rgb.clamp(0,1).cpu().numpy(), alpha=alpha[..., 0].clamp(0,1).cpu().numpy(),
                count=len(g), valid_anchors=int(valid.sum().item()), world_scale=SCALE)
