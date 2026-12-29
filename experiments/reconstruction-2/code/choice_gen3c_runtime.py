"""Single-device PyTorch execution path for the pinned NVIDIA GEN3C code.

The vendor tree is read-only. Attention is restricted to the published GEN3C
7B single-device, full-attention, sbhd layout. No context-parallel simulation.
"""
import sys
import importlib.util
from pathlib import Path
import torch


def rope(x, angles, tensor_format, fused):
    assert tensor_format == "sbhd" and angles.ndim == 4
    d = angles.shape[-1]
    assert d % 2 == 0 and d <= x.shape[-1]
    theta = angles[:x.shape[0]]
    a, b = x[..., :d].chunk(2, dim=-1)
    rotated = x[..., :d] * theta.cos().to(x.dtype)
    rotated.addcmul_(torch.cat((-b, a), dim=-1), theta.sin().to(x.dtype))
    return rotated if d == x.shape[-1] else torch.cat((rotated, x[..., d:]), dim=-1)


def install_attention(vendor):
    """Use GEN3C's built-in torch SDPA branch with PyTorch RMSNorm and RoPE."""
    path = vendor / "cosmos_predict1/diffusion/module/attention.py"
    name = "cosmos_predict1.diffusion.module.attention"
    assert name not in sys.modules
    src = path.read_text()
    for old, new in (
        ("import transformer_engine as te", ""),
        ("from transformer_engine.pytorch.attention import DotProductAttention, apply_rotary_pos_emb", ""),
        ("te.pytorch.RMSNorm", "torch.nn.RMSNorm"),
        ('backend: str = "transformer_engine"', 'backend: str = "torch"'),
        ('if attn_op:  # use what is given',
         'assert qkv_format == "sbhd" and backend == "torch" and not attn_op\n        if attn_op:'),
    ):
        if src.count(old) != 1:
            raise RuntimeError(f"GEN3C attention API changed: {old}")
        src = src.replace(old, new)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    mod.apply_rotary_pos_emb = rope
    sys.modules[name] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


def load_inference_only(vendor, module_name, exclude):
    """Do not import unused training-only Apex and PEFT in the inference process."""
    path = vendor / (module_name.replace(".", "/") + ".py")
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    src = path.read_text().splitlines()
    new = ["" if line.startswith(exclude) else line for line in src]
    assert len(new) == len(src) and new != src
    exec(compile("\n".join(new), str(path), "exec"), mod.__dict__)
    return mod


def make_model(vendor):
    sys.path.insert(0, str(vendor))
    attention = install_attention(vendor)
    load_inference_only(vendor, "cosmos_predict1.diffusion.model.model_t2w",
                        "from cosmos_predict1.diffusion.training.utils.peft.peft import ")
    iu = load_inference_only(vendor, "cosmos_predict1.diffusion.inference.inference_utils",
                             ("from cosmos_predict1.diffusion.training.models.extend_model import ",
                              "from cosmos_predict1.diffusion.model.model_world_interpolator import "))
    from cosmos_predict1.diffusion.model.model_gen3c import DiffusionGen3CModel
    from cosmos_predict1.diffusion.inference.cache_3d import Cache3D_Buffer
    from cosmos_predict1.utils import misc
    from cosmos_predict1.auxiliary.t5_text_encoder import DummyT5TextEncoder
    from moge.model.v1 import MoGeModel
    # GEN3C disables the text encoder in its fully offloaded single-image example.
    model = iu.load_model_by_config("GEN3C_Cosmos_7B", "cosmos_predict1/diffusion/config/config.py",
                                    DiffusionGen3CModel)
    assert tuple(model.state_shape) == (16, 16, 88, 160)
    assert not (model.config.peft_control and model.config.peft_control.enabled)
    assert model.frame_buffer_max == 2 and model.chunk_size == 121
    orig = iu.non_strict_load_model
    def checked(model, state):
        result = orig(model, state)
        if result.missing_keys or result.incorrect_shapes or result.unexpected_keys:
            raise RuntimeError(str(result)[:1600])
        print("strict parameter load passed", flush=True)
        return result
    iu.non_strict_load_model = checked
    return model, iu, MoGeModel, Cache3D_Buffer, misc, DummyT5TextEncoder


if __name__ == "__main__":
    import os
    root = Path(os.environ["R"])
    os.chdir(root / "code/GEN3C")
    model, iu, MoGe, Cache, misc, T5 = make_model(Path.cwd())
    print("CPU config OK", torch.__version__, model.state_shape)
    # Shape-only test. The vendor constructor places position buffers on CUDA
    # explicitly. Redirect them to meta for this CPU checkpoint inventory only.
    from unittest.mock import patch
    weights = root / "models/gen3c"
    with iu.skip_init_linear(), torch.device("meta"), patch.object(
            torch.Tensor, "cuda", lambda t, *args, **kwargs: t.to("meta")):
        net = model.build_model()
    state = torch.load(weights / "Gen3C-Cosmos-7B/model.pt", map_location="meta",
                       weights_only=True, mmap=True)
    iu.non_strict_load_model(net, state.get("model", state))
    print("DiT parameters", sum(p.numel() for p in net.parameters()))
    for name in ("encoder.jit", "decoder.jit"):
        torch.jit.load(str(weights / "Cosmos-Tokenize1-CV8x8x8-720p" / name), map_location="cpu")
    depth = MoGe.from_pretrained(weights / "moge-vitl/model.pt")
    print("MoGe parameters", sum(p.numel() for p in depth.parameters()))
