"""Run NVIDIA GEN3C on a preregistered source-only trajectory, with no target RGB access.

Usage from the chapter directory, after 'source env.sh':
  CUDA_VISIBLE_DEVICES="" envs/gen3c/runtime/bin/python code/ch4/code/choice_gen3c.py --preflight
  envs/gen3c/runtime/bin/python -u code/ch4/code/choice_gen3c.py 102
The second command is a GPU job; schedule it on its own.
Set CHOICE_EXTRA=1 to use the disjoint extra/choices.json and extra/hq25 input set.
"""
import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

root = Path(os.environ["R"])
vendor = root / "code/GEN3C"
weights = root / "models/gen3c"
seed = 123
nframes = 121
pinned = "db2ffe12ced12ddafcec5e0422ee46ce8520746b"
src_to_model = np.array([[1.25, 0, 0], [0, 1.25, -8], [0, 0, 1.]])
half_pixel = np.array([[1., 0, -.5], [0, 1., -.5], [0, 0, 1.]])
extra = os.environ.get("CHOICE_EXTRA", "0")
if extra not in {"0", "1"}:
    raise ValueError("CHOICE_EXTRA must be 0 or 1")
original = json.loads((root / "results/detail20/choices.json").read_text())
cohort = root / "results/choice8/extra" if extra == "1" else root / "results"
rows = json.loads((cohort / "choices.json").read_text()) if extra == "1" else original
if extra == "1":
    # Both sets write under choice8/<number>. Reject overlapping keys before
    # opening a cache or using an existing final.png for the wrong scene.
    for field in ("n", "scene"):
        ids = {r[field] for r in rows}
        if len(ids) != len(rows) or ids.intersection(r[field] for r in original):
            raise ValueError(f"Extra cohort has duplicate or overlapping {field}")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def calibration(row):
    key = row["scene"]
    source = cohort / "hq25" / key
    record = json.loads((source / "condition.json").read_text())
    assert record["scene"] == key and record["n"] == row["n"]
    image = source / "source.png"
    poses = source / "poses.npz"
    assert record["source_sha"] == sha(image) and record["pose_sha"] == sha(poses)
    assert Image.open(image).size == (1024, 576)
    ref = root / "results/detail20/init" / key / "wide_depth.npy"
    depth = np.load(ref)[:, 28:-28]
    assert depth.shape == (320, 512)
    p = np.load(poses)
    T_end = p["T"][-1]
    assert np.allclose(T_end, row["T"]) and np.allclose(p["center"][-1], row["K"])
    t = np.linspace(0, 1, nframes)
    # Same camera center path and rotation interpolation as hq25_render.
    rv = Rotation.from_matrix(T_end[:3, :3]).as_rotvec()
    center = -T_end[:3, :3].T @ T_end[:3, 3]
    T = np.tile(np.eye(4), (nframes, 1, 1))
    T[:, :3, :3] = Rotation.from_rotvec(t[:, None] * rv).as_matrix()
    T[:, :3, 3] = -np.einsum("nij,nj->ni", T[:, :3, :3], t[:, None] * center)
    K = p["K"][0] + t[:, None, None] * (p["K"][-1] - p["K"][0])
    assert np.allclose(T[::5], p["T"], atol=1e-6) and np.allclose(K[::5], p["K"])
    # GEN3C unprojects integer pixel centers. Our archived cameras use half integers.
    model_K = half_pixel @ src_to_model @ K
    A = src_to_model @ p["B"]
    assert np.allclose(A, [[2.25, 0, 64], [0, 2.25, -8], [0, 0, 1]])
    yy, xx = np.mgrid[0:320, 0:512]
    pixels = np.stack([xx + .5, yy + .5, np.ones_like(xx)]).reshape(3, -1)
    uv = half_pixel @ A @ pixels
    valid = ((uv[0] >= 0) & (uv[0] <= 1279) & (uv[1] >= 0) & (uv[1] <= 703)).reshape(320, 512)
    assert valid[4:316].all() and valid.sum() == 512 * 312
    ray_err = abs(np.linalg.solve(model_K[-1], uv) - np.linalg.solve(p["center"][-1], pixels)).max()
    assert ray_err < 1e-6
    cfg = dict(n=row["n"], scene=key, angle=row["angle"], source_sha=sha(image),
               cohort="extra" if extra == "1" else "original",
               pose_sha=sha(poses), scale_reference_sha=sha(ref), max_ray_error=float(ray_err),
               seed=seed, num_frames=nframes, guidance=1, steps=35, fps=24, width=1280, height=704,
               valid_y_inclusive=[4, 315], vendor_commit=pinned, script_sha=sha(Path(__file__)),
               runtime_sha=sha(Path(__file__).with_name("choice_gen3c_runtime.py")),
               checkpoint="nvidia/GEN3C-Cosmos-7B@9bcfdb4f3924f41376daeadf6200826c12a3bf8e",
               depth_model="Ruicheng/moge-vitl@ad326bfb61facd6c52b5a825bc1e34d7c97d9672",
               tokenizer="nvidia/Cosmos-Tokenize1-CV8x8x8-720p@b6af495317c76f287a4131e9299936b1533f5f9f",
               prompt_encoder="off (official single-GPU example)", geometric_filter=.05,
               foreground_masking=True, attention="torch SDPA, RMSNorm, RoPE", t5=False)
    return image, depth, model_K, T, valid, cfg


def save_json(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def common_frame(video_frame, valid):
    padded = Image.new("RGB", (1280, 720))
    padded.paste(Image.fromarray(video_frame), (0, 8))
    common = np.array(padded.resize((512, 320), Image.Resampling.LANCZOS,
                                     box=(64, 0, 1216, 720)))
    common[~valid] = 0
    return Image.fromarray(common)


def camera_inputs(image, depth_ref, model_K, T, cfg, output, MoGe):
    import torch
    import cv2
    x = cv2.resize(np.array(Image.open(image).convert("RGB")), (1280, 720))
    inp = torch.as_tensor(x, device="cuda", dtype=torch.float32).permute(2, 0, 1) / 255
    moge = MoGe.from_pretrained(weights / "moge-vitl/model.pt").eval().cuda()
    # MoGe's focal shift recovery uses the known full width and the actual fx.
    fov = float(np.degrees(2 * np.arctan2(640., model_K[0, 0, 0])))
    result = moge.infer(inp, fov_x=fov)
    z = result["depth"].float()
    ok = (z > 0) & torch.isfinite(z) & result["mask"].bool()
    valid_depth = torch.where(ok, z, 0).cpu().numpy()
    small = cv2.resize(valid_depth[:, 64:1216], (512, 320), interpolation=cv2.INTER_NEAREST_EXACT)
    overlap = (small > 0) & np.isfinite(depth_ref) & (depth_ref > 0)
    assert overlap.mean() > .10
    ratio = small[overlap] / depth_ref[overlap]
    scale = float(np.median(ratio))
    assert np.isfinite(scale) and scale > 0
    scaled = T.copy()
    scaled[:, :3, 3] *= scale
    cfg.update(fov_x=fov, moge_per_scene_unit=scale, scale_overlap_pixels=int(overlap.sum()),
               scale_ratio_p10_p90=np.percentile(ratio, [10, 90]).tolist())
    np.savez_compressed(output / "cameras.npz", T_scene=T, T_moge=scaled, K_integer=model_K,
                        source_to_model=src_to_model, scale=scale, frame_ids=np.arange(nframes))
    np.save(output / "moge_depth_720.npy", valid_depth)
    rgb = (inp[:, 8:-8] * 2 - 1).unsqueeze(0).contiguous()
    warp_depth = torch.where(ok, z, 1000.)[8:-8].contiguous().view(1, 1, 704, 1280)
    return rgb, warp_depth, torch.tensor(scaled, device="cuda", dtype=torch.float32), \
        torch.tensor(model_K, device="cuda", dtype=torch.float32)


def warp_inputs(rgb, depth, T, K, Cache, output, model):
    import torch
    cache = Cache(frame_buffer_max=model.frame_buffer_max,
                  generator=torch.Generator(device="cuda").manual_seed(seed), noise_aug_strength=0.,
                  input_image=rgb.clone(), input_depth=depth, input_w2c=T[:1], input_intrinsics=K[:1],
                  filter_points_threshold=.05, foreground_masking=True)
    warp, masks = cache.render_cache(T[None], K[None])
    assert list(warp.shape) == [1, 121, 1, 3, 704, 1280]
    w0, seen = warp[0, 0, 0], masks[0, 0, 0, 0] > .5
    mae = float((w0 - rgb[0]).abs()[:, seen].mean().item() * 127.5)
    assert seen.float().mean().item() > .10 and mae < 8., mae
    target = ((warp[0, -1, 0].permute(1, 2, 0) + 1.) * 127.5).clamp(0, 255).byte().cpu().numpy()
    Image.fromarray(target).save(output / "warp_120.png")
    np.save(output / "warp_mask_120.npy", masks[0, -1, 0, 0].cpu().numpy())
    return warp, masks, mae


def atomic_torch_save(tensor, path):
    import torch
    part = path.with_suffix(".partial")
    torch.save(tensor, part)
    part.replace(path)


def run(row, image, depth_ref, K, T, valid, cfg, output, stage):
    started = time.monotonic()
    out_cfg = output / "config.json"
    latent_file = output / "sample.pt"
    enc_file = output / "encoded.pt"
    if (output / "final.png").exists():
        print("already generated", output)
        return
    if out_cfg.exists():
        old = json.loads(out_cfg.read_text())
        for key in ("n", "source_sha", "pose_sha", "scale_reference_sha", "seed", "num_frames",
                    "steps", "vendor_commit", "checkpoint", "depth_model", "tokenizer"):
            if old[key] != cfg[key]:
                raise RuntimeError(f"refusing to mix cached inputs: {key}")
        cfg = {**old, **cfg}
    cfg.setdefault("stages", [])
    cfg["status"] = "starting"
    np.save(output / "valid.npy", valid)
    save_json(out_cfg, cfg)
    import torch
    from choice_gen3c_runtime import make_model
    from torch.nn.attention import sdpa_kernel, SDPBackend
    os.chdir(vendor)
    model, iu, MoGe, Cache, misc, T5 = make_model(vendor)
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0).endswith("A6000")
    assert torch.cuda.is_bf16_supported()
    cfg.update(torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(0),
               cuda_version=str(torch.version.cuda))
    misc.set_random_seed(seed)

    def mark(name):
        torch.cuda.synchronize()
        elapsed = time.monotonic()
        rec = dict(phase=name, seconds=round(elapsed - mark.since, 2),
                   peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20),
                   peak_reserved_MiB=round(torch.cuda.max_memory_reserved() / 2**20))
        cfg["stages"].append(rec)
        cfg.update(status=name, elapsed_s=round(sum(r["seconds"] for r in cfg["stages"]), 2),
                   peak_allocated_MiB=max(r["peak_allocated_MiB"] for r in cfg["stages"]),
                   peak_reserved_MiB=max(r["peak_reserved_MiB"] for r in cfg["stages"]))
        save_json(out_cfg, cfg)
        print(json.dumps(rec), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mark.since = elapsed

    mark.since = started
    torch.cuda.reset_peak_memory_stats()
    if not (enc_file.exists() or latent_file.exists()):
        rgb, depth, extr, intr = camera_inputs(image, depth_ref, K, T, cfg, output, MoGe)
        mark("moge")
        warp, masks, mae = warp_inputs(rgb, depth, extr, intr, Cache, output, model)
        del depth, extr, intr
        cfg.update(source_warp_mae_255=mae, warp_120_coverage=float(masks[0, -1].mean()))
        mark("warp")
        if stage == "warp":
            return
        iu.load_tokenizer_model(model, str(weights / "Cosmos-Tokenize1-CV8x8x8-720p"))
        cond = iu.get_condition_latent(model, rgb.unsqueeze(2), 1, model.state_shape)
        del rgb
        mark("source_encode")
        # Encode the exact full-length warps before loading the denoiser.
        pose = model.encode_warped_frames(warp, masks, model.tensor_kwargs["dtype"])
        assert torch.isfinite(pose).all() and torch.isfinite(cond).all()
        del warp, masks
        atomic_torch_save(dict(cond=cond.cpu(), pose=pose.cpu()), enc_file)
        mark("warp_encode")
    elif stage == "warp":
        return
    elif not latent_file.exists():
        inputs = torch.load(enc_file, map_location="cpu", weights_only=True)
        cond, pose = inputs["cond"].cuda(), inputs["pose"].cuda()
    if stage == "encode":
        return
    if model.tokenizer is None:
        iu.load_tokenizer_model(model, str(weights / "Cosmos-Tokenize1-CV8x8x8-720p"))
    if not latent_file.exists():
        iu.load_network_model(model, str(weights / "Gen3C-Cosmos-7B/model.pt"))
        model.eval()
        mark("dit_load")
        prompt, _ = T5("cuda").encode_prompts([""])
        batch, shape = iu.get_video_batch(model, prompt, prompt.clone(), 704, 1280, 24, nframes)
        assert shape == model.state_shape
        batch.update(condition_state=None, condition_state_mask=None)
        model.encode_warped_frames = lambda *a, **kw: pose
        count = [0]
        def progress(*args):
            count[0] += 1
            if count[0] == 1 or count[0] % 10 == 0:
                print("DiT evaluations", count[0], "elapsed", round(time.monotonic() - mark.since, 2), flush=True)
        handle = model.net.register_forward_hook(progress)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            sample = iu.generate_world_from_video(
                model=model, state_shape=model.state_shape, is_negative_prompt=True, data_batch=batch,
                guidance=1, num_steps=35, seed=seed, condition_latent=cond, num_input_frames=1)
        handle.remove()
        assert torch.isfinite(sample).all()
        atomic_torch_save(sample.cpu(), latent_file)
        cfg["dit_evaluations"] = count[0]
        model.model = None
        del batch, cond, pose
        mark("denoise")
    else:
        sample = torch.load(latent_file, map_location="cuda", weights_only=True)
    decoded = model.decode(sample)
    assert decoded.shape == (1, 3, 121, 704, 1280)
    video = ((1. + decoded[0]).clamp(0, 2) * 127.5).permute(1, 2, 3, 0).byte().cpu().numpy()
    del decoded, sample
    model.tokenizer = None
    mark("decode")
    # Archive all frames losslessly before creating any preview.
    with (output / "frames.tmp").open("wb") as f:
        np.save(f, video)
    (output / "frames.tmp").replace(output / "frames.npy")
    Image.fromarray(video[-1]).save(output / "final_native.png")
    common_frame(video[-1], valid).save(output / "final.partial.png")
    cfg["final_sha"] = sha(output / "final.partial.png")
    mark("complete")
    (output / "final.partial.png").replace(output / "final.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("n", type=int, nargs="?")
    cli.add_argument("--preflight", action="store_true")
    cli.add_argument("--stage", choices=["warp", "encode", "full"], default="full")
    args = cli.parse_args()
    assert subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip() == pinned
    selected = [r for r in rows if args.n is None or r["n"] == args.n]
    assert selected and (args.preflight or len(selected) == 1)
    for row in selected:
        image, depth, K, T, valid, cfg = calibration(row)
        print("camera", row["n"], cfg["max_ray_error"], int(valid.sum()), flush=True)
        if args.preflight:
            continue
        import torch
        output = root / "results/choice8" / f"{row['n']:03d}" / "gen3c"
        output.mkdir(parents=True, exist_ok=True)
        with (output / "run.lock").open("a") as lock, torch.no_grad():
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(row, image, depth, K, T, valid, cfg, output, args.stage)
