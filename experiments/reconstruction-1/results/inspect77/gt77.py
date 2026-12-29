"""CPU-only evaluation GT for the six novel cameras from inspect63/pilot.py.

On the original server, run from the new report directory after sourcing env.sh:
    CUDA_VISIBLE_DEVICES='' "$P" -B gt77.py [H05 X082 X214 ...]

No predicted geometry, reconstructed cameras, or generated RGB enter this script.
Publish each target only after exact source and standard six-view checks.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.setdefault("LAB", "/home/3d-lab"))
REPORT = HERE.parent
BASE = REPORT / "inspect65/bases"
UPSTREAM = REPORT / "chapter47/code/upstream"
sys.path[:0] = [str(UPSTREAM), str(LAB / "chapter3")]
ANGLES = [(90, 0), (270, 0), (115, 12), (190, 15), (305, 0), (40, 0)]
TRAIN = [(30, 30), (90, -20), (150, 30), (210, -20), (270, 30), (330, -20)]
VISIBLE = {"X080": 116, "X082": 118, "X106": 98}
GSO = {
    "X162": "Dino_3",
    "X174": "Melissa_Doug_Cart_Turtle_Block",
    "X206": "TURBOPROP_AIRPLANE_WITH_PILOT",
    "X210": "3D_Dollhouse_TablePurple",
    "X211": "Air_Hogs_Wind_Flyers_Set_Airplane_Red",
    "X212": "Animal_Planet_Foam_2Headed_Dragon",
    "X214": "Breyer_Horse_Of_The_Year_2015",
    "X216": "Diamond_Visions_Scissors_Red",
    "X217": "Pony_C_Clamp_1440",
}
PROCEDURAL = "H01 H02 H04 H05 H13 H14 H15 H19 N04 N10 N12 N15 N18 N24".split()
CASES = PROCEDURAL + list(VISIBLE) + list(GSO)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def camera(angles, size=320):
    fx = (size / 2) / np.tan(np.deg2rad(47.1) / 2)
    K = np.array([[fx, 0, size/2], [0, fx, size/2], [0, 0, 1]], dtype="f")
    for a,h in np.deg2rad(angles):
        v = -np.array([np.cos(h)*np.cos(a), np.cos(h)*np.sin(a), np.sin(h)])
        x = np.cross([0., 0., -1.], v)
        x /= np.linalg.norm(x)
        e = np.eye(4)
        e[:3,:3] = [x, np.cross(v, x), v]
        e[2,3] = 2.
        yield e.astype("f"), K, size


def renderer(i):
    if i in PROCEDURAL:
        import ch42_shapes as shapes
        spec = (shapes.SETS if i[0] == "H" else shapes.specs)[int(i[1:])-1]
        scene, colors = shapes.scene_of(spec)
        def render(e,k,n):
            rgba,z = shapes.cast(scene, colors, e, k, n)
            mask = z > 0
            return np.where(mask[...,None], rgba[...,:3], 127).astype("uint8"), mask
        return render, dict(source="ch42_shapes", spec=spec, code=sha(shapes.__file__))
    if i in VISIBLE:
        import open3d as o3
        import visible31
        scene = o3.t.geometry.RaycastingScene(nthreads=2)
        colors = []
        for mesh,color,_ in visible31.shapes(VISIBLE[i]):
            scene.add_triangles(o3.core.Tensor(np.asarray(mesh.vertices, "f")),
                                o3.core.Tensor(np.asarray(mesh.faces, "uint32")))
            colors.append(color)
        def render(e,k,n):
            y,x = np.mgrid[:n,:n].astype("f")+.5
            q = np.stack([(x-n/2)/k[0,0], (y-n/2)/k[1,1], np.ones_like(x)],-1) @ e[:3,:3]
            origin = -(e[:3,:3].T @ e[:3,3])
            ray = np.concatenate([np.broadcast_to(origin,q.shape),q],-1)
            hits = scene.cast_rays(o3.core.Tensor(ray), nthreads=2)
            mask = np.isfinite(hits["t_hit"].numpy())
            idx = hits["geometry_ids"].numpy()[mask]
            normals = hits["primitive_normals"].numpy()[mask]
            shade = .72+.28*np.maximum(0, normals @ np.array([.5,-.4,.76]))
            out = np.full((n,n,3),127,np.uint8)
            out[mask] = np.clip(np.array(colors)[idx]*shade[:,None],0,255)
            return out,mask
        return render, dict(source="visible31", spec=VISIBLE[i], code=sha(visible31.__file__))
    import render_gso
    folder = LAB / "datasets/gso" / GSO[i]
    obj, tex = folder/"model.obj", folder/"texture.png"
    for p in (obj, tex):
        if not p.is_file():
            raise FileNotFoundError(str(p))
    mesh = render_gso.load_mesh(obj)
    texture = np.asarray(Image.open(tex).convert("RGB"))
    def render(e,k,n):
        _,mask,uv,_,_ = render_gso.render(mesh,e,k,n)
        ij = (np.clip(uv,0,1)*(np.array(texture.shape[1::-1])-1)).round().astype(int)
        out = np.full((n,n,3),127,np.uint8)
        out[mask] = texture[texture.shape[0]-1-ij[:,1],ij[:,0]]
        return out,mask
    return render, dict(source="GSO", spec=GSO[i], code=sha(render_gso.__file__),
                        mesh_sha256=sha(obj), texture_sha256=sha(tex))


def match(label, arr, target):
    if not np.array_equal(arr, target):
        if arr.shape != target.shape:
            raise ValueError(f"{label} shapes {arr.shape} vs {target.shape}")
        d = np.abs(arr.astype("i")-target.astype("i"))
        raise ValueError(f"{label}: {np.count_nonzero(d)} values differ, max {d.max()}, MAE {d.mean():.6g}")


def save(image, path):
    tmp = path.with_suffix(".tmp")
    Image.fromarray(image).save(tmp, format="PNG")
    match(path.name, np.asarray(Image.open(tmp)),image)
    tmp.replace(path)
    return sha(path)


def process(i):
    render, source = renderer(i)
    b = BASE / i
    raw = np.asarray(Image.open(b/"input.png").convert("RGBA"))
    source_rgb, source_mask = render(*next(camera([(0,0)],640)))
    match("source alpha", source_mask, raw[...,3]>127)
    match("source RGB", source_rgb[source_mask], raw[source_mask,:3])
    standard = np.asarray(Image.open(b/"GT.png").convert("RGB"))
    support = np.asarray(Image.open(b/"gt-mask.png").convert("L")) > 0
    for v,cam in enumerate(camera(TRAIN)):
        rgb,mask = render(*cam)
        y,x = v//2*320,v%2*320
        match(f"V{v+1} alpha",mask,support[y:y+320,x:x+320])
        match(f"V{v+1} RGB",rgb,standard[y:y+320,x:x+320])
    rgb,masks = zip(*(render(*cam) for cam in camera(ANGLES)))
    if not all(m.any() for m in masks):
        raise ValueError(f"{i} has an empty novel camera target")
    d = HERE/"gt"/i
    d.mkdir(parents=True,exist_ok=True)
    meta = dict(id=i, asset=source, script=sha(__file__), angles=ANGLES, radius=2.,
                fov=47.1, size=320, background=127,
                input=sha(b/"input.png"), gt=sha(b/"GT.png"), gt_mask=sha(b/"gt-mask.png"),
                source_verified=True, verified_standard_views=6,
                pixels=[int(m.sum()) for m in masks],
                rgb=save(np.hstack(rgb),d/"novel.png"),
                mask=save(np.hstack(masks).astype("uint8")*255,d/"mask.png"))
    temp = d/"meta.tmp"
    temp.write_text(json.dumps(meta,indent=2)+"\n")
    temp.replace(d/"meta.json")
    print("GT_VERIFIED",i,source["source"],meta["pixels"],flush=True)


if __name__ == "__main__":
    todo = sys.argv[1:] or CASES
    if not set(todo) <= set(CASES) or set(TRAIN) & set(ANGLES):
        raise ValueError("unknown subject or repeated camera")
    errors = {}
    for i in todo:
        try:
            process(i)
        except Exception as exc:
            errors[i] = repr(exc)
            traceback.print_exc()
    print("GT_DONE",len(todo)-len(errors),"/",len(todo),"errors",errors,flush=True)
    if errors:
        sys.exit(1)
