"""Freeze six previously unused GSO IDs by name and prepare CPU-only targets.

On the chapter-3 server, cd inspect77/transfer && source ../env.sh
    "$P" -B assets77.py
The shared catalogue, old datasets and checkpoints are read-only.
The split is deliberate coverage of six structural questions, not a random test.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("LAB", "/home/3d-lab"))
REV = "ee2e4626a191aaea219749b67ff50b07878a9ff3"
CASES = {
    "Q01": ("Schleich_Lion_Action_Figure", "limbs, tail and head direction"),
    "Q02": ("Olive_Kids_Birdie_Sidekick_Backpack", "straps, rear surface and front pocket"),
    "Q03": ("Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White", "side handle and opening"),
    "Q04": ("SPEED_BOAT", "bow and stern orientation"),
    "Q05": ("MINI_FIRE_ENGINE", "cab, rear equipment and attachments"),
    "Q06": ("Cole_Hardware_Hammer_Black", "tool head, shaft and attachment"),
}
SPLIT = "holdout77"
sys.path[:0] = [str(HERE.parent), str(LAB/"chapter3")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def record(path, data):
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(text):
            raise ValueError(f"Refusing to change a frozen record: {path}")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(path)


def freeze():
    catalog = LAB/"datasets/gso/catalog.json"
    data = json.loads(catalog.read_text())
    names = {i["rfilename"].split("/")[1] for i in data["siblings"]
             if i["rfilename"].endswith("/model.obj")}
    old = names & ({p.name for p in catalog.parent.iterdir() if p.is_dir()} |
                   {p.name for p in (LAB/"datasets/pilot-v1").glob("*/*") if p.is_dir()})
    selected = {name for name, _ in CASES.values()}
    if data["sha"] != REV or len(names) != 1030 or len(selected) != 6:
        raise ValueError("Catalogue or fixed split mismatch")
    if selected - (names - old):
        raise ValueError(f"Missing or previously used IDs: {selected - (names-old)}")
    record(HERE/"selection.json", dict(
        revision=REV, catalog_sha256=sha(catalog), catalog_size=len(names),
        excluded=sorted(old), policy="Name-only purposive split before inference. Keep all outcomes.",
        exclusion_scope=["datasets/gso/*/", "datasets/pilot-v1/*/*/"],
        cases=[dict(id=i, object_id=n, focus=f) for i,(n,f) in CASES.items()]))
    print("FROZEN", len(old), "excluded", sha(HERE/"selection.json"), flush=True)


def fetch(i):
    import gso
    name = CASES[i][0]
    hashes = gso.fetch((SPLIT, name))
    return dict(split=SPLIT, object_id=name, obj_sha256=hashes["model.obj"],
                texture_sha256=hashes["texture.png"]), hashes


def prepare(i, row, hashes):
    import numpy as np
    from PIL import Image
    import gt77
    import render_gso
    name, focus = CASES[i]
    render_gso.LAB = HERE
    gt77.LAB = HERE
    gt77.GSO[i] = name
    gt77.HERE = HERE
    gt77.BASE = HERE/"bases"
    render_gso.prepare(row)
    src = HERE/"datasets/pilot-v1"/SPLIT/name
    base = gt77.BASE/i
    base.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src/"input.png", base/"input.png")
    im = Image.open(base/"input.png").convert("RGBA")
    fg = im.crop(im.getchannel("A").point(lambda p: 255 if p > 127 else 0).getbbox())
    size = round(max(fg.size) / .65)
    ref = Image.new("RGBA", (size, size))
    ref.paste(fg, ((size-fg.width)//2, (size-fg.height)//2))
    ref.save(base/"reference.png")
    render, _ = gt77.renderer(i)
    with np.load(src/"gt.npz", allow_pickle=False) as z:
        tiles, masks = zip(*(render(e,k,320) for e,k in zip(z["view"],z["K"])))
        gt77.match("six source-camera masks", np.stack(masks), z["mask"])
    def grid(tiles):
        return np.vstack([np.hstack(tiles[t:t+2]) for t in (0, 2, 4)])
    gt77.save(grid(tiles), base/"GT.png")
    gt77.save(grid(masks).astype("uint8")*255, base/"gt-mask.png")
    gt77.process(i)
    record(base/"source.json", dict(
        id=i, object_id=name, focus=focus, revision=REV, dataset="hugging-3d/gso-objects",
        license="cc-by-4.0", files=hashes, split=SPLIT, selection=sha(HERE/"selection.json"),
        input=sha(base/"input.png"), reference=sha(base/"reference.png"),
        gt=sha(base/"GT.png"), gt_mask=sha(base/"gt-mask.png"),
        camera_az_el=[0,0], angles=gt77.TRAIN, foreground=.65, background=127,
        novel_meta=sha(HERE/"gt"/i/"meta.json"), script=sha(__file__)))
    print("READY", i, name, flush=True)


def main():
    freeze()
    # gso.py derives its destination at import time, so redirect before import.
    os.environ["LAB"] = str(HERE)
    import gso
    os.environ["LAB"] = str(LAB)
    if gso.rev != REV or gso.root != HERE/"datasets/gso":
        raise ValueError("GSO download destination or revision mismatch")
    with ThreadPoolExecutor(3) as pool:
        tasks = {i: pool.submit(fetch, i) for i in CASES}
        for i,task in tasks.items():
            prepare(i, *task.result())
    print("ALL_READY", *CASES, flush=True)


if __name__ == "__main__":
    main()
