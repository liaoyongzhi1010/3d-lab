"""Offline pinned PR-IQA inference. No evaluation images or errors are read here."""
import hashlib, json, os, sys, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
import inference as api

t0 = time.monotonic()
R = Path(os.environ["R"])
protocol = Path(__file__).with_name("protocol.json")
p = json.loads(protocol.read_text())
W = R/"models/priqa"
C = R/"code/priqa"
root = R/"results"/p["camera_trajectory"]/p["scene"]
out = root/"priqa-v1"
out.mkdir(exist_ok=True)
src = root/"source.png"
queries = {"A":root/"A/70.png","V":root/"video/70.png"}
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
hashes = {k:sha(f) for k,f in dict(source=src,**queries).items()}
assert hashes == dict(source="79e0bcc1cf0b2501f264ba0f04a8aaf0f91820b5f49d71796d8d7f93fbec9887",
                      A="a11313bf996e364d3b5df9ed1683c7be91dc8a4e9439a164944b222e626adeb5",
                      V="b4bcf5e7b61efc13b8827c069686079722ea673cc74e5bc2b05f1ca41722f894")
torch.manual_seed(p["seed"])
torch.cuda.reset_peak_memory_stats()
stage = sys.argv[1]
meta = dict(inputs=hashes,protocol=sha(protocol),device=torch.cuda.get_device_name(0),torch=torch.__version__)
def local_hub(repo, name, *args, **kwargs):
    sub, path = {"dinov2_vits14":("dinov2","dinov2_vits14_pretrain.pth"),
                 "loftup_dinov2s":("loftup","loftup.bin")}[name]
    net = hub(str(C/sub), name, source="local", pretrained=False)
    net.load_state_dict(torch.load(W/path,map_location="cpu",weights_only=True),strict=True)
    print(name,"loaded",flush=True)
    return net

if stage == "partial":
    import pr_iqa.partial_map as pm
    from vggt.models.vggt import VGGT
    def local_vggt(*args, **kwargs):
        m = VGGT()
        m.load_state_dict(load_file(W/"vggt.safetensors"),strict=True)
        print("VGGT loaded",flush=True)
        return m
    hub = torch.hub.load
    with patch.object(torch.hub,"load",local_hub),patch.object(VGGT,"from_pretrained",local_vggt):
        metric = pm.FeatureMetric(img_size=224,use_vggt=True,use_loftup=True).cuda().eval()
    with patch.object(pm,"FeatureMetric",lambda **kwargs: metric):
        for k,f in queries.items():
            partial,overlap = api.generate_partial_map(str(f),str(src))
            assert partial.shape==overlap.shape==(1,1,256,256)
            assert torch.isfinite(partial).all() and overlap.any()
            print(k, "overlap",overlap.mean().item(),flush=True)
            np.savez_compressed(out/(k+"_partial.npz"),partial=partial.numpy(),mask=overlap.numpy())
elif stage == "score":
    prior = json.loads((out/"partial.json").read_text())
    assert prior["inputs"]==hashes and prior["protocol"]==sha(protocol)
    model = api.build_priqa(out_channels=1)
    model.load_state_dict(load_file(W/"priqa.safetensors"),strict=True)
    model.cuda().eval()
    def transform(f):
        return api.RGB_TRANSFORM(Image.open(f).convert("RGB"))[None]
    scores = {}
    for k,f in queries.items():
        t = np.load(out/(k+"_partial.npz"))
        # Use raw outputs for across-image comparison, bypass PNG visualization scaling.
        with patch.object(api,"minmax01",lambda a:a):
            a = api.predict_quality_map(model,torch.tensor(t["partial"]),transform(f),
                                        transform(src),torch.tensor(t["mask"]))
        assert a.shape==(256,256) and np.isfinite(a).all() and a.std()>0
        np.save(out/(k+"_raw.npy"),a)
        scores[k] = torch.nn.functional.interpolate(torch.tensor(a)[None,None],size=(320,512),
                        mode="bilinear",align_corners=False)[0,0].numpy()
        print(k, np.percentile(a,[0,5,50,95,100]),flush=True)
    A,V = scores["A"],scores["V"]
    hi = V>=np.median(V)
    better = V>A
    keep = hi & better
    matched = np.zeros_like(keep)
    matched.flat[np.argsort(-V.ravel(),kind="stable")[:keep.sum()]]=True
    np.savez_compressed(out/"frozen.npz",A=A,V=V,keep=keep,high=hi,better=better,matched=matched)
    Image.fromarray(keep.astype("uint8")*255).save(out/"mask.png")
    meta.update(frozen=sha(out/"frozen.npz"),median=float(np.median(V)),coverage=float(keep.mean()))
else:
    raise ValueError(stage)
torch.cuda.synchronize()
meta.update(elapsed_s=time.monotonic()-t0,peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
print(meta,flush=True)
(out/(stage+".json")).write_text(json.dumps(meta,indent=2))
