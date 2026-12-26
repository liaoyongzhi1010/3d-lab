"""Common fixed-pose renderer. All coordinates use RGB camera axes and edge-origin pixels."""
import sys, time, json, random, subprocess
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from prepare import root, data, cfg, W, H, scenes, gen, held
sys.path.insert(0,str(root/"code/flash3d"))
from models.decoder.gauss_util import focal2fov,getProjectionMatrix,render_predicted
from types import SimpleNamespace
render_cfg=SimpleNamespace(model=SimpleNamespace(renderer_w_pose=True))

def start(stage, minimum):
    while True:
        free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits","-i","0"]))
        if free>=minimum:break
        print("Waiting for memory",free,flush=True)
        time.sleep(60)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    return time.monotonic()

def report(t,path,**extra):
    torch.cuda.synchronize()
    values=dict(seconds=time.monotonic()-t,peak_alloc_MiB=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,**extra)
    path.write_text(json.dumps(values,indent=2))
    print(values,flush=True)

def image(path):
    return torch.tensor(np.array(Image.open(path).convert('RGB')),device="cuda").permute(2,0,1).float()/255.

def save(x,path):
    Image.fromarray((x.detach().clamp(0,1).permute(1,2,0)*255).round().byte().cpu().numpy()).save(path)

def render(pc,K,T):
    fx,fy=focal2fov(K[0,0],W),focal2fov(K[1,1],H)
    P=getProjectionMatrix(.01,100.,fx,fy,2*K[0,2]/W-1,2*K[1,2]/H-1).cuda().T
    V=torch.as_tensor(T,dtype=torch.float32,device="cuda").T
    C=-V[3,:3]@V[:3,:3].T
    return render_predicted(render_cfg,pc,V,V@P,P,C,(fx,fy),(H,W),V.new_full((3,),.5),1)["render"]

def paths(k):
    assert k in scenes
    return data/"prepared"/k,root/"results"/cfg["version"]/k
