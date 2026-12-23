"""Unconditioned-by-depth Zero123++ v1.1. Exact segmentation/crop used by each run is archived.
Run on the experiment machine or supply --checkpoints and the archived input directory.
Existing outputs are read only. Predictions are stored in a distinct replay directory."""
from pathlib import Path
import argparse,os,sys,json,random,hashlib,platform,time
from importlib.metadata import version
import numpy as np
from PIL import Image
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(root):
    import torch
    from diffusers import DiffusionPipeline,EulerAncestralDiscreteScheduler
    m=DiffusionPipeline.from_pretrained(str(root/'zero123plus-v1.1'),custom_pipeline=str(root/'zero123plus-pipeline'),local_files_only=True,torch_dtype=torch.float16)
    m.scheduler=EulerAncestralDiscreteScheduler.from_config(m.scheduler.config,timestep_spacing='trailing')
    m.set_progress_bar_config(disable=True)
    assert 'controlnet' not in m.components or m.components['controlnet'] is None
    return m.to('cuda')
def split(p,d):
    im=Image.open(p);assert im.size==(640,960)
    for i in range(6):
        x,y=(i%2)*320,(i//2)*320
        im.crop((x,y,x+320,y+320)).save(d/f'V{i+1}.png')
def go(pipe,d,dst,seed,steps):
    import torch
    ref=d/'reference.png'
    assert (d/'input.png').is_file() and ref.is_file()
    if (d/'record.json').exists():
        meta=json.loads((d/'record.json').read_text())
        for k,p in [('reference',ref),('source',d/'input.png'),('sha',d/'views.png')]:
            if k in meta:assert meta[k]==sha(p),p
    dst.mkdir(exist_ok=True,parents=True)
    pred=dst/'views.png';rec=dst/'record.json'
    if rec.exists():
        r=json.loads(rec.read_text())
        assert r['seed']==seed and r['reference']==sha(ref) and r['sha']==sha(pred)
        print('cached',d.name,seed,flush=True);return
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    tic=time.time()
    with torch.inference_mode():im=pipe(Image.open(ref),num_inference_steps=steps).images[0]
    im.save(pred);split(pred,dst)
    r=dict(ID=d.name,seed=seed,steps=steps,model='zero123plus-v1.1',precision='float16',depth_control=False,
      scheduler=type(pipe.scheduler).__name__,spacing='trailing',sha=sha(pred),source=sha(d/'input.png'),reference=sha(ref),
      gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,seconds=round(time.time()-tic,3),
      python=platform.python_version(),versions={p:version(p) for p in ('torch','diffusers','transformers','numpy','Pillow','accelerate','safetensors')})
    orig=d/'views.png'
    if orig.exists() and pred.resolve()!=orig.resolve():
        delta=np.abs(np.asarray(im.convert('RGB')).astype(int)-np.asarray(Image.open(orig).convert('RGB')).astype(int))
        r.update(original=sha(orig),identical=bool(delta.max()==0),mae=float(delta.mean()),max_abs=int(delta.max()))
    tmp=rec.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2));tmp.replace(rec)
    print('done',d.name,seed,r.get('identical'),r.get('mae'),flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('case',type=Path,nargs='+')
    parser.add_argument('--checkpoints',type=Path,default=Path(os.getenv('LAB','/home/3d-lab'))/'checkpoints')
    parser.add_argument('--out',type=Path,default=Path('replay'))
    parser.add_argument('--initial',action='store_true',help='Only for fresh renders under the new source directory')
    a=parser.parse_args();pipe=load(a.checkpoints)
    for d in a.case:
        if a.initial:
            assert d.parent.name=='new' and (d/'input.json').is_file()
            seed=42;steps=36;dst=d
        else:
            r=json.loads((d/'record.json').read_text());seed=int(r['seed']);steps=int(r['steps'])
            dst=a.out/d.name
            assert dst.resolve()!=d.resolve()
        go(pipe,d,dst,seed,steps)
if __name__=='__main__':main()
