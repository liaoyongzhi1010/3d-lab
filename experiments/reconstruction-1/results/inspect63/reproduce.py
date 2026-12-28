"""Regenerate A or F from archived TGS conditions using the same joint sampling settings."""
from pathlib import Path
import sys,time,csv,os,json
from guard import unsafe
from prepare import sha
from PIL import Image
from suite import seed_all
from pipeline import CKPT
import torch

from diffusers import ControlNetModel,DiffusionPipeline,EulerAncestralDiscreteScheduler
def prepare(control):
    # Identical to suite.load_pipe through construction of the scheduler, delaying .to('cuda').
    pipe=DiffusionPipeline.from_pretrained(str(CKPT/'zero123plus-v1.1'),custom_pipeline=str(CKPT/'zero123plus-pipeline'),local_files_only=True,torch_dtype=torch.float16)
    if control:
        pipe.add_controlnet(ControlNetModel.from_pretrained(str(CKPT/'controlnet-zp11-depth-v1'),torch_dtype=torch.float16,local_files_only=True),conditioning_scale=0.5)
    pipe.scheduler=EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config,timestep_spacing='trailing')
    pipe.set_progress_bar_config(disable=True)
    assert not torch.cuda.is_initialized()
    return pipe

def main():
    key,arm=sys.argv[1:3]
    assert arm in ('A','F')
    src=Path('../inspect61')
    r=next(t for t in csv.DictReader(open('primary.csv')) if t['id']+'-'+t['seed']==key and t['arm']==arm)
    data=src/'data'/r['id']
    archive=json.loads((src/'runs'/key/(arm+'.json')).read_text())
    assert sha(data/'reference.png')==archive['reference'] and int(r['seed'])==archive['seed']
    dest=Path('checks/replay')/key
    dest.mkdir(exist_ok=True,parents=True)
    pipe=prepare(arm=='F')
    while unsafe():time.sleep(1)
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.255)
    pipe.to('cuda')
    kw={}
    if arm=='F':
        assert sha(data/'raw.png')==archive['depth']
        pipe.unet.conditioning_scale=.75
        kw['depth_image']=Image.open(data/'raw.png').convert('RGBA')
    seed_all(int(r['seed']))
    with torch.inference_mode():
        image=pipe(Image.open(data/'reference.png'),num_inference_steps=36,**kw).images[0]
    out=dest/(arm+'.png')
    image.save(out)
    print(key,arm,sha(out),'MATCH' if sha(out)==r['sha256'] else 'DIFF')
if __name__=='__main__':main()
