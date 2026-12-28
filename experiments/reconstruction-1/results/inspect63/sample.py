"""Run a single 36-step joint sample with a six-tile spatial control map."""
import sys,time,torch,numpy as np,json
from pathlib import Path
from PIL import Image
from prepare import sha
from guard import unsafe
from infer46 import attach
from suite import seed_all
from pipeline import CKPT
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

def run():
    if len(sys.argv)>1:jobs=[Path(x) for x in sys.argv[1:]]
    else:
        from more import ids
        jobs=[Path('diagnosis')/i for i in ids]
    jobs=[p for p in jobs if not (p/'J.json').exists()]
    if not jobs:return
    pipe=prepare(True)
    print('CPU weights ready',flush=True)
    while unsafe():time.sleep(1.)
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.255)
    pipe.to('cuda')
    for d in jobs:
        r=json.loads((d/'meta.json').read_text())
        assert r['strength']==sha(d/'J-strength.npy') and sha(d/'reference.png')==r['reference'] and sha(d/'D.png')==r['depth']
        pipe.unet.conditioning_scale=1.
        trace=[]
        h=attach(pipe,torch.as_tensor(np.load(d/'J-strength.npy'),device='cuda')[:,None],trace)
        seed_all(r['seed'])
        try:
            with torch.inference_mode():
                im=pipe(Image.open(d/'reference.png'),num_inference_steps=36,depth_image=Image.open(d/'D.png').convert('RGBA')).images[0]
        finally:h.remove()
        assert trace==[13]*36
        im.save(d/'J.png')
        (d/'run.tmp').write_text(json.dumps(dict(**r,trace=trace,device=torch.cuda.get_device_name(),rgb=sha(d/'J.png')),indent=2))
        (d/'run.tmp').replace(d/'J.json')
        print(d.name,'OK',flush=True)
if __name__=='__main__':run()
