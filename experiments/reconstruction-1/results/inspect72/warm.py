"""CPU model preload only; all CUDA work waits on the chapter-3 guard."""
import time
from guard import unsafe
import torch
from pipeline import CKPT
from diffusers import ControlNetModel,DiffusionPipeline,EulerAncestralDiscreteScheduler
def preload(control):
    pipe=DiffusionPipeline.from_pretrained(str(CKPT/'zero123plus-v1.1'),custom_pipeline=str(CKPT/'zero123plus-pipeline'),local_files_only=True,torch_dtype=torch.float16)
    if control:
        pipe.add_controlnet(ControlNetModel.from_pretrained(str(CKPT/'controlnet-zp11-depth-v1'),torch_dtype=torch.float16,local_files_only=True),conditioning_scale=.5)
    pipe.scheduler=EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config,timestep_spacing='trailing')
    pipe.set_progress_bar_config(disable=True)
    assert not torch.cuda.is_initialized()
    print('CPU weights ready, waiting on GPU guard',flush=True)
    while True:
        while unsafe():time.sleep(.75)
        time.sleep(.75)
        if not unsafe():break
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.255)
    return pipe.to('cuda')
