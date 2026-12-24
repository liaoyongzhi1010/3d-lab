# Replay subset from suite.py
from pipeline import *
from types import SimpleNamespace
from functools import lru_cache
from itertools import product
import traceback
@lru_cache(None)
def load_pipe(control):
    from diffusers import ControlNetModel,DiffusionPipeline,EulerAncestralDiscreteScheduler
    pipe=DiffusionPipeline.from_pretrained(str(CKPT/'zero123plus-v1.1'),custom_pipeline=str(CKPT/'zero123plus-pipeline'),
                                           local_files_only=True,torch_dtype=torch.float16)
    if control:
        pipe.add_controlnet(ControlNetModel.from_pretrained(str(CKPT/'controlnet-zp11-depth-v1'),
                            torch_dtype=torch.float16,local_files_only=True),conditioning_scale=0.5)
    pipe.scheduler=EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config,timestep_spacing='trailing')
    pipe.set_progress_bar_config(disable=True)
    return pipe.to('cuda')
