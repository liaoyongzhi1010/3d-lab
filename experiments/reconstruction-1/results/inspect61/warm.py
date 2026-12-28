"""Preload on CPU, then wait for the GPU. No CUDA fork."""
import os,sys,time,signal,traceback
from guard import unsafe
from common import *
from extra import emit
import torch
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
def render(pipe,jobs):
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.255)
    pipe.to('cuda')
    for i,n,k in jobs:
        d=stage(i,n)
        emit(pipe,i,n,d,k)
    print('Peak reserved MiB',round(torch.cuda.max_memory_reserved()/2**20),flush=True)
def run():
    arms=sys.argv[1];assert arms in ('A','FKJ','J')
    def pending():return [(i,n,k) for b in sys.argv[2:] for i,n in items(b) for k in arms if not (trial(i,n)/(k+'.json')).exists()]
    if not pending():return
    torch.set_num_threads(1)
    pipe=prepare(arms!='A')
    print('CPU ready',arms,len(pending()),flush=True)
    while unsafe():
        time.sleep(1.5)
    jobs=pending()
    render(pipe,jobs)
if __name__=='__main__':run();print('Finished',*sys.argv[1:],flush=True)
