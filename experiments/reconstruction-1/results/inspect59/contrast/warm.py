"""Preload the same local diffusion weights on the CPU. Wait for exclusive GPU use before .to().
Usage from job dir: python3 warm.py <interpreter> generate.py repeat FK
"""
import os,sys,time,subprocess,pathlib,runpy
from idle import pids
def warm():
    mode=sys.argv[2:]
    if mode[0] in ('generate.py','prospect.py') and mode[-1]!='evaluate':
        import suite
        from diffusers import ControlNetModel,DiffusionPipeline,EulerAncestralDiscreteScheduler
        from suite import CKPT,torch
        control=mode[-1]!='A'
        pipe=DiffusionPipeline.from_pretrained(str(CKPT/'zero123plus-v1.1'),custom_pipeline=str(CKPT/'zero123plus-pipeline'),local_files_only=True,torch_dtype=torch.float16)
        if control:
            pipe.add_controlnet(ControlNetModel.from_pretrained(str(CKPT/'controlnet-zp11-depth-v1'),torch_dtype=torch.float16,local_files_only=True),conditioning_scale=0.5)
        pipe.scheduler=EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config,timestep_spacing='trailing')
        pipe.set_progress_bar_config(disable=True)
        assert not torch.cuda.is_initialized()
        def ready(c):
            assert c==control
            return pipe.to('cuda')
        suite.load_pipe=ready
    else:
        import score,torch,met3r,lpips
        assert not torch.cuda.is_initialized()
    print('CPU ready, waiting for GPU',mode,flush=True)
    while True:
        while pids():time.sleep(.8)
        time.sleep(.45)
        if not pids():break
    assert not torch.cuda.is_initialized()
    assert 'A6000' in torch.cuda.get_device_name()
    sys.argv=mode
    runpy.run_path(mode[0],run_name='__main__')
def main():
    while True:
        p=subprocess.Popen([sys.argv[1],__file__,'worker',*sys.argv[2:]])
        try:
            while p.poll() is None:
                used=pids()
                if p.pid in used and len(used)>1:
                    print('Yielding current GPU job',p.pid,flush=True)
                    p.terminate();p.wait();break
                time.sleep(.4)
            else:return p.returncode
        finally:
            if p.poll() is None:p.terminate();p.wait()
if sys.argv[1]=='worker':warm()
else:sys.exit(main())
