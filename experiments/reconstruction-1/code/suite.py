"""Fixed pilot job table. The validation-only ablations use the same paired seeds."""
from pipeline import *
from types import SimpleNamespace
from functools import lru_cache
from itertools import product
import traceback

DATA = LAB/'datasets/pilot-v1'
ROOT = LAB/'results/pilot-v1'
SEEDS = [42,123,2026]
ARMS = ['A','B','C','shift','weak','strong','shared']


def jobs(split,arms):
    for seed in SEEDS:
        for path in sorted((DATA/split).glob('*/input.png')):
            out=ROOT/split/path.parent.name
            for arm in arms:
                dest=out/arm/str(seed)
                yield SimpleNamespace(arm=arm,out=out,dest=dest,seed=seed,image=path,
                    gt=path.with_name('gt.npz'),fusion=120,steps=36,
                    prediction_radius=1.8,scale={'weak':0.25,'strong':1.0}.get(arm,0.5),shift=arm=='shift',shared=arm=='shared')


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


@torch.inference_mode()
def synth(a):
    pipe=load_pipe(a.arm!='A')
    kwargs={}
    if a.arm!='A':
        pipe.unet.conditioning_scale=a.scale
        with np.load(a.gt if a.arm=='C' else a.out/'r18/geometry.npz') as z:
            condition=encode(z['depth'],z['mask'],a.shared,a.shift)
        condition.save(a.dest/'condition.png')
        kwargs['depth_image']=condition
    seed_all(a.seed)
    image=pipe(Image.open(a.out/'reference.png'),num_inference_steps=a.steps,**kwargs).images[0]
    assert image.size==(640,960)
    image.save(a.dest/'views.png')
    return {'sha256':hashlib.sha256((a.dest/'views.png').read_bytes()).hexdigest()}


def record(a,stage,fn):
    log=a.dest/(stage+'.json')
    if log.exists(): return
    a.dest.mkdir(exist_ok=True,parents=True)
    seed_all(a.seed)
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    stats=fn(a)
    torch.cuda.synchronize()
    stats.update(seconds=time.monotonic()-start,peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                 options=vars(a),input_sha256=hashlib.sha256(a.image.read_bytes()).hexdigest())
    temp=log.with_suffix('.partial')
    temp.write_text(json.dumps(stats,default=str,indent=2))
    temp.replace(log)
    print(stage,a.dest.relative_to(ROOT),round(stats['seconds'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['generate','mesh'])
    p.add_argument('split',choices=['validation','evaluation','vehicles'])
    p.add_argument('arms',nargs='+',choices=ARMS)
    args=p.parse_args()
    for a in jobs(args.split,args.arms):
        if args.stage=='generate':
            record(a,'generate',synth)
        elif (a.dest/'generate.json').exists():
            record(a,'mesh',mesh)
