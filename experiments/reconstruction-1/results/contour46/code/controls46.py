"""Controlled checks that leave the main D run unchanged."""
from infer46 import *
import infer46 as infer
def matched(source,base,delta):
    weights,stats=scale_map(source,base,delta)
    for v in range(6):
        for keep in [weights[v]>base, weights[v]<base]:
            if keep.any():
                vals=weights[v][keep]
                weights[v][keep]=vals.mean()
    stats.update(minimum=float(weights.min()),maximum=float(weights.max()),mean=float(weights.mean()),matched_by='per_view_and_region')
    return weights,stats

@torch.inference_mode()
def condition(pipe,case,key):
    if key!='M':return generate(pipe,case,key)
    # Use the same seed and entry point as D in a temporary directory for M.
    root=infer.D
    tmp=root/'matched'
    infer.D=tmp
    infer.scale_map=matched
    try:
        generate(pipe,case,'D')
        d=tmp/case;meta=read(d/'D.json')
        meta['arm']='M'
        dest=root/case;dest.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(d/'D.png',dest/'M.png')
        dump(dest/'M.json',meta)
    finally:
        infer.D=root
        infer.scale_map=scale_map
    print('MATCH',case,key,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(True)
    pipe.set_progress_bar_config(disable=True)
    for arg in sys.argv[1:]:
        keys,cases=arg.split(':')
        for case in cases.split(','):
            for key in keys:condition(pipe,case,key)
