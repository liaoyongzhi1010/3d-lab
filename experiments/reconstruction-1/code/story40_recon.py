"""Run the same frozen 2DGS reconstructor and uniform-background segmentation for every arm."""
from story40_run import *
from story40_truth import TESTS
import den39_reconstruct as rec
from functools import partial
def jobs():
    for c in CASES[:2]:
        for key in TESTS:yield c,key
    for c in CASES[2:]:yield c,'REF'
    for c,s in PAIRS:
        for a in 'ABGCD':yield c,a+str(s)
def main():
    rec.F=F
    assert 'A6000' in torch.cuda.get_device_name()
    print('card',torch.cuda.mem_get_info()[0]//2**20,flush=True)
    model,session=rec.mesh_assets()
    tasks=list(jobs())
    assert len(set(tasks))==len(tasks)==110
    deadline=time.time()+2100
    while True:
        done=0
        for c,key in tasks:
            d=F/c
            if (d/(key+'-border-field.json')).exists():
                done+=1;continue
            if not (d/(key+'.json')).exists():continue
            rec.render(model,session,c,key,True)
            done+=1
        print('FIELDS',done,flush=True)
        if done==len(tasks):return
        if time.time()>deadline:raise RuntimeError('unfinished generation')
        time.sleep(12)
if __name__=='__main__':main()
