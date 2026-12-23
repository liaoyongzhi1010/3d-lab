"""Repeat diffusion noise only; the single-image SI and reconstruction seed are fixed."""
import sys,shutil,os
import cross32 as experiment
from cross32 import ROOT,SPLIT,case,torch
assert 'A6000' in torch.cuda.get_device_name()
for seed in (123,2026):
    experiment.SEED=seed
    experiment.F=ROOT/'report'/SPLIT/'repeats'/str(seed)
    for c in ('X08','X06'):
        _,dest=case(c)
        old=ROOT/'report'/SPLIT/c
        if 'A' in sys.argv[1:]:
            for name in ['input.png','reference.png','SI.png','source.json','si.json']:
                shutil.copyfile(old/name,dest/name)
            (dest/'r18').mkdir(exist_ok=True)
            shutil.copyfile(old/'r18/geometry.npz',dest/'r18/geometry.npz')
        for arm in sys.argv[1:]:experiment.generate(c,arm)
