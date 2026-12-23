"""Case definitions. Additional seeds do not enter the initial ranking."""
from pathlib import Path
import sys,time
from suite import jobs,record,synth,ROOT,SEEDS
from repair_pool import OUT,SPLIT,NEW
from cup_probe import reconstruct

def cases(arms,screen=False):
    if screen:
        spec=[(SPLIT,name) for name in NEW]
    else:
        spec=[line.split('/') for line in (OUT/'selection.txt').read_text().splitlines()]
    plan={(split,a.out.name,a.seed,a.arm):a for split in sorted(set(t for t,n in spec))
            for a in jobs(split,arms)}
    for s in ([42] if screen else SEEDS):
        for i,(t,n) in enumerate(spec):
            for arm in arms:
                yield i,plan[t,n,s,arm]

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='screen':
        for i,a in cases(['A'],True):
            if (a.dest/'generate.json').exists():
                reconstruct(a)
    elif mode=='baseline':
        for i,a in cases(['A']):
            record(a,'generate',synth)
    elif mode=='mesh':
        for i,a in cases(sys.argv[2:]):
            reconstruct(a)
