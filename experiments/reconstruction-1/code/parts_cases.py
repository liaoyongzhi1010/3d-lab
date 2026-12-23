"""Fixed case series, ordered in advance by part type, no filtering on results."""
import sys
import json
import hashlib
from pathlib import Path
from suite import DATA,ROOT,jobs,synth,record
from cup_probe import reconstruct
from PIL import Image
import repair_pool

SPLIT='parts2'
OUT=ROOT/'report/parts-v2'
OUT.mkdir(parents=True,exist_ok=True)
NEW=['BALANCING_CACTUS','SIT_N_WALK_PUPPY','GEOMETRIC_PEG_BOARD',
     'WATER_LANDING_NET','CHICKEN_RACER','COAST_GUARD_BOAT']
OLD=[('repairpool','BUNNY_RACER'),('evaluation','Crayola_Washable_Sidewalk_Chalk_16_pack_wDZECiw7J6s'),
     ('repairpool','DOLL_FAMILY'),('thin','Breyer_Horse_Of_The_Year_2015')]
CASES=[(SPLIT,n) for n in NEW]+OLD
# All six new objects at 42. Repeat the first two plus every previous case.
SCHEDULE=[(i,42) for i in range(6)]+[(9,2026)]+[(i,s) for s in (42,123,2026)
          for i in (0,1,6,7,8,9) if not (i<2 and s==42 or i==9 and s==2026)]


def tasks(arms):
    plan={(t,a.out.name,a.seed,a.arm):a for t in sorted(set(x[0] for x in CASES))
          for a in jobs(t,arms)}
    for i,s in SCHEDULE:
        t,n=CASES[i]
        for arm in arms:
            yield i,plan[t,n,s,arm]


def prepare():
    repair_pool.NEW=NEW
    repair_pool.SPLIT=SPLIT
    repair_pool.get_assets()
    for n in NEW:
        folder=ROOT/SPLIT/n
        marker=json.loads((folder/'ready.json').read_text())
        sha=hashlib.sha256((DATA/SPLIT/n/'input.png').read_bytes()).hexdigest()
        (folder/'predict.json').write_text(json.dumps(dict(marker,input_sha256=sha,
            preprocessing='alpha crop at 0.65, no predicted geometry at this stage')))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='assets':
        prepare()
    elif mode=='gen':
        for i,a in tasks(['A']):
            if i<len(NEW):
                record(a,'generate',synth)
    elif mode=='mesh':
        for i,a in tasks(sys.argv[2:]):
            reconstruct(a)
