"""Cross-view foreground with no possible 3D support from the other masks."""
import csv
import json
import numpy as np
from conflicts import project, audit, read_masks, from_rgb
from four_eval import ARMS
from four_way import REPORT, runs, NAMES, verify


def main():
    pixels = project(192)
    refs = set()
    with (REPORT/'audit.partial').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('object seed arm source pad view foreground rejected'.split())

        def check(source,masks,pads):
            for pad in pads:
                errors = audit(masks,pixels,pad)
                for i,(m,e) in enumerate(zip(masks,errors)):
                    assert m.any()
                    w.writerow([idx,seed,arm,source,pad,i+1,m.sum(),e.sum()])

        for a in runs(ARMS):
            idx=NAMES.index(a.out.name)
            if idx not in refs:
                seed,arm='-','scan'
                with np.load(a.gt) as z:
                    check('reference',z['mask'],(3,6))
                refs.add(idx)
            verify(a)
            seed,arm=a.seed,a.arm
            folder=a.dest/'fusion48'
            check('mask',read_masks(folder),(3,6))
            check('rgb12',from_rgb(folder,12),(3,))
            f.flush()
    (REPORT/'audit.partial').replace(REPORT/'audit.csv')
    with (REPORT/'corrections.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('object seed overlap mean_abs_change'.split())
        for a in runs(['fused3']):
            info=json.loads((a.dest/'refine.json').read_text())
            w.writerow([NAMES.index(a.out.name),a.seed,np.mean(info['overlap']),info['mean_abs_change']])


if __name__=='__main__':
    main()
