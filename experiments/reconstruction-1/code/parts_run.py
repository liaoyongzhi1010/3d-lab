"""Blind test-time intervention with the same denoising hyperparameters as G."""
from parts_base import wait,verify,guided
from parts_cases import tasks,record
import sys


if __name__=='__main__':
    for i,a in tasks(['keepRays']):
        if sys.argv[1]=='fit':
            from parts_rays import preserve
            wait(a.out/'repairG'/str(a.seed)/'anchor.json')
            record(a,'preserve',preserve)
        elif sys.argv[1]=='sample':
            wait(a.dest/'preserve.json')
            record(a,'generate',guided)
            verify(a)
