"""The decision precedes controlled sampling. Inputs: six verified gap areas in camera order."""
import math
def decide(gaps):
    assert len(gaps)==6 and min(gaps)>=0
    axes=[math.sqrt(gaps[v]*gaps[v+3]) for v in range(3)]
    lo,hi=min(axes),max(axes)
    contrast=(hi-lo)/(hi+lo) if hi else 0.
    return dict(s14=axes[0],s25=axes[1],s36=axes[2],contrast=contrast,
                active=int(hi>=8*8 and contrast>0.5))
