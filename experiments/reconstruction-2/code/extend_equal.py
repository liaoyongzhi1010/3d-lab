"""Controls for the extra clip. Same 120 steps and losses as wide15 B."""
from unittest.mock import patch
from pathlib import Path
from extend_fit import sf,paths,validate,pcdir,R,rgb,torch
import numpy as np


def go(n,g):
    k,b,d,a,gen,held=paths(n)
    validate(b,a,gen)
    def target(b,i,m):
        f=f"{i:02}.png"
        other=rgb(pcdir(b)/"video"/f)
        if m=="PC":return other
        # Stack the two video observations for this same pose.
        return np.concatenate([rgb(b/"video"/f),other],axis=2)
    def aux(x,y):
        return .5*(sf.residual(x,y[:3])+sf.residual(x,y[3:]))
    with patch.object(sf,"R",R),patch.object(sf,"transfer",target):
        sf.fit(n,g,mode=g,insert=False,method=Path(__file__),video_loss=aux if g=="Pair" else None)


if __name__=="__main__":
    for n in range(3):
        for g in ["PC","Pair"]:go(n,g)
