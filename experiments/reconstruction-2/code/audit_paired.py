"""Descriptive bootstrap of the already reported 12 paired scene-level test deltas."""
from pathlib import Path
import csv, numpy as np
base=Path(__file__).resolve().parents[1]/"results"
rows=list(csv.DictReader((base/"pilot-01/test/paired.csv").open()))
with (base/"supervision-audit/paired_summary.csv").open("w") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(["contrast","metric","n_scenes","mean_delta","wins","percentile_025","percentile_975"])
    for contrast in ["D-A","D-B","D-C","D-fixed_neighbor","D-fixed_source"]:
        data=[x for x in rows if x["view"]=="holdout" and x["contrast"]==contrast]
        assert len({x["scene"] for x in data})==len(data)==12
        indices=np.random.default_rng(123).choice(len(data),(20000,len(data)))
        for m,sign in [("PSNR",1),("SSIM",1),("LPIPS",-1)]:
            d=np.array([float(x[m]) for x in data])
            ci=np.percentile(d[indices].mean(1),[2.5,97.5])
            w.writerow([contrast,m,len(d),d.mean(),(sign*d>0).sum(),*ci])
