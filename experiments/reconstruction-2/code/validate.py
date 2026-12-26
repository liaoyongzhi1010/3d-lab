"""Validation-only offline diagnostics, on real images at generated cameras."""
from gate import *
from prepare import scenes,data
import csv

def main(k):
    assert scenes[k][0]=="validation"
    d=root/"results"/cfg["version"]/k
    entries=[]
    for i in gen[1:]:
        gt=read(data/"evaluation"/k/f"{i:02}.png")
        y=read(d/"video"/f"{i:02}.png")
        e=np.abs(gt-y).mean(2)
        a=np.load(d/"gates"/f"{i:02}.npz")
        for region,mask in [("seen",a["seen"]),("new",~a["seen"])]:
            for area,sub in [("all",mask),("interior",mask&~a["edge"])]:
                w=a["D"][sub];err=e[sub]
                if len(w)<100:continue
                # Keep equal scores together. Report missing bins for tied thresholds.
                lo,hi=np.quantile(w,[.2,.8])
                if hi<=lo:continue
                for label,m in [("low",w<=lo),("high",w>=hi)]:
                    entries.append([k,i,region,area,label,int(m.sum()),w[m].mean(),err[m].mean()])
    with (d/"calibration.csv").open("w") as f:
        out=csv.writer(f);out.writerow(["scene","frame","region","area","bin","pixels","confidence","mae"]);out.writerows(entries)
    for region in ["seen","new"]:
        for area in ["all","interior"]:
            for label in ["low","high"]:
                e=[row[-1] for row in entries if row[2:5]==[region,area,label]]
                print(region,area,label,len(e),np.mean(e) if e else None)
if __name__=="__main__":main(sys.argv[1])
