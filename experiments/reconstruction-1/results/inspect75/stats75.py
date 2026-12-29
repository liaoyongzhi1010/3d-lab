"""Paired F/C/O attention study with archived A. Only complete four-arm sets enter.

Run python3 -B inspect75/stats75.py. Set CH3_PROJECT to the directory containing
inspect69, inspect72 and inspect74 if the analysis folder was copied elsewhere.
Each object's available matched seeds are averaged before object bootstrapping.
Pixel-identical RGB grids tie even if the metric engine differs by roundoff.
"""
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("CH3_PROJECT", str(HERE.parent)))
from inspect74.stats74 import BASE, ARCH, METRICS, plan, read, sample, sha

IDS = ("H05","H01","H19","X082","N24","X162")
SEEDS = (42,123,2026)
ARMS = "AFCO"
COMPARISONS = ("AF","FC","FO","CO","AC","AO")


def load(i, n, a, replay=True):
    tag = f"{i}-{n}"
    if a in "AF":
        q = sample(i, plan[i]["seeds"].index(n), a)
        p = BASE/"runs"/tag/(a+".png")
        if not p.exists():
            p = ARCH/"inspect66/runs"/tag/(a+".png")
        changed = HERE/"records"/tag/"replay.png"
        if replay and a=="F" and changed.exists():
            score=HERE/"scored"/(tag+'-F')/"metrics.json"
            if not score.exists(): return
            orig=q
            q=read(score)
            assert q['sha']==sha(changed) and q['gt']==orig['gt'] and (q['id'],q['seed'],q['arm'])==(i,n,'F')
            assert read(changed.with_name('result.json'))['rgb']==orig['sha']
            assert all(abs(np.mean([v[k] for v in q['views']])-q['avg'][k])<1e-6 for k in METRICS)
            p=changed
    else:
        run = HERE/"runs"/f"{tag}-{a}"
        p = run/"rgb.png"
        score = HERE/"scored"/run.name/"metrics.json"
        if not all(x.is_file() for x in [p,run/"meta.json",score]):
            return None
        m,q = read(run/"meta.json"),read(score)
        b = BASE/"bases"/i
        assert (m["id"],m["seed"],m["arm"]) == (i,n,a) == (q["id"],q["seed"],q["arm"])
        assert m["steps"] == 36 and m["strength"] == .75
        assert m["reference"] == sha(b/"reference.png") and m["depth"] == sha(b/"raw.png")
        assert m["rgb"] == q["sha"] == sha(p) and q["gt"] == sha(b/"GT.png")
        assert [v["v"] for v in q["views"]] == list(range(1,7))
        assert all(0 < v["overlap"] <= 1 for v in q["views"])
        for k in METRICS:
            assert abs(np.mean([v[k] for v in q["views"]])-q["avg"][k]) < 1e-6
    with Image.open(p) as im:
        assert im.size == (640,960) and im.format == "PNG"
        rgb = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
    return q, rgb


def assemble(i, n, data):
    r = dict(id=i,label=plan[i]["label"],seed=n,subset="toys" if i in IDS[:3] else "other")
    views, seen = [], {}
    for a in ARMS:
        q,rgb = data[a]
        # Record original scores for audit. Reuse the earliest equal grid's
        # scores in all paired summaries so duplicate images never win.
        canonical = seen.setdefault(rgb,a)
        ref = data[canonical][0]
        r[a+"_sha"] = q["sha"]
        for k in METRICS:
            r[a+"_"+k] = ref["avg"][k]
        for v,orig in zip(ref["views"],q["views"]):
            views.append(dict(id=i,seed=n,arm=a,view=v["v"],next=v["v"]%6+1,
                              **{k:v[k] for k in METRICS},canonical=canonical,
                              **{"raw_"+k:orig[k] for k in METRICS}))
    for ab in COMPARISONS:
        a,b = ab
        r[ab+"_pixel_tie"] = int(data[a][1] == data[b][1])
        r[ab+"_both"] = int(all(r[b+"_"+k] < r[a+"_"+k] for k in METRICS[:2]))
    return r,views


def summarize(rows):
    means,deltas = [],[]
    for group in ("all","toys","other"):
        entries = [r for r in rows if group == "all" or r["subset"] == group]
        if not entries:
            continue
        ids = sorted(set(r["id"] for r in entries))
        masks = [np.array([r["id"] == i for r in entries]) for i in ids]
        complete = [m for m in masks if m.sum()==len(SEEDS)]
        head = dict(group=group,objects=len(ids),pairs=len(entries),three_seed_objects=len(complete))
        by_arm = {}
        for a in ARMS:
            x = np.array([[r[a+"_"+k] for k in METRICS] for r in entries])
            by_arm[a] = np.array([x[m].mean(0) for m in masks])
            means.append(dict(**head,arm=a,**dict(zip(METRICS,by_arm[a].mean(0)))))
        draws = np.random.default_rng(7501).integers(len(ids),size=(10000,len(ids)))
        for ab in COMPARISONS:
            a,b = ab
            d = by_arm[b]-by_arm[a]
            wins = np.array([r[ab+"_both"] for r in entries],dtype=bool)
            s = dict(**head,ref=a,variant=b,pair_wins=wins.sum(),pair_win_rate=wins.mean(),
                     pixel_ties=sum(r[ab+"_pixel_tie"] for r in entries),
                     object_wins=(d[:,:2]<0).all(1).sum(),all_seeds_win=sum(wins[m].all() for m in complete))
            lo,hi = np.quantile(d[draws].mean(1),[.025,.975],axis=0)
            for j,k in enumerate(METRICS):
                for name,val in (("delta",d[:,j].mean()),("low",lo[j]),("high",hi[j]),
                                 ("lower",(d[:,j]<0).sum()),("higher",(d[:,j]>0).sum())):
                    s[k+"_"+name] = val if len(ids)>1 or name not in ("low","high") else ""
            deltas.append(s)
    return means,deltas


def save(name, rows):
    out = HERE / (name+".csv")
    tmp = out.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)


def main():
    rows,views = [],[]
    for i in IDS:
        for n in SEEDS:
            data = {a:load(i,n,a) for a in "CO"}
            if any(q is None for q in data.values()):
                continue
            data.update({a:load(i,n,a) for a in "AF"})
            if data["F"] is None:continue
            r,v = assemble(i,n,data)
            rows.append(r)
            views.extend(v)
    print(f"Complete matches {len(rows)}/18, views {len(views)}/432")
    if not rows:
        return
    assert len(views) == 24*len(rows)
    means,deltas = summarize(rows)
    old=[]
    for r in rows:
        i,n=r['id'],r['seed']
        if (HERE/'records'/f'{i}-{n}'/'replay.png').exists():
            prior={a:load(i,n,a,False) for a in ARMS}
            r,_=assemble(i,n,prior)
        old.append(r)
    save("with-archived-F",summarize(old)[1])
    checks=[]
    if len(rows)==len(IDS)*len(SEEDS):
        for obj in IDS:
            s=dict(id=obj)
            for k in METRICS[:2]:
                diff=lambda r:r['O_'+k]-r['F_'+k]
                ds=[diff(r) for r in rows if r['id']==obj]
                s[k+'_O_minus_F']=np.mean(ds)
                s[k+'_improved_seeds']=sum(v<0 for v in ds)
                s[k+'_omit_this_object']=np.mean([diff(r) for r in rows if r['id']!=obj])
            checks.append(s)
        save("sensitivity",checks)
    for name,table in zip(("four","four-means","four-deltas","four-views"),(rows,means,deltas,views)):
        save(name,table)
    for s in deltas:
        ab = s["ref"]+s["variant"]
        if ab in ("FC","FO","CO"):
            print(s["group"],ab,f'both {s["pair_wins"]}/{s["pairs"]}, identical {s["pixel_ties"]},',
                  f'all seeds {s["all_seeds_win"]}/{s["three_seed_objects"]},',
                  f'Δ MEt3R {s["met3r_delta"]:+.5f}, Δ LPIPS {s["lpips_delta"]:+.5f}')


if __name__ == "__main__":
    main()
