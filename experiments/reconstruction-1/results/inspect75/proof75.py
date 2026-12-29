"""Verify provenance and summarize effective attention before/after within an O pass."""
import csv
from pathlib import Path
import numpy as np
from board75 import ROOT, read, digest

def table(name):
    with (ROOT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def audit():
    es=[]
    layer="up_blocks.2.attentions.2.transformer_blocks.0.attn1"
    for m in sorted((ROOT/"runs").glob("*/meta.json")):
        d=read(m)
        assert d["script"]==digest(ROOT/"intervention75.py")
        assert d["geometry"]==digest(ROOT/"geo"/(d['id']+'-20.npz'))
        assert d["rgb"]==digest(m.with_name("rgb.png"))
        assert (d["start"],d["end"],d["rate"],d["layer"])==(7,26,.5,layer)
        tr=np.asarray(d["mass_trace"])
        assert tr.shape==(20,3) and np.isfinite(tr).all()
        es.append(tr[:,1].max())
    assert len(es)==36 and max(es)<1e-5
    print("C/O runs",len(es),"max absolute row mass error",max(es))
    red=table("local.csv")
    for l in ("50","60","70"):
        obs={(r['id'],r['seed'],r['view']):float(r['dark'+l])>=1 for r in red if r['arm']=='F' and r['dark'+l]}
        assert len(obs)==18
        for a in "CO":
            status=[(obs[r["id"],r["seed"],r["view"]],float(r["dark"+l])>=1) for r in red if r['arm']==a and r['dark'+l]]
            print(a,l,"cleared / present",status.count((True,False)),sum(obs.values()),
                  "new / absent",status.count((False,True)),len(obs)-sum(obs.values()))
    proof=[]
    from analysis75 import reference
    for mark in sorted((ROOT/"checks").glob("*/proof.json")):
        j=read(mark)
        assert j["script"]==digest(ROOT/"check75.py")
        assert j["original"]==digest(ROOT/"runs"/(mark.parent.name+"-O")/"rgb.png")
        assert j["replay"]==digest(mark.with_name("rgb.png"))
        print(mark.parent.name,'max RGB diff',j['maximum'],'MAE',j['mae'])
        source=ROOT/'records'/mark.parent.name
        base=read(source/'result.json')
        for v,points in j["rows"].items():
            assert [r[0] for r in points]==[11,15,19,23]
            path=source/f'v{v}.npz'
            assert base['sha'][path.name]==digest(path)
            with np.load(path) as src:
                raw=src['raw'][:,base['layer'].index(layer)].astype('d')
                raw/=raw.sum(axis=-1,keepdims=True)
                steps=src['steps'].tolist()
            for step,n,k,b,a in points:
                f=reference(j['id'],raw[steps.index(step),2400:].reshape(32,32))['eye_pct']
                proof.append(dict(id=j['id'],seed=j['seed'],view=int(v),step=step,n_query=n,eligible=k,
                    F_eye_pct=f,O_before_pct=b,O_after_pct=a,delta_pp=a-b,max_rgb_diff=j['maximum']))
    if proof:
        with (ROOT/"proof.csv").open('w',encoding='utf-8-sig',newline='') as f:
            out=csv.DictWriter(f,fieldnames=list(proof[0]),lineterminator='\n')
            out.writeheader()
            out.writerows(proof)
        for i in ('H05','H01','H19','all'):
            pairs=[(r['F_eye_pct'],r['O_before_pct'],r['O_after_pct']) for r in proof if i=='all' or r['id']==i]
            if pairs:
                f,b,a=np.mean(pairs,axis=0)
                print(i,len(pairs),'F %.4f O_pre %.4f O_post %.4f relative fall %.2f%%'%(f,b,a,(1-a/b)*100))

if __name__=="__main__":
    audit()
