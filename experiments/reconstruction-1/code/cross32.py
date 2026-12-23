"""Frozen transfer evaluation. GT rendering is separated from inference."""
import json,sys,hashlib,os
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
from PIL import Image
from suite import DATA,ROOT,LAB,torch,record,predict,synth
NAMES=["LACING_SHEEP","Crosley_Alarm_Clock_Vintage_Metal","BIRD_RATTLE","HAPPY_ENGINE","PEEKABOO_ROLLER","ACE_Coffee_Mug_Kristen_16_oz_cup","KID_ROOM_FURNITURE_SET_1","Toysmith_Windem_Up_Flippin_Animals_Dog"]
IDS={f'X{i+1:02}':s for i,s in enumerate(NAMES)}
SPLIT='cross32'
SEED=int(os.environ.get("CROSS32_REPEAT","42"))
assert SEED in (42,123,2026)
F=ROOT/'report'/SPLIT
if SEED!=42:
    IDS={k:IDS[k] for k in ('X08','X06')}
    F=F/'repeats'/str(SEED)
def case(c):
    assert c in IDS
    d=F/c
    d.mkdir(parents=True,exist_ok=True)
    return DATA/SPLIT/IDS[c]/'input.png',d
def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def prepare(c):
    import gso,render_gso
    x,d=case(c)
    assert (gso.root/'catalog.json').is_file()
    name=IDS[c]
    h=gso.fetch((SPLIT,name))
    row=dict(split=SPLIT,object_id=name,obj_sha256=h['model.obj'],texture_sha256=h['texture.png'])
    render_gso.prepare(row)
    row.update(input_sha256=sha(x),case=c,revision=gso.rev)
    (d/'source.json').write_text(json.dumps(row,indent=2))
    (d/'input.png').write_bytes(x.read_bytes())
    print('READY',c,name,flush=True)
def render_si(c):
    import gsplat
    img,d=case(c)
    b=d/'r18';b.mkdir(exist_ok=True)
    if (d/'si.json').exists():return
    base=gsplat.rasterization
    def capture(*a,**k):
        raw=base(*a,**k)
        np.savez_compressed(b/'cloud.npz',**{n:v.detach().cpu().numpy() for n,v in zip(['xyz','rotation','scales','opacity'],a[:4])},alpha=raw[1][...,0].cpu().numpy())
        return raw
    gsplat.rasterization=capture
    try:stats=predict(S(out=b,image=img,radius=1.8,alpha=.5,foreground=.65))
    finally:gsplat.rasterization=base
    (d/'reference.png').write_bytes((b/'reference.png').read_bytes())
    (d/'SI.png').write_bytes((b/'depth.png').read_bytes())
    (d/'si.json').write_text(json.dumps(stats))
    print('PRED',c,stats['pixels'],flush=True)
def generate(c,arm):
    img,d=case(c)
    a=S(seed=SEED,arm=arm,steps=36,dest=d/arm,image=img,out=d if arm in ('A','B') else d/('depth_'+arm),scale=.5,shared=False,shift=False)
    record(a,'generate',synth)
    (d/(arm+'.png')).write_bytes((a.dest/'views.png').read_bytes())
    print('GEN',c,arm,flush=True)

if __name__=='__main__':
    act=sys.argv[1]
    codes=sys.argv[2:] or list(IDS)
    if act=='prep':
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(3) as ex:
            alljobs=[ex.submit(prepare,c) for c in codes]
            for c,j in zip(codes,alljobs):
                if j.exception():print('MISSED',c,str(j.exception())[:250],flush=True)
        assert all(j.exception() is None for j in alljobs)
    else:
        assert 'A6000' in torch.cuda.get_device_name()
        for c in codes:
            if act=='predict':render_si(c)
            else:generate(c,act)
