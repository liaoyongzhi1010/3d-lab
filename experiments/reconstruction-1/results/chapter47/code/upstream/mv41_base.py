"""Archive unmodified prior A; rerun pure Zero123++ without loading any predicted or target geometry."""
import os,sys,json,csv,hashlib,shutil,time
from pathlib import Path
from PIL import Image
import numpy as np
LAB=Path(os.environ['LAB'])
R=LAB/'results/pilot-v1'
D=Path(os.environ.get('MV41',R/'report/mv41'))
CASES='T34 T00 W100 T36 J04 Z03 S16 J03 T37 S13 P09 W98 W116 W118'.split()
MORE='T34 T00 W100 T36 J04 Z03'.split()
PAIRS=[(c,42) for c in CASES]+[(c,123) for c in MORE]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    t=p.with_suffix('.tmpjson')
    t.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
    t.replace(p)
def grid(img):return np.array(Image.open(img).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
def pack(x):return Image.fromarray(np.asarray(x).reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3))
def split(p):
    v=grid(p)
    for j,img in enumerate(v):Image.fromarray(img).save(p.with_name(f'{p.stem}_V{j+1}.png'))
def stage():
    pool={x['case']:x for x in csv.DictReader(open(D/'screen/pool.csv'))}
    for c in CASES:
        rec=pool[c]; s=Path(rec['split'])/rec['object']
        obj=R/s;d=D/c;d.mkdir(exist_ok=True)
        for p,f in [(LAB/'datasets/pilot-v1'/s/'input.png','input.png'),(obj/'reference.png','reference.png'),(obj/'A/42/views.png','A42.png')]:
            if not (d/f).exists():shutil.copyfile(p,d/f)
            assert sha(p)==sha(d/f)
        assert sha(d/'A42.png')==rec['baseline_sha'] and rec['steps']=='36'
        orig=read(obj/'A/42/generate.json')
        for key,f in [('input_sha256','input.png'),('reference_sha256','reference.png')]:
            if key in orig:assert orig[key]==sha(d/f)
        dump(d/'source.json',dict(**rec,input_sha=sha(d/'input.png'),reference_sha=sha(d/'reference.png')))
        dump(d/'A42.json',dict(seed=42,steps=36,arm='A',origin='archived',rgb=sha(d/'A42.png'),reference=sha(d/'reference.png')))
        split(d/'A42.png')
        print(c,rec['object'],flush=True)
def baseline(cases,seed):
    from suite import load_pipe,seed_all,torch
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(False)
    for c in cases:
        d=D/c;ref=d/'reference.png'
        assert read(d/'source.json')['reference_sha']==sha(ref)
        seed_all(seed)
        with torch.inference_mode():pic=pipe(Image.open(ref),num_inference_steps=36).images[0]
        key='A'+str(seed);orig=d/(key+'.png')
        if orig.is_file():
            x=np.array(pic).astype(int);y=np.array(Image.open(orig)).astype(int)
            e=np.abs(x-y)
            dst=d/(key+'_rerun.png')
        else:dst=orig
        pic.save(dst)
        q=dict(seed=seed,steps=36,arm='A',rgb=sha(dst),reference=sha(ref),gpu=torch.cuda.get_device_name())
        if dst!=orig:q.update(identical=bool(np.array_equal(x,y)),max_abs=int(e.max()),mean_abs=float(e.mean()),original_sha=sha(orig))
        dump(dst.with_suffix('.json'),q)
        if dst==orig:split(dst)
        print('A',c,seed,q.get('identical'),q.get('mean_abs'),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='stage':stage()
    else:baseline(sys.argv[2:] or MORE,int(sys.argv[1]))
