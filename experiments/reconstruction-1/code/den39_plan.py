"""Single-pass experiment. Staging reads only the source, predicted depths and baseline records."""
import sys,os,shutil,hashlib,json
from pathlib import Path
from PIL import Image
LAB=Path(os.environ['LAB'])
BASE=LAB/'results/pilot-v1/report/real38'
D=Path(os.getenv('DEN39_OUTPUT',BASE.parent/'den39'))
CASES='g09 g04 T10 W101 rotor spatula g08 g10 wing clamp g02 g07 g00 g06 g12 g01 g03 g05'.split()
SEEDS=[42,123]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def group(c):
    if c.startswith('g'):return 'GSO'
    if c in ('T10','W101'):return 'controlled'
    return 'YCB'

def stage(c):
    prev=BASE/c;d=D/c
    d.mkdir(parents=True,exist_ok=True)
    for name in ['input.png','source.json','raw.png','raw.npz']:
        if (d/name).exists():assert sha(prev/name)==sha(d/name)
        else:shutil.copyfile(prev/name,d/name)
    src=sha(d/'input.png')
    assert src==read(d/'source.json')['sha_input']
    for a in ['A','B']:
        for s in SEEDS:
            key=a+str(s)
            if not (prev/(key+'.json')).exists():continue
            m=read(prev/(key+'.json'))
            assert m['reference']==src and m['arm']==a and m['seed']==s and m['steps']==36
            if a=='B':assert m['depth']==sha(d/'raw.png') and m['scale']==.5
            assert m['rgb']==sha(prev/(key+'.png'))
            for e in ['.png','.json']:
                if not (d/(key+e)).exists():shutil.copyfile(prev/(key+e),d/(key+e))
def rebuild(manifest):
    # Starting from preprocessed source images alone is independent of the optional cache.
    import csv,numpy as np
    import real37_geometry as geom
    assert 'A6000' in geom.torch.cuda.get_device_name()
    net=geom.model_tgs()
    with open(manifest) as f:rows=list(csv.DictReader(f))
    assert {r['obj'] for r in rows}==set(CASES)
    for r in rows:
        c=r['obj'];d=D/c;d.mkdir(parents=True,exist_ok=True)
        assert not (d/'links.json').exists(), 'Use a fresh output directory for rebuild'
        if group(c)=='YCB':src=BASE.parent/'real37'/c
        elif group(c)=='GSO':src=LAB/'datasets/pilot-v1/evaluation'/r['source']
        else:src=BASE.parent/'depth34'/c
        assert sha(src/'input.png')==r['input']
        shutil.copyfile(src/'input.png',d/'input.png')
        meta=read(src/'source.json') if group(c)=='YCB' else dict(sha_input=r['input'],source=r['source'],
             collection='GSO' if group(c)=='GSO' else 'procedural')
        (d/'source.json').write_text(json.dumps(meta,indent=2))
        im=Image.open(d/'input.png').convert('RGBA')
        ma=geom.ft(np.asarray(im.getchannel('A'),dtype='f')/255)
        geom.project(d,'raw',geom.predict(net,im),ma)
        print('TGS',c,'depth hash matches',sha(d/'raw.png')==r['depth'],flush=True)

if __name__=='__main__':
    if '--rebuild' in sys.argv:
        rebuild(sys.argv[sys.argv.index('--rebuild')+1])
        sys.exit(0)
    if '--prepared' not in sys.argv:
        for c in CASES:stage(c)
    if '--context' in sys.argv:
        import real37_generate as gen
        gen.D=D
        pipe=gen.load_pipe(False)
        for c in CASES:gen.run(pipe,c,'A',42)
        sys.exit(0)
    print('paired',len(CASES)*len(SEEDS),'cached fixed',len(list(D.glob('*/B*.json'))),flush=True)
    if '--fixed' in sys.argv:
        import real37_generate as gen
        gen.D=D
        assert 'A6000' in gen.torch.cuda.get_device_name()
        pipe=gen.load_pipe(True)
        for c in CASES:
            for s in SEEDS:gen.run(pipe,c,'B',s)
