"""Stage the selected baseline and identical TGS grids from frozen archives."""
from mv41_base import *
import shutil
for i,(name,seed,msg,boxes) in read(Path('selected.json')).items():
    g=i.startswith('g')
    src=LAB/'results/pilot-v1/report'/('real38' if g else 'real37')/i
    dest=Path('real')/i
    dest.mkdir(parents=True,exist_ok=True)
    orig=read(src/'source.json')
    base='A'+str(seed)
    for fname in ['raw.png','raw.npz','input.png',base+'.png',base+'.json']+(['GT.png'] if g else ['photo.jpg']):
        p=src/fname;out=dest/fname.replace(base+'.','A.')
        if not out.exists():shutil.copyfile(p,out)
        assert sha(p)==sha(out)
    a=read(dest/'A.json')
    assert sha(dest/'input.png')==orig['sha_input']==a['reference']
    assert sha(dest/'A.png')==a['rgb'] and a['seed']==seed and a['steps']==36
    assert Image.open(dest/'raw.png').size==(640,960)
    shutil.copyfile(dest/'input.png',dest/'reference.png')
    dump(dest/'source.json',dict(id=i,seed=seed,archive=orig,reference_sha=a['reference'],input_sha=a['reference'],
         split='evaluation' if g else 'YCB',object=orig.get('source',orig.get('archive')),baseline=a['rgb']))
    print(i,seed,Image.open(dest/'raw.png').mode,flush=True)
