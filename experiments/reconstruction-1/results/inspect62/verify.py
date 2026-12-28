"""Check the public study package without importing an inference framework."""
from pathlib import Path
import sys,hashlib,json,struct,math
base=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def image(path,h):
    f=path.read_bytes()[:24]
    assert f[:4]==b'\x89PNG' and struct.unpack('>II',f[16:24])==(640,h),path
ids=read(base/'ids.json')
assert len(ids)==len(set(ids))==49
inputs=set();many=0;renders=0;measured=0
for i in ids:
    d=base/'cases'/i;s=read(d/'source.json')
    assert s['id']==i and s['steps']==36
    for m,v in s['sha'].items():
        p=d/(m+'.png')
        assert sha(p)==v
        image(p,640 if m=='input' else 960)
    inputs.add(s['sha']['input'])
    if (d/'K.json').exists():
        many+=1
        q=read(d/'K.json')
        assert all([q['input']==s['sha']['input'],q['depth']==s['sha']['D'],q['reference']==s['reference'],q['seed']==s['seed'],q['rgb']==sha(d/'K.png'),s['scale']==.75])
        image(d/'K.png',960)
    if (d/'robust.json').exists():
        g=read(d/'gaussian.json');r=read(d/'robust.json')
        assert s['sha']['input']==g['src']==r['src'] and r['A']==s['sha']['A'] and g['archive']==r['archive']
        assert sha(base/'robust.py')==r['code']
        for m,v in r['outputs'].items():
            p=d/(m+'.png');image(p,960);assert sha(p)==v
        renders+=1
    for t in d.glob('*-score.json'):
        x=read(t)
        assert x['gt']==s['sha']['GT'] and x['sha']==sha(d/(x['arm']+'.png')) and x['id']==i
        for m in ['lpips','met3r','overlap']:assert len(x[m])==6 and all(map(math.isfinite,x[m]))
        measured+=1
assert len(inputs)==49 and many==41
atlas=read(base/'atlas.json')
assert len(atlas)==len({x['id'] for x in atlas})==30
for x in atlas:
    assert (base/'cases'/x['id']/'K.png').is_file()
    for a,b,w,h in x['boxes']:assert 0<=a<a+w<=320 and 0<=b<b+h<=320
assert len(list((base/'figures').glob('plate*.png')))==10
html=(base/'index.html').read_text()
items=json.loads(html.split('const items=')[1].split(';\nconst el=')[0])
assert set(ids)=={q['id'] for q in items}
for q in items:
    for a in q['arms']:assert (base/'cases'/q['id']/(a+'.png')).is_file()
print('Verified',len(inputs),'inputs,',many,'K results,',len(atlas),'paired annotations,',renders,'projection trials,',measured,'measurements.')
mf=base/'manifest.sha256'
if '--seal' in sys.argv:
    files=[p for p in sorted(base.rglob('*')) if p.is_file() and p.name not in ['.DS_Store',mf.name] and not set(p.parts).intersection({'__pycache__','checks','.git'})]
    mf.write_text(''.join(sha(p)+'  '+str(p.relative_to(base))+'\n' for p in files))
for line in mf.read_text().splitlines():
    digest,f=line.split('  ',1)
    assert sha(base/f)==digest,f
print('Checked',len(mf.read_text().splitlines()),'SHA-256 hashes')
