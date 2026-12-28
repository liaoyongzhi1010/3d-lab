from local import *
from prepare import sha
import json,shutil
ids=['T10','T10s2718','N10','G09','N18','H14','X210','H19']
if __name__=='__main__':
    for i in ids:
        b=Path('../inspect62/cases')/i
        if i=='T10s2718': b=Path('../chapter47/raw')/i
        d=Path('diagnosis')/i;d.mkdir(parents=True,exist_ok=True)
        rec=json.loads((b/'source.json').read_text())
        for v in ('A','F','input','D','GT','reference'):
            f=(b/(v+'.png')) if v!='reference' else (Path('..')/rec['paths']['input']).parent/'reference.png' if 'paths' in rec else b/'reference.png'
            if i=='T10s2718' and v=='D':f=b/'raw.png'
            shutil.copyfile(f,d/(v+'.png'))
        assert sha(d/'reference.png')==rec.get('reference',rec.get('reference_sha'))
        st,h=weight(d/'A.png',d/'D.png')
        np.save(d/'J-strength.npy',st)
        answer=dict(seed=rec['seed'],steps=36,strength=sha(d/'J-strength.npy'),pixels=[int(g.sum()) for g in h],reference=sha(d/'reference.png'),depth=sha(d/'D.png'),A=sha(d/'A.png'),F=sha(d/'F.png'))
        if np.all(st==.75):
            shutil.copyfile(d/'F.png',d/'J.png')
            (d/'J.json').write_text(json.dumps(dict(**answer,match='constant-0.75',rgb=sha(d/'J.png'))))
        (d/'meta.json').write_text(json.dumps(answer))
        print(i,rec['seed'],answer['pixels'],(d/'J.png').exists())
