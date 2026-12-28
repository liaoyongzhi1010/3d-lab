"""Verify control provenance and submitted outputs, including the static viewer, offline."""
from tables import *
from diagnostics import strength
import re,struct
def files():
    for f in sorted(root.rglob('*')):
        if not f.is_file() or f.name in ['.DS_Store','manifest.sha256']:continue
        if not {'check','.git','__pycache__'}.isdisjoint(f.relative_to(root).parts):continue
        yield f
def check():
    v,p,h=readtrials(True)
    assert (len(v),len(p),len(h))==(1008,42,42)
    assert sum(x['collection']=='GSO' for x in p)==21 and sum(x['lpips_K'] is None for x in p)==12
    for name,recs in [('views',v),('pairs',p),('hashes',h)]:
        saved=rows(tab/(name+'.csv'))
        assert len(saved)==len(recs)
        for a,b in zip(saved,recs):
            for k,val in b.items():
                if isinstance(val,float):assert abs(float(a[k])-val)<1e-10
                else:assert a[k]==('' if val is None else str(val))
    assert len(rows(tab/'objects.csv'))==14 and len(rows(tab/'activation.csv'))==42
    assert len(rows(tab/'gesture.csv'))==9
    assert len(rows(tab/'gap_views.csv'))==540 and len(rows(tab/'source_filter.csv'))==180
    assert len(list(root.glob("truth/*/masks.npz")))==10
    assert len(list(root.glob('runs/*/gate.npz')))==len(list(root.glob('runs/*/J-gate.npz')))==42
    assert set((root/'gatecheck.log').read_text().splitlines())=={i+'-'+str(s)+' verified' for b,i,s in wanted()}
    assert (root/'manuscript/chapter3.pdf').read_bytes()[:5]==b'%PDF-'
    for k in ['real','synthetic']:
        for m in ['J','K']:
            a=next(t for t in rows(tab/'gap_summary.csv') if t['group']==('GSO' if k=='real' else k) and t['tol']=='0')
            b=next(t for t in rows(tab/'source_summary.csv') if t['group']==a['group'] and t['arm']==m)
            assert a[m]==b['n'] and a[m+'_bg']==b['background']
    assert len(rows(tab/'counts.csv'))==270
    assert len(rows(tab/'development42.csv'))==42
    labels=get(root/'labels.json')
    assert len(labels)==45
    def png(f,expected=None):
        x=f.read_bytes()[:24];assert x[:4]==b'\x89PNG'
        size=struct.unpack('>II',x[16:]);assert not expected or size==expected,(f,size)
        return size
    for n,z in labels.items():
        i=n.split('-')[0];d=root/'supplement' if i=='H17' else root
        png(d/'data'/i/'input.png',(640,640))
        png(d/'data'/i/'raw.png',(640,960))
        for a in ('AFK' if i=='H17' else 'AFJK'):
            png(d/'runs'/n/(a+'.png'),(640,960))
        if d==root:
            for name in ['strength.npy','J-strength.npy']:strength(d/'runs'/n/name)
        t=d/'truth'/i/'GT.png'
        if t.exists():png(t,(640,960))
        sz=png(root/'figures'/(n+'.png'))
        assert sz==(1560,204+224*(4+(t.exists())-(i=='H17')))
        for view,box in z[2].items():
            assert 1<=int(view)<=6
            for x,y,w,h in (box.values() if isinstance(box,dict) else [box]):
                assert 0<=x<x+w<=320 and 0<=y<y+h<=320
    html=(root/'index.html').read_text()
    info=json.loads(html.split('const set=',1)[1].split(',el=id=>',1)[0])
    assert {r['key'] for r in info}==set(labels)
    for r in info:
        for path in r['imgs'].values():assert (root/path).is_file()
        assert r['scores']['met3r_K']
    for f in [root/'README.md',root/'method.md',root/'REPRODUCE.md']:
        for url in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            if not url.startswith(('https:','#')):assert (root/url.split('#')[0]).exists(),url
    print('OK: 14 inputs, 42 matched trials, 168 six-view outputs, 1008 view records, 45 plates including 3 archive supplements')
if __name__=='__main__':
    check()
    mf=root/'manifest.sha256'
    if '--seal' in sys.argv:mf.write_text(''.join(sha(f)+'  '+f.relative_to(root).as_posix()+'\n' for f in files()))
    for line in mf.read_text().splitlines():
        val,name=line.split('  ',1)
        assert sha(root/name)==val,name
    print('Verified',len(mf.read_text().splitlines()),'checksums')
