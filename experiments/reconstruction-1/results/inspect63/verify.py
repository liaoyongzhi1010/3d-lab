"""Check all chapter artifacts using the standard library, without a GPU."""
from pathlib import Path
from summary import rows,save,sha
import hashlib,json,sys,struct,csv,math,ast,re
from statistics import mean
base=Path('.')
def read(p):return json.loads(Path(p).read_text())
def png(p,w,h):
    z=Path(p).read_bytes()
    assert z[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',z[16:24])==(w,h),p
def files():
    for p in sorted(base.rglob('*')):
        if not p.is_file() or p.name in ['.DS_Store','manifest.sha256']:continue
        if not set(p.parts)&{'.git','checks','check','__pycache__','models'}:yield p
def test():
    for p in base.glob('*.py'):ast.parse(p.read_text())
    pairs=rows('primary.csv');angles=rows('primary_views.csv')
    assert len(pairs)==84 and len(angles)==504
    assert {r['arm'] for r in pairs}=={'A','F'} and len(set(t['id'] for t in pairs))==14
    lookup={(r['id']+'-'+r['seed'],r['arm']):r for r in pairs}
    assert len(lookup)==84
    for (key,a),r in lookup.items():
        d=Path('../inspect61/runs')/key
        if d.is_dir():assert sha(d/(a+'.png'))==r['sha256'],key
        sub=[t for t in angles if (t['id']+'-'+t['seed'],t['arm'])==(key,a)]
        assert len(sub)==6
        for m in ['lpips','err1','met3r','overlap']:
            if r[m]:assert abs(mean(float(z[m]) for z in sub)-float(r[m]))<1e-7
        png('paired/'+key+'.png',1560,652 if r['collection']=='YCB' else 876)
    tab=rows('ablation.csv')
    assert all(r['compare']=='F-A' and 'J' not in r for r in tab)
    for g in ['GSO','YCB','synthetic','real']:
        for r in (r for r in tab if r['group']==g):
            m=r['metric']
            ids=[i for (i,k),z in lookup.items() if k=='F' and z[m] and (z['collection']==g or (g=='real' and z['collection']!='synthetic'))]
            assert len(ids)==int(r['pairs'])
            for k in 'AF':assert abs(mean(float(lookup[i,k][m]) for i in ids)-float(r[k]))<1e-7
            assert sum(float(lookup[i,'F'][m])<float(lookup[i,'A'][m])-1.e-7 for i in ids)==int(r['lower'])
    data=read('additional.json')
    assert len(data)==35 and len(rows('additional_pairs.csv'))==35
    assert len(set(x['source'] for x in rows('additional_pairs.csv')))==27
    assert len({x['input'] for x in data.values()})==35
    lib=Path('../inspect61') if Path('../inspect61/data').is_dir() else Path('../21-真实物体跨视图复测')
    if lib.is_dir():assert not ({x['input'] for x in data.values()} & {sha(lib/'data'/i/'input.png') for i in set(t['id'] for t in pairs)})
    for k in ['paired.pdf','additional.pdf']:assert Path(k).read_bytes()[:5]==b'%PDF-'
    seen=0;stored=0
    for f in sorted(Path('fields').glob('*/*-field.json')):
        case=f.parent.name;key=f.stem.split('-')[0];d=read(f)
        if key in 'AF':
            assert lookup[case,key]['sha256']==d['source']
            seen+=1
        assert d['splats']>0 and len(d['angles'])==6
        image=f.with_suffix('.png')
        assert sha(image)==d['render'];png(image,1920,320)
        model=Path('models')/case/(key+'.ply')
        if model.exists():assert sha(model)==d['ply'];stored+=1
    assert seen==12,seen
    assert len(list(Path('figures').glob('recon-*.png')))==6
    assert len(rows('visibility.csv'))==4620 and len(rows('evidence.csv'))==90
    assert len(rows('interior.csv'))==1540
    assert len(rows('slots.csv'))==1080
    assert len(list(Path('audit_masks').glob('*.png')))==77
    assert len(list(Path('diagnosis').glob('*/J.json')))==8
    for p in Path('diagnosis').glob('*/J.json'):
        t=read(p);assert sha(p.with_suffix('.png'))==t['rgb']
        assert sha(p.parent/'J-strength.npy')==t['strength']
        assert sha(p.parent/'A.png')==t['A'] and sha(p.parent/'F.png')==t['F']
        assert t['steps']==36 and t['trace']==[13]*36
        assert t['reference']==sha(p.parent/'reference.png') and t['depth']==sha(p.parent/'D.png')
        assert (Path('figures')/(p.parent.name+'.png')).is_file()
    gallery=Path('index.html').read_text()
    items=json.loads(gallery.split('const results=')[1].split(',el=id')[0])
    assert len(items)==42 and sum(x['field'] for x in items)==6
    assert Path('manuscript/chapter3.pdf').read_bytes()[:5]==b'%PDF-'
    for p in Path('manuscript').glob('*.tex'):
        for figure in re.findall(r'\\plotfig(?:\[.*?\])?\{(.*?)\}',p.read_text()):
            assert (p.parent/'art'/figure).exists()
    for p in Path('.').glob('*.md'):
        for url in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if not url.startswith(('https:','#','../')):assert Path(url.split('#')[0]).exists(),url
    print('Verified 42 pairs, 504 generated views, 12 primary reconstructions, 77 diagnostic trials.',stored,'local PLY files.')
if __name__=='__main__':
    test()
    f=base/'manifest.sha256'
    if '--seal' in sys.argv:f.write_text(''.join(sha(p)+'  '+str(p)+'\n' for p in files()))
    for row in f.read_text().splitlines():
        a,b=row.split('  ',1);assert sha(Path(b))==a,b
    print(len(f.read_text().splitlines()),'checksums verified.')
