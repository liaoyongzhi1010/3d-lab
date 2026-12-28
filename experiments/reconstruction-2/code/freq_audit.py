"""CPU-only verification of all exported review tables. Does not load images."""
from pathlib import Path
import sys, hashlib, csv, json, statistics, math
base=Path(sys.argv[1])
def read(name):
    with (base/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
lock=json.loads((base/'lock.json').read_text())
assert sha(base/'cameras.json')==lock['cameras']
assert sha(Path(__file__).with_name('freq_fit.py'))==lock['sha']
cams=json.loads((base/'cameras.json').read_text())
cohort={r['scene'] for r in cams}
outer={r['scene']:r for r in cams if r['frame']>=0}
assert len(cohort)==10 and len(outer)==9 and len(cams)==10
assert all(r['frame']>r['end'] and abs(r['angle']-20)<=.5 for r in outer.values())
metrics=['psnr','ssim','lpips']
devids=set()
for tag,count,groups,views in [('dev',7,7,3),('recheck',10,9,3),('outer',9,9,1),('gray',10,2,3)]:
    file='held_'+tag
    db=read(file+'_views')
    ids={r['scene'] for r in db}
    if tag=='dev':
        devids=ids
        assert not ids&cohort
    elif tag=='outer':
        assert ids==set(outer)
        assert all(int(r['frame'])==outer[r['scene']]['frame'] for r in db if r['view']=='held')
    else:assert ids==cohort
    gs=set(r['group'] for r in db)
    assert len(ids)==count and len(gs)==groups
    assert len(db)==len({tuple(r[k] for k in ['scene','view','region','frame','group']) for r in db})==count*groups*(1+4*views)
    for scene in ids:
        for frame in {r['frame'] for r in db if r['scene']==scene and r['view']=='held'}:
            local=[r for r in db if r['frame']==frame and r['scene']==scene]
            areas={k:{int(r['pixels']) for r in local if r['region']==k} for k in ['new','visible','edge','full']}
            assert all(len(v)==1 for v in areas.values())
            assert sum(sum(v) for v in areas.values())==2*320*512 and areas['full']=={320*512}
    macros=read(file+'_macro')
    assert len(macros)==5*groups
    for r in macros:
        sub=[z for z in db if all(z[k]==r[k] for k in ['view','group','region'])]
        assert len(sub)==int(r['views']) and int(r['scenes'])==count
        for m in metrics:
            vals=[statistics.mean(float(v[m]) for v in sub if v['scene']==scene) for scene in ids]
            assert abs(statistics.mean(vals)-float(r[m]))<=1.1e-7
    if tag!='dev':
        pair=read(file+'_paired')
        scene_rows=read(file+'_scenes')
        assert len(pair)==15*(groups-1)
        for r in pair:
            data={(z['scene'],z['group']):float(z[r['metric']]) for z in scene_rows if z['region']==r['region'] and z['view']==r['view']}
            deltas=[data[i,r['method']]-data[i,r['reference']] for i in ids]
            assert abs(statistics.mean(deltas)-float(r['mean']))<1e-7
            assert sum(v*(-1 if r['metric']=='lpips' else 1)>1.e-10 for v in deltas)==int(r['wins'])
    print(file,groups,'groups',count,'scenes',len(db),'rows verified')
ed=read('edges')
assert len(ed)==9*(30+9)
assert len(read('plates'))==19
for row in read('edge_macro'):
    scene_ids=set(outer) if row['view']=='outer' else cohort
    for m in ['recall','precision','f1','matched','unmatched']:
        assert abs(float(row[m])-statistics.mean(statistics.mean(float(r[m]) for r in ed if r['scene']==k and r['group']==row['group'] and r['view']==row['view']) for k in scene_ids))<1e-7
print('cameras, optimizer hash, mask areas, macro averages, pair means, win counts, edge summaries and scene split verified')
