"""Read-only integrity check. Python 3 standard library. Run from any working directory."""
import csv, hashlib, json, math
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_text('utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    reviewed={v['ID'] for v in load(R/'code/annotations.json')}
    cases=sorted((R/'cases').glob('*/record.json'))
    assert len(cases)==54
    for f in cases:
        d=f.parent;k=d.name;m=load(f)
        assert m['ID']==k and m['steps']==36 and m.get('depth_control',False) is False
        for field,name in [('source','input'),('reference','reference'),('sha','views')]:
            assert digest(d/(name+'.png'))==m[field], (k,name)
        a=load(R/'scores'/(k+'.json'))
        assert a['ID']==k and a['sha']==m['sha'] and len(a['pairs'])==6
        for i,b in enumerate(a['pairs']):
            assert (b['v'],b['next'])==(i+1,(i+1)%6+1)
            assert math.isfinite(b['met3r']) and 0 < b['overlap'] <= 1
        for key in ('met3r','overlap'):
            assert abs(sum(z[key] for z in a['pairs'])/6-a[key])<1e-7
        if k in reviewed:
            u=R/'复跑'/k;r=load(u/'record.json')
            assert r['seed']==m['seed'] and r['steps']==m['steps'] and r['source']==m['source'] and r['reference']==m['reference']
            assert r['original']==m['sha'] and r['sha']==digest(u/'views.png')
            assert r['identical']==(r['max_abs']==0)
    manifest=R/'SHA256SUMS'
    if manifest.exists():
        for line in manifest.read_text('utf8').splitlines():
            h,name=line.split('  ',1)
            assert digest(R/name)==h,name
    print(f'{len(cases)} grids, {6*len(cases)} pairs, {len(reviewed)} replays verified')
if __name__=='__main__': main()
