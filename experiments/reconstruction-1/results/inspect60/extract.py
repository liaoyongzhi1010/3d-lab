"""Copy archived PNGs byte-for-byte and preserve their run metadata."""
import csv, json, shutil
from pathlib import Path
from source import read, sha, home, unpack, setup
jobs=setup()
keys=['X106-42','X082-42','N24-42','H05-42']
if __name__=='__main__':
    scores=list(csv.DictReader((home/'inspect58/delta.csv').open()))
    with open('metrics.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['id','seed','method','met3r','lpips','mask_iou'])
        for key in keys:
            i,n=key.split('-')
            files,hashes=unpack(key,jobs[key])
            base=Path('raw')/i
            base.mkdir(exist_ok=True,parents=True)
            for arm,p in files.items():
                q=base/(arm+'.png')
                shutil.copyfile(p,q)
                assert sha(q)==hashes[arm]
                if arm in ('A','F','K'):
                    meta=Path(p).with_suffix('.json')
                    shutil.copyfile(meta,q.with_suffix('.json'))
                    if arm!='A':assert read(meta)['device']=='NVIDIA RTX A6000'
                    row,=[r for r in scores if r['id']==i and r['seed']==n]
                    w.writerow([i,n,arm]+[row[x+'_'+arm] for x in ('met3r','lpips','iou')])
            prep=jobs[key][-1]/'prep.json'
            assert sha(prep)==read(base/'K.json')['prep']
            assert read(prep)['A']==hashes['A']
            shutil.copyfile(prep,base/'prep.json')
