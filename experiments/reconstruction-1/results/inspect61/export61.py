"""Pack only complete run artifacts under this experiment. The caller supplies cached hashes."""
from pathlib import Path
import hashlib,tarfile,json,sys
known=json.load(sys.stdin)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with tarfile.open(mode='w|gz',fileobj=sys.stdout.buffer) as f:
    def send(p):
        if p.exists() and sha(p)!=known.get(p.as_posix()):f.add(p,arcname=p.as_posix(),recursive=False)
    for d in sorted(Path('data').iterdir()):
        for k in 'input.png reference.png raw.png source.json depth.json photo.jpg calibration.json'.split():send(d/k)
        send(Path('truth')/d.name/'GT.png')
    for d in sorted(Path('runs').iterdir()):
        for k in ['source.json','mask.json','J-mask.json','strength.npy','J-strength.npy']:send(d/k)
        for a in 'AFJK':
            p=d/(a+'.json')
            if p.exists():
                q=d/(a+'.png');assert json.loads(p.read_text())['rgb']==sha(q)
                send(q);send(p);send(d/('score_'+a+'.json'))
