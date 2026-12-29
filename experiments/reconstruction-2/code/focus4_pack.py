"""Archive no raw data or weights. The preview contains only comparison plates for private review."""
from pathlib import Path
import tarfile,os,hashlib,sys
from PIL import Image
root=Path(os.environ['R'])
base=root/'results/stretch3'
label=sys.argv[1]
out=root/'tmp'/('focus-'+label+'.tgz')
with tarfile.open(out,'w:gz') as arc:
    for name in sys.argv[2:]:
        d=base/name
        for p in sorted(d.iterdir()):
            target=str(p.relative_to(base))
            if p.suffix=='.csv':arc.add(p,arcname=target)
            if p.suffix=='.jpg' and p.stem in ('main24','edge24','edge25','detail','main25'):
                tmp=root/'tmp'/('focus-'+label+'-'+p.name)
                Image.open(p).save(tmp,quality=87,optimize=True)
                arc.add(tmp,arcname=target)
print(out.name,out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())

