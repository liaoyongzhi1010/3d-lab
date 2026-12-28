"""Package tables, masks manifest and compact figures. Run in project root."""
import sys,os,tarfile,hashlib
from pathlib import Path
from PIL import Image
root=Path(os.environ['R'])
base=root/'results/stretch3'
def pack(label,folders):
    dest=root/'tmp'/('st3'+label+'.tar.gz')
    with tarfile.open(dest,'w:gz') as tar:
        for folder in folders:
            for p in sorted((base/folder).iterdir()):
                arc=str(p.relative_to(base))
                if p.suffix=='.jpg':
                    tmp=root/'tmp'/('st3'+p.name)
                    im=Image.open(p)
                    if im.width>1800:im.thumbnail((1620,1000),Image.Resampling.LANCZOS)
                    im.save(tmp,quality=89,subsampling=0)
                    tar.add(tmp,arcname=arc)
                elif p.suffix=='.csv':tar.add(p,arcname=arc)
        for p in sorted(base.glob('*/ready.json')):
            tar.add(p,arcname=str(p.relative_to(base)))
            cam=p.parent/'cameras.npz'
            tar.add(cam,arcname=str(cam.relative_to(base)))
    print(dest.name,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':pack(sys.argv[1],sys.argv[2:])

