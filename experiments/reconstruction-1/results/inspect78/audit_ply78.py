"""Check saved PLY file content for the two DA3 runs on the A6000 host."""
from pathlib import Path
import hashlib,json
def check(root,n):
    size=0
    marks=sorted(p for part in ('.','transfer','side') for p in (root/part/'fields').glob('*/*-field.json'))
    assert len(marks)==n,len(marks)
    for m in marks:
        info=json.loads(m.read_text())
        p=m.parent/(info['arm']+'.ply')
        h=hashlib.sha256()
        size+=p.stat().st_size
        with p.open('rb') as f:
            header=f.read(3000).split(b'end_header\n',1)[0]+b'end_header\n'
            assert header.startswith(b'ply\nformat binary_little_endian 1.0\n')
            assert ('element vertex %d\n'%info['splats']).encode() in header
            assert p.stat().st_size==len(header)+4*header.count(b'property float ')*info['splats']
            f.seek(0)
            for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
        assert h.hexdigest()==info['ply'],p
    print(root,n,size,'bytes OK')
if __name__=='__main__':
    check(Path('.'),180)
    check(Path('conditioned'),180)
