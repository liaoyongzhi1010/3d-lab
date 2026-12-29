"""Audit the exported PLY files against image identifiers and numeric invariants."""
from run80 import *
from collections import Counter
def check(method,r):
    t=key(r)
    if method=='fs':
        d=BASE/'fields'/t; m=read(d/'F-field.json'); f=d/'F.ply';n=m['splats']
    else:
        d=ROOT/method/t; m=read(d/'record.json');f=d/'field.ply';n=m['diagnostics']['count']
    assert m['source']==r['F'][1]
    h=hashlib.sha256()
    with f.open('rb') as src:
        names=[]
        while 1:
            b=src.readline()
            assert b
            h.update(b)
            if b.startswith(b'format'):assert b' binary_little_endian ' in b
            if b.startswith(b'element vertex'):assert int(b.split()[-1])==n>0
            if b.startswith(b'property'):
                assert b.split()[1] in (b'float',b'float32')
                names.append(b.split()[-1].decode())
            if b.strip()==b'end_header':break
        assert all(k in names for k in 'x y z scale_0 scale_1 scale_2 opacity rot_0 rot_1 rot_2 rot_3 f_dc_0 f_dc_1 f_dc_2'.split())
        assert src.tell()+4*n*len(names)==f.stat().st_size
        read_n=0
        while True:
            buf=src.read(32768*len(names)*4)
            if not buf:break
            h.update(buf);x=np.frombuffer(buf,dtype='<f4').reshape(-1,len(names))
            assert np.isfinite(x).all(),(method,t,read_n)
            assert np.all((x[:,[names.index('rot_'+str(i)) for i in range(4)]]**2).sum(1)>0)
            read_n+=len(x)
    assert read_n==n and h.hexdigest()==m['ply']
    return dict(method=method,key=t,n=n,path=str(f.relative_to(ROOT.parent)),bytes=f.stat().st_size,sha=h.hexdigest())
if __name__=='__main__':
    results=[]
    for method in sys.argv[1:] or ['fs','geo','splat']:
        records=[check(method,r) for r in plan()]
        print(method,len(records),sum(r['n'] for r in records),flush=True)
        atomic(ROOT/('audit-'+method+'.json'),records)
