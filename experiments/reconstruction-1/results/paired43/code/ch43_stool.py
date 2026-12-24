"""Recover both archived seeds for tracks3/10 without any class-specific fitting."""
from mv41_base import *
from pipeline import cameras
from mv41_geometry import run
base=R/'report/depth34/T10'
if __name__=='__main__':
    for c,s in [('T10',42),('T10s2718',2718)]:
        d=D/c;d.mkdir(parents=True,exist_ok=True)
        for p,k in [('input.png','input.png'),('reference.png','reference.png'),('A%d.png'%s,'A.png'),('GT.png','GT.png')]:
            shutil.copyfile(base/p,d/k)
        prev=read(R/'tracks3/10/A'/str(s)/'generate.json')
        assert prev['sha256']==sha(d/'A.png') and prev['options']['steps']==36
        assert sha(d/'input.png')==sha(LAB/'datasets/pilot-v1/tracks3/10/input.png')
        with np.load(base/'truth.npz') as z:
            assert all(np.allclose(z[name],a) for name,a in zip(('view','K'),cameras()))
            pack((np.repeat(z['mask'][...,None],3,-1)*255).astype('uint8')).convert('1').save(d/'gt-mask.png')
        assert np.array_equal(grid(d/'GT.png'),np.load(LAB/'datasets/pilot-v1/tracks3/10/eval_rgb.npy'))
        dump(d/'source.json',dict(ID=c,seed=s,split='tracks3',object='10',input_sha=sha(d/'input.png'),reference_sha=sha(d/'reference.png')))
        dump(d/'GT.json',dict(rgb=sha(d/'GT.png')))
        dump(d/'A.json',dict(arm='A',steps=36,seed=s,rgb=sha(d/'A.png'),input=sha(d/'input.png'),reference=sha(d/'reference.png')))
    if 'prepare' not in sys.argv:
        run(['T10'])
        for name in ('fit.json','camera.json','raw.png','raw.npz','gs_raw.npz','opt.png','opt.npz','gs_opt.npz'):
            shutil.copyfile(D/'T10'/name,D/'T10s2718'/name)
