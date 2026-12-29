"""Re-render the existing TGS fields on CPU with no GT. The data loader checks historical hashes."""
from common import *
from splat import render
sys.path.insert(0,str(home.parent/'inspect69'))
from oracle import cameras
E,K=cameras()
E=np.concatenate((np.array([[[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]]],dtype='f'),E),0)
K=np.concatenate((K[:1],K),0)
root=Path(os.environ.get('THESIS3',str(Path.home()/'thesis'/'第三章')))
for item in plan:
    i=item['id']; src=home.parent/'inspect69/archive/inspect65/bases'/i
    p=next(root.glob(f'07-*/raw/{i}/gs_raw.npz'),None) or next(root.glob(f'02-*/geometry/{i}/gs_raw.npz'))
    h=read(home.parent/'inspect57/gen'/i/'record.json')
    assert sha(p)==h['gs'] and sha(src/'input.png')==h['input']
    out=home/'cpu'/i
    out.mkdir(exist_ok=True,parents=True)
    z,a=render(p,E,K,masked=False)
    fit=threshold(Image.open(src/'input.png'),a[0])
    F=encode(z[1:],a[1:],.5)
    img=np.asarray(Image.open(src/'raw.png'))
    assert np.array_equal(img[...,3],F[...,3])
    replay=int((F[...,0]!=img[...,0]).sum())
    Image.fromarray(img).save(out/'F.png')
    new=encode(z[1:],a[1:],fit['t']) if fit['t']!=.5 else img
    Image.fromarray(new).save(out/'K.png')
    info=dict(id=i,input=h['input'],gs=h['gs'],F_fit=fit,replay_pixels=replay)
    for arm in ['F','K']:info[arm]=sha(out/(arm+'.png'))
    write(out/'meta.json',info)
print('Calibrated',len(plan),'objects, source only.')
