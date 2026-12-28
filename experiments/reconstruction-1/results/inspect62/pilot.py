"""Recompute a small control from the previous independent depth-model comparison."""
from fusion import *
import torch,shutil
for name in ['W98','W101','T10','T11','T12','W118','W116','W117']:
    b=Path('../depth35')/name;d=Path('pilot')/name;d.mkdir(parents=True,exist_ok=True)
    gs=[t.numpy() for t in torch.load(b/'tre-field.pt',weights_only=True,map_location='cpu')]
    raw=torch.load(b/'tre-native.pt',weights_only=True,map_location='cpu')
    m=raw[3].numpy()>=1/255
    c=np.clip(.5+.28209479177*raw[-1].numpy()[m],0,1)
    assert len(c)==len(gs[0])
    np.savez(d/'scene.npz',p=gs[0],q=gs[1],s=gs[2],o=gs[3],c=c)
    for src,k in [('A42','A'),('input','input'),('tgs-rgb','F')]:shutil.copyfile(b/(src+'.png'),d/(k+'.png'))
    (d/'gaussian.json').write_text(json.dumps(dict(src=sha(d/'input.png'),archive=sha(d/'scene.npz'))))
    evaluate(d)
    shutil.copyfile(b/'GT.png',d/'GT.png')
    (d/'source.json').write_text(json.dumps(dict(tgs=json.loads((b/'tgs-rgb.json').read_text()),tre=json.loads((b/'tre.json').read_text())),indent=2)+'\n')
