from mv41_base import *
import torch
from torch.nn.functional import avg_pool2d
for c in sys.argv[1:]:
    d=D/c
    path=d if c in os.environ['ADD47'].split() else Path(os.environ['OLD'])/c
    with np.load(path/'raw.npz') as z:
        a=torch.tensor(z['confidence'],device='cuda',dtype=torch.float32)[:,None]
    a=avg_pool2d(a.clamp(0,1),8,8)
    md=read(d/'P.json')
    assert sha(path/'raw.npz')==md['weights']
    assert np.array_equal(np.array(Image.open(d/'confidence.png')), (a*255).round().byte().cpu().numpy().reshape(3,2,40,40).transpose(0,2,1,3).reshape(120,80))
    target=Path('maps')/(c+'.json')
    target.parent.mkdir(exist_ok=True)
    dump(target,dict(origin=md['weights'],values=a.flatten().cpu().tolist()))
    assert torch.equal(a,torch.tensor(read(target)['values'],device='cuda').view_as(a))
    print('checked',c,flush=True)
