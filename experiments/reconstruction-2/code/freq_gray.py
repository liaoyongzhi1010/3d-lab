"""Change only the optical-flow grayscale convention. Original caches stay intact."""
import numpy as np, cv2, sys, hashlib, json
from pathlib import Path
from unittest.mock import patch
from freq_fit import idx,rep,f
from gate import temporal
def fix(n,fit):
    k,b,d,a,gen,held=f.paths(n,True)
    f.check(b,a,gen,held)
    folder=f.folder(b)
    output=folder/'rgb_flow'
    output.mkdir(exist_ok=True)
    if not fit:
        frames={i:f.rgb(f.pcdir(b)/'video'/f'{i:02}.png') for i in gen[1:]}
        for j,i in enumerate(gen[1:],1):
            V=frames[i]
            base=np.load(folder/'maps'/f'{i:02}.npz')['base']
            color=np.exp(-(cv2.GaussianBlur(abs(base-V).mean(2),(0,0),6)/.22)**2)
            c=np.mean([temporal(V[:,:,::-1],frames[gen[t]][:,:,::-1]) for t in (j-1,j+1) if 0<t<len(gen)],axis=0)
            np.save(output/f'{i:02}.npy',(c*color).astype('f'))
        print('ready',k,flush=True)
        return
    actual=f.supervise
    order=iter(gen[1:])
    def change(tag,lam,arrays):
        assert tag=='RGB'
        i=next(order)
        val=f.torch.as_tensor(np.load(output/f'{i:02}.npy'),device='cuda')[None]
        return actual('D',lam,(*arrays[:-1],val))
    report=f.report
    def log(t,path,**kw):
        report(t,path,flow_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**kw)
    with patch.object(f,'supervise',change),patch.object(f,'report',log):
        f.run(n,True,['RGB_60'])
if __name__=='__main__':
    if sys.argv[1]=='score':
        import single_score as s
        tags=['D_60','RGB_60']
        costs=s.prepare_eval(True,idx(True),tags)
        s.rep=s.ev.reports=rep
        s.dump(rep/'held_gray_cost.csv',costs)
        s.ev.score('held_gray',tags)
        s.summarize('held_gray','RGB_60')
        for row in s.load(rep/'held_gray_macro.csv'):
            if row['region']=='new':print(row)
    else:
        for n in idx(True):fix(n,sys.argv[1]=='fit')
