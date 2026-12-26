"""Independent RGB diagnostic. Sobel intensity inside the foreground; same frozen points."""
from input_gap import *
from scipy.ndimage import minimum_filter,sobel
def inner_edges(p):
    with Image.open(p) as im:
        m=np.asarray(im.getchannel('A'))>127
        L=np.asarray(im.convert('L'),dtype=np.float32)/255.
    interior=minimum_filter(m.astype('u1'),3)>0
    return np.where(interior,np.hypot(sobel(L,0),sobel(L,1)).clip(0,4)/4,0.)
def lookup(depth,field):
    S,L=map(tensor,camera());d=tensor(depth);g=tensor(field)
    y,x=torch.meshgrid(torch.arange(320,device='cuda',dtype=torch.float32)+.5,
                       torch.arange(320,device='cuda',dtype=torch.float32)+.5,indexing='ij')
    pix=torch.stack((x,y,torch.ones_like(x)),2)
    out=[]
    for j,(v,k) in enumerate(zip(*map(tensor,cameras()))):
        cam=(pix@torch.linalg.inv(k).T)*d[j,...,None]
        world=(cam-v[:3,3])@v[:3,:3]
        src=(world@S[:3,:3].T+S[:3,3])@L.T
        uv=(src[...,:2]/src[...,2:].clamp_min(1.e-8)).floor().long()
        accepted=(d[j]>0)&(src[...,2]>.05)&(uv.min(-1).values>=0)&(uv.max(-1).values<640)
        a,b=uv.clamp(0,639).unbind(-1)
        out.append(torch.where(accepted,g[b,a],0.))
        check=((world@v[:3,:3].T+v[:3,3])@k.T)[d[j]>0]
        assert float((check[:,:2]/check[:,2:]-pix[d[j]>0][:,:2]).abs().max())<.002
    return torch.stack(out).cpu().numpy()
def rank_add(thick,depth,gradient):
    M=depth>0
    rank=np.zeros_like(thick,dtype='f8')
    for s,m,r in zip(thick,M,rank):
        idx=np.flatnonzero(m)
        r.flat[idx[np.argsort(s.flat[idx],kind='stable')]]=(np.arange(len(idx))+.5)/len(idx)
    return pick(rank+gradient,M,np.zeros_like(M))
@torch.inference_mode()
def main():
    assert 'A6000' in torch.cuda.get_device_name()
    code=sha(Path(__file__))
    for group in ['dev','test']:
        for i in read(group+'.json'):
            src=Path('../inspect55/data')/i;dest=Path('data')/i
            record=read(dest/'record.json')
            output=dest/'edge.npz';meta=dest/'edge.json'
            if meta.exists() and read(meta)['script']==code and sha(output)==read(meta)['archive']:continue
            assert sha(src/'signals.npz')==record['signals'] and sha(src/'input.png')==record['input']
            assert record['script']==sha(Path('input_gap.py'))
            with np.load(src/'signals.npz') as f:depth=f['tgs'];thick=f['thick']
            edge=inner_edges(src/'input.png')
            values=lookup(depth,edge)
            result=rank_add(thick,depth,values)
            np.savez_compressed(output,edge=result.astype('u1'),gradient=values.astype('<f4'))
            meta.write_text(json.dumps(dict(id=i,device=torch.cuda.get_device_name(),script=code,
                archive=sha(output)),indent=2)+'\n')
            print(i,int(result.sum()),flush=True)
if __name__=='__main__':main()
