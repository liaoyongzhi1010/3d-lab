"""Follow-up to input_gap.py. Same input gaps, now check per-pixel expected surface positions."""
from input_gap import *
def surface(depth,gaps):
    S,L=map(tensor,camera());d=tensor(depth);g=tensor(gaps)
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
        out.append(accepted&(g[b,a]>.5))
        check=((world@v[:3,:3].T+v[:3,3])@k.T)[d[j]>0]
        assert float((check[:,:2]/check[:,2:]-pix[d[j]>0][:,:2]).abs().max())<.002
    return torch.stack(out).cpu().numpy()
@torch.inference_mode()
def main():
    assert 'A6000' in torch.cuda.get_device_name()
    code=sha(Path(__file__))
    for group in ['dev','test']:
        for i in read(group+'.json'):
            src=Path('../inspect55/data')/i;dest=Path('data')/i
            record=read(dest/'record.json')
            output=dest/'surface.npz';meta=dest/'surface.json'
            if meta.exists() and read(meta)['script']==code and sha(output)==read(meta)['archive']:continue
            assert sha(src/'signals.npz')==record['signals'] and sha(src/'input.png')==record['input']
            assert sha(dest/'detection.npz')==record['archive'] and record['script']==sha(Path('input_gap.py'))
            with np.load(dest/'detection.npz') as z:gaps=z['gap']
            with np.load(src/'signals.npz') as f:depth=f['tgs'];thick=f['thick']
            marked=surface(depth,gaps)
            combined=pick(thick,depth>0,marked)
            np.savez_compressed(output,projected=marked.astype('u1'),guided=combined.astype('u1'))
            meta.write_text(json.dumps(dict(id=i,device=torch.cuda.get_device_name(),script=code,
                archive=sha(output),evidence=int(marked.sum())),indent=2)+'\n')
            print(i,int(marked.sum()),flush=True)
if __name__=='__main__':main()
