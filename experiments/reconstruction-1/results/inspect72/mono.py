"""Two inference passes on the input only. No target data or GT."""
from common import *
import numpy as np
from PIL import Image
import torch
from moge.model.v1 import MoGeModel

@torch.inference_mode()
def run():
    dev=sys.argv[1]
    if dev=='cuda':
        from guard import unsafe
        while unsafe():time.sleep(2)
        assert 'A6000' in torch.cuda.get_device_name()
        torch.cuda.set_per_process_memory_fraction(.20)
    path=Path(os.environ['MOGE'])
    net=MoGeModel.from_pretrained(str(path)).eval().to(dev)
    print("MODEL",dev,flush=True)
    for i in dict.fromkeys(['H05','X214','X082','N10','X212','X162']+[t['id'] for t in plan]):
        out=Path('mono')/i;out.mkdir(exist_ok=True,parents=True)
        if (out/'meta.json').is_file():continue
        src=base(i)/'input.png'
        assert sha(src)==read(Path('../inspect57/gen')/i/'record.json')['input']
        im=Image.open(src).convert('RGBA')
        assert im.size==(640,640)
        bg=Image.new('RGBA',im.size,'white')
        x=torch.from_numpy(np.array(Image.alpha_composite(bg,im).convert('RGB'))).permute(2,0,1).to(dev).float()/255.
        t=time.monotonic(); ds=[]
        for flip in (False,True):
            y=net.infer(x.flip(-1) if flip else x, fov_x=47.1,num_tokens=1200,apply_mask=False,use_fp16=False)
            z=y['depth']
            if flip:z=z.flip(-1)
            ds.append(z.float().reshape(320,2,320,2).mean((1,3)).cpu().numpy())
        assert np.isfinite(ds).all()
        np.savez_compressed(out/'z.npz',z=np.stack(ds))
        dump(out/'meta.json',dict(id=i,model='microsoft/moge-vitl',source=sha(src),script=sha(__file__),device=dev,seconds=round(time.monotonic()-t,2),sha=sha(out/'z.npz')))
        print('MOGE',i,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':run()
