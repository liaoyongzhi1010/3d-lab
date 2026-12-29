"""Pinned PR-IQA inference on the server. Run partial and score in separate processes."""
from trust7_common import *
from unittest.mock import patch
import sys,torch,time,subprocess
from safetensors.torch import load_file
import inference as api
stage=sys.argv[1]
assert stage in ['partial','score']
weights=root/'models/priqa';code=root/'code/priqa'
proto=Path(__file__).parent/'priqa/protocol.json'
assert digest(weights/'priqa.safetensors')==json.loads(proto.read_text())['weights_sha256']
def free():
    return int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits']))
while free()<22000:time.sleep(30)
torch.cuda.set_per_process_memory_fraction(.20)
torch.manual_seed(123)
torch.cuda.reset_peak_memory_stats()
ts=time.monotonic()
def hub(repo,name,*args,**kwargs):
    sub,w={'dinov2_vits14':('dinov2','dinov2_vits14_pretrain.pth'),'loftup_dinov2s':('loftup','loftup.bin')}[name]
    m=original(str(code/sub),name,source='local',pretrained=False)
    m.load_state_dict(torch.load(weights/w,map_location='cpu',weights_only=True),strict=True)
    return m
if stage=='partial':
    import pr_iqa.partial_map as pm
    from vggt.models.vggt import VGGT
    def vggt(*a,**kw):
        model=VGGT()
        model.load_state_dict(load_file(weights/'vggt.safetensors'),strict=True)
        return model
    original=torch.hub.load
    with patch.object(torch.hub,'load',hub),patch.object(VGGT,'from_pretrained',vggt):
        metric=pm.FeatureMetric(img_size=224,use_vggt=True,use_loftup=True).cuda().eval()
else:
    model=api.build_priqa(out_channels=1)
    model.load_state_dict(load_file(weights/'priqa.safetensors'),strict=True)
    model.cuda().eval()
    def rgb(path):return api.RGB_TRANSFORM(Image.open(path).convert('RGB'))[None]
records=list(trials())
assert len(set(r['scene'] for r in records))==len(records)==9
for r in records:
    start=time.monotonic()
    out=dest/r['name'];out.mkdir(exist_ok=True)
    if stage=='score':assert json.loads((out/'partial.json').read_text())['inputs']==inputs(r)
    report=dict(name=r['name'],scene=r['scene'],stage=stage,angle=r['angle'],inputs=inputs(r),
                sha=digest(Path(__file__)),protocol=digest(proto))
    for g in ('A','V'):
        while free()<12000:time.sleep(20)
        path=out/(g+'_partial.npz')
        if stage=='partial':
            with patch.object(pm,'FeatureMetric',lambda **kwargs:metric):
                t,m=api.generate_partial_map(str(r[g]),str(r['src']))
            assert t.shape==m.shape==(1,1,256,256) and torch.isfinite(t).all() and m.any()
            np.savez_compressed(path,partial=t.numpy(),mask=m.numpy())
            report[g]=float(m.mean())
        else:
            t=np.load(path)
            with patch.object(api,'minmax01',lambda x:x):
                q=api.predict_quality_map(model,torch.tensor(t['partial']),rgb(r[g]),rgb(r['src']),torch.tensor(t['mask']))
            assert q.shape==(256,256) and np.isfinite(q).all() and q.std()>0
            raw=torch.nn.functional.interpolate(torch.tensor(q)[None,None],size=(320,512),mode='bilinear',align_corners=False)[0,0].numpy()
            np.save(out/(g+'.npy'),raw)
            report[g]=digest(out/(g+'.npy'))
    torch.cuda.synchronize()
    report.update(seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (out/(stage+'.json')).write_text(json.dumps(report,indent=2))
    print(stage,r['name'],report['seconds'],report['peak_mib'],flush=True)
(dest/(stage+'.json')).write_text(json.dumps(dict(stage=stage,seconds=time.monotonic()-ts,peak_allocated=torch.cuda.max_memory_allocated()/2**20,peak_reserved=torch.cuda.max_memory_reserved()/2**20)))
