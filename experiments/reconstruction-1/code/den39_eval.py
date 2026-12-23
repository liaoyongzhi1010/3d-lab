"""Only this stage reads true depth/RGB, after inference. Never used to pick images."""
from den39_plan import *
from real37_eval import mask,agreement
from four_eval import covisible
from depth34_eval import ssim
from transformers import Dinov2Model
import torch, cv2, numpy as np, time
import torch.nn.functional as F
ROOT=LAB/'results/pilot-v1'
def images(path):
    return np.array(Image.open(path).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
def crop(rgb,m):
    y,x=np.where(m)
    if not len(y):raise ValueError('no object')
    x0,x1=x.min(),x.max()+1
    y0,y1=y.min(),y.max()+1
    size=int(max(x1-x0,y1-y0)*1.22)
    out=np.full((size,size,3),127,dtype='uint8')
    u=(size-x1+x0)//2;v=(size-y1+y0)//2
    out[v:v+y1-y0,u:u+x1-x0]=np.where(m[...,None],rgb,127)[y0:y1,x0:x1]
    return np.array(Image.fromarray(out).resize((224,224),Image.Resampling.BICUBIC))

@torch.inference_mode()
def embed(net,ims):
    inputs=torch.tensor(np.stack(ims),device='cuda').float().permute(0,3,1,2)/255
    mean=inputs.new_tensor([.485,.456,.406])[None,:,None,None]
    std=inputs.new_tensor([.229,.224,.225])[None,:,None,None]
    vec=net((inputs-mean)/std).last_hidden_state[:,0]
    return F.normalize(vec,dim=1)

def rgb_grid(x):
    return x.reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3)
def truth(d,info):
    name=info['source']
    if info['collection']=='GSO':
        path=LAB/'datasets/pilot-v1/evaluation'/name/'gt.npz'
        if not (d/'GT.png').exists():
            from render_gso import load_mesh,render
            obj=LAB/'datasets/gso'/name
            mesh=load_mesh(obj/'model.obj')
            tex=np.array(Image.open(obj/'texture.png').convert('RGB'))
            refs=[]
            with np.load(path) as q:
                for e,k,ma in zip(q['view'],q['K'],q['mask']):
                    _,m,uv,*_=render(mesh,e,k,320)
                    assert np.array_equal(m,ma)
                    ij=(np.clip(uv,0,1)*(np.array(tex.shape[1::-1])-1)).round().astype(int)
                    rgb=np.full((320,320,3),127,'uint8')
                    rgb[m]=tex[tex.shape[0]-1-ij[:,1],ij[:,0]]
                    refs.append(rgb)
            Image.fromarray(rgb_grid(np.stack(refs))).save(d/'GT.png')
    else:
        folder=ROOT/'report/depth34'/name
        path=folder/'truth.npz'
        if not (d/'GT.png').exists():(d/'GT.png').write_bytes((folder/'GT.png').read_bytes())
    ref=images(d/'GT.png')
    with np.load(path) as gt:ma=gt['mask']
    return ref,ma,*covisible(path)
def measure_gt(d,s,gt,src,dst,reference,masks,imgs,common):
    res={}
    m=masks[s]
    fg=m.ravel()
    pos=fg[src]&fg[dst]
    miss=fg[src]^fg[dst]
    img=imgs[s].astype('f')
    pred=img.reshape(-1,3)/255.
    # Measure changes on the same set of co-visible points for all arms.
    diff=np.abs(pred[src[common]]-pred[dst[common]]).mean()
    err=((img-reference.astype('f'))/255.)**2
    psnr=np.mean([-10*np.log10(x[t].mean()) for x,t in zip(err,gt)])
    res.update(co_conflict=float(miss.mean()),both_visible=float(pos.mean()),both_missing=float((~(fg[src]|fg[dst])).mean()),
        silhouette_iou=float(np.mean((m & gt).sum((1,2))/(m|gt).sum((1,2)))),
        fg_ssim=float(np.mean([ssim(x,y,t) for x,y,t in zip(img,reference,gt)])),fg_psnr=float(psnr),
        pair_rgb_l1=float(diff),shared_fraction=float(common.mean()),point_pairs=int(len(src)))
    assert abs(res['co_conflict']+res['both_visible']+res['both_missing']-1.)<1.e-6
    # In GT coordinates only. Color each projected GT pixel by its incident pairs.
    votes=np.bincount(src,minlength=m.size)
    bad=np.bincount(src,weights=miss.astype('f'),minlength=m.size)
    lost=np.bincount(src,weights=(~(fg[src]|fg[dst])).astype('f'),minlength=m.size)
    col=np.tile(np.array([21,38,55],np.uint8),(m.size,1))
    col[votes>0]=[69,180,159]
    col[(votes>0)&(lost>=.5*votes)]=[242,177,76]
    col[(votes>0)&(bad>=.34*votes)]=[248,74,59]
    Image.fromarray(rgb_grid(col.reshape(m.shape+(3,)))).save(d/f'{s}-truthmap.png')
    return res
def evaluate(net,c,seed,arm):
    d=D/c
    tag=arm+str(seed)
    tags=['B'+str(seed),tag]
    info=read(d/'source.json')
    ref=np.array(Image.open(d/'input.png').convert('RGBA'))
    batch=[crop(ref[:,:,:3],ref[:,:,3]>127)]
    meta={k:read(d/(k+'.json')) for k in tags}
    for k,m in meta.items():
        assert m['seed']==seed and m['scale']==.5 and m['steps']==36
        assert m['depth']==sha(d/'raw.png')
        assert m.get('input',m.get('reference'))==info['sha_input']==sha(d/'input.png')
        assert m['rgb']==sha(d/(k+'.png'))
    assert meta[tag]['active']==25 and meta[tag]['rgb']!=meta[tags[0]]['rgb']
    imgs={k:images(d/(k+'.png')) for k in tags}
    masks={k:np.stack([mask(im) for im in imgs[k]]) for k in tags}
    for k in tags:batch.extend([crop(im,m) for im,m in zip(imgs[k],masks[k])])
    if group(c)!='YCB':
        gt_rgb,gt,src,dst=truth(d,info)
        shared=np.logical_and.reduce([a.ravel() for a in masks.values()])
        common=shared[src]&shared[dst]
        assert common.sum()>20
        batch.extend([crop(im,m) for im,m in zip(gt_rgb,gt)])
    vec=embed(net,batch)
    rows=[]
    for i,k in enumerate(tags):
        m=masks[k]
        diag,_=agreement(m)
        f=vec[1+i*6:7+i*6]
        row=dict(obj=c,seed=seed,group=group(c),arm=k[0],sha256=meta[k]['rgb'],
            input_cos=float((f@vec[0]).mean()),area=float(m.sum((1,2)).mean()),
            **{key:float(np.mean([a[key] for a in diag])) for key in ['err0','err1','err3']})
        if group(c)!='YCB':
            row.update(measure_gt(d,k,gt,src,dst,gt_rgb,masks,imgs,common))
            row['gt_cos']=float((f*vec[-6:]).sum(1).mean())
        rows.append(row)
    score='co_conflict' if group(c)!='YCB' else 'err1'
    dest=d/f'metrics{tag}.json'
    tmp=dest.with_suffix('.partial')
    tmp.write_text(json.dumps(rows,indent=2));tmp.replace(dest)
    print('SCORE',c,tag,*(round(r[score]*100,3) for r in rows),*(round(r.get('fg_ssim',r['input_cos']),4) for r in rows),flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    model=Dinov2Model.from_pretrained(str(LAB/'checkpoints/dinov2-base'),local_files_only=True).eval().cuda()
    arm=sys.argv[1] if len(sys.argv)>1 else 'G'
    for _ in range(230):
        for s in SEEDS:
            for c in CASES:
                d=D/c
                if (d/f'{arm}{s}.json').exists() and (d/f'B{s}.json').exists() and not (d/f'metrics{arm}{s}.json').exists():
                    evaluate(model,c,s,arm)
        if len(list(D.glob(f'*/metrics{arm}*.json')))==len(CASES)*len(SEEDS) or '--wait' not in sys.argv:break
        time.sleep(4)
    print('measured',len(list(D.glob(f'*/metrics{arm}*.json'))))
