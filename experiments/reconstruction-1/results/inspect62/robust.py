"""Consistency projection after generation. Outputs are labeled re-renders. No GT is used."""
from raster import *
from scipy.special import expit
def field(q):
    a=1.-q[:,:,:,3:4]
    return q[:,:,:,:3]/np.maximum(a,1.e-6),a
def write(out,q):
    rgb=q[:6,:,:,:3]+q[:6,:,:,3:]*(128/255)
    Image.fromarray(grid(np.clip(rgb*255+.5,0,255).astype('uint8'))).save(out)
def evaluate(d):
    # First six cameras are the generated views. The last is the observed input.
    load=lambda name:np.asarray(Image.open(d/(name+'.png')))
    inp=cv2.resize(load('input'),(320,320),interpolation=cv2.INTER_AREA)
    views=tiles(load('A')[:,:,:3])
    masks=np.stack([*(fg(i) for i in views),inp[:,:,3]>127])
    images=np.concatenate([views,inp[None,:,:,:3]]).astype('f')/255
    h=json.loads((d/'gaussian.json').read_text())
    assert sha(d/'input.png')==h['src'] and sha(d/'scene.npz')==h['archive']
    with np.load(d/'scene.npz') as x:p,q,s,o,c=[x[k] for k in 'pqsoc']
    render0=render(p,q,s,o,c,E)
    write(d/'prior.png',render0)
    ref,alpha=field(render0)
    # The depth of the expected point equals the first depth moment for a fixed camera.
    xyz_map=field(render(p,q,s,o,p,E))[0]
    zm=[xyz_map[j]@e[2]+2. for j,e in enumerate(E)]
    delta=np.zeros_like(c)
    total=np.zeros(len(p),'f')
    misses=np.zeros(len(p),np.int32)
    src_score=np.full(len(p),-1.,'f')
    for j,e in enumerate(E):
        xyz=p@e.T;xyz[:,2]+=2
        x,y=(xyz[:,:2]*f/xyz[:,2:]+159.5).T
        # Sample at projected centers in bounded stripes (OpenCV dimension limit).
        def value(a):
            return np.concatenate([sample(a,x[k:k+26000,None],y[k:k+26000,None])[:,0] for k in range(0,len(x),26000)])
        alpha_v=value(alpha[j,:,:,0])
        m=value(sdf(masks[j]))
        weight=np.exp(-np.minimum(20.,((xyz[:,2]-value(zm[j]))/.028)**2))*np.clip(alpha_v/.6,0.,1.)
        support=weight*np.clip((m+1.)/4.,0.,1.)
        diff=value(images[j]-ref[j])
        # Bounded residual and soft outlier rejection, shared by every projection.
        norm=np.sqrt((diff**2).mean(1))
        strength=support/(1.+(norm/.065)**2)
        if j==6:
            src_score=m
            strength*=3.
        else:
            misses+=(m< -4)&(weight>.35)
        delta+=strength[:,None]*diff
        total+=strength
    # A point outside the input silhouette has no support from the observation.
    # Do not remove hidden points merely because another generated camera disagrees.
    op=o*np.where(misses>=2,expit((src_score+2.5)/1.),1.)
    rgb=np.clip(c+delta/(1.+total[:,None]),0.,1.)
    write(d/'supported.png',render(p,q,s,op,c))
    write(d/'robust.png',render(p,q,s,op,rgb))
    rec=dict(src=h['src'],A=sha(d/'A.png'),archive=h['archive'],code=sha(Path(__file__)),n=len(o),mean_color_shift=float(np.abs(rgb-c).mean()),opacity_retained=float(op.sum()/o.sum()),outputs={k:sha(d/(k+'.png')) for k in ['prior','supported','robust']})
    (d/'robust.json').write_text(json.dumps(rec,indent=2)+'\n')
    print('FUSED',d.name,round(rec['mean_color_shift'],3),round(rec['opacity_retained'],3))
if __name__=='__main__':
    for i in sys.argv[1:] or json.loads(Path('ids.json').read_text()):
        d=Path('cases')/i
        if (d/'gaussian.json').is_file() and not (d/'robust.json').exists():evaluate(d)
