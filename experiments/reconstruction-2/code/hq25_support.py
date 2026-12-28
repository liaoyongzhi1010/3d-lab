"""Two exploratory paired tests. Remove RGB only where the source has no projected surface."""
from hq25_render import root,prev,base,rows,sha256,np,Image,sys,Path,digest,json
import shutil
other=base/'support'
test=[38,123]
def prepare(r):
    from unittest.mock import patch
    import gate,cv2
    from detail20_run import paths
    k=r['scene']
    old=base/k
    out=other/k
    if (out/'condition.json').exists():return
    (out/'A').mkdir(exist_ok=True,parents=True)
    for p in ['source.png','poses.npz']:shutil.copyfile(old/p,out/p)
    source=np.asarray(Image.open(prev/'init'/k/'wide.png'),dtype='f')/255
    z=np.load(prev/'init'/k/'wide_depth.npy')
    z[:,28:-28]=np.load(paths(r['n'],False)[1]/'depth_layers.npy')[0]
    cam=np.load(out/'poses.npz')
    K,T=cam['center'].copy(),cam['T']
    K[:,0,2]+=28
    y,x=np.mgrid[:320,:568].astype('f')
    area=[]
    with patch.multiple(gate,W=568,xx=x,yy=y):
        for j in range(1,25):
            _,seen,_=gate.project(source,z,K[0],K[j],T[j])
            # Width is 568.888... in this grid. Extend just the outer half-pixel.
            mask=cv2.warpAffine(seen.astype('uint8'),np.array([[1.8,0,1.2],[0,1.8,.4]]),(1024,576),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE).astype(bool)
            file=f'{j:02d}.png'
            img=np.array(Image.open(old/'A'/file))
            area.append(float((~mask).mean()))
            img[~mask]=0
            Image.fromarray(img).save(out/'A'/file)
            if j==24:np.save(out/'seen.npy',mask)
    paths=[out/'source.png']+[out/'A'/f'{j:02d}.png' for j in range(1,25)]
    a=json.loads((old/'condition.json').read_text())
    assert digest(out/'source.png')==a['source_sha'] and digest(out/'poses.npz')==a['pose_sha']
    a.update(parent=a['input_hash'],protocol='same high-res Gaussian guide but zero at source z-buffer holes',unknown=area,
             input_hash=sha256(b''.join(p.read_bytes() for p in paths)).hexdigest(),mask_code=digest(Path(__file__)))
    (out/'condition.json').write_text(json.dumps(a,indent=2))
    print('area',r['n'],area[-1])
def generate(r):
    import hq25_video as vc
    vc.base=other
    vc.run(r)
def score(r):
    from hq25_score import getimages,table,center,pack,torch,lpips,dump,font,ImageDraw,dir,names
    k=r['scene']
    out=other/k
    v=getimages(r)
    assert (out/'video/complete.json').exists()
    v['support']=pack(center(out/'video/24.png'))
    v['condition']=pack(center(out/'A/24.png'))
    a=np.load(prev/k/'mask.npz')
    m={name:a[name] for name in ['visible','unseen']}
    m['full']=np.ones_like(m['visible'],bool)
    with torch.no_grad():
        net=lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
        sp=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).cpu().eval()
        rec=[]
        for g in ['W','raw','support']:
            for row in table(other,g,v[g],v['GT'],m,net,sp):
                rec.append(dict(n=r['n'],scene=k,**row))
                if row['region']=='unseen':print(r['n'],g,row)
    dump(dir/f"support_{r['n']}.csv",rec)
    x,y=r['x'],r['y']
    im=Image.new('RGB',(1640,676),'white')
    pen=ImageDraw.Draw(im)
    pen.text((10,7),f"{names[r['n']]}    /    {r['angle']:.2f}°    仅改变高斯引导图中无观测区域的处理",fill='#163649',font=font(26))
    for i,(g,t) in enumerate([('render','Flash3D'),('raw','完整高斯引导'),('support','仅保留有观测的引导'),('GT','同机位实拍')]):
        left=10+408*i
        pic=Image.fromarray(v[g])
        pen.text((left+198,53),t,font=font(22),fill='#163649',anchor='mt')
        im.paste(pic.resize((396,248),Image.Resampling.LANCZOS),(left,90))
        pen.rectangle((left+round(396*x/512),90+round(y*248/320),left+round(396*(x+159)/512),90+round(248*(y+119)/320)),outline='#e92624',width=3)
        im.paste(pic.crop((x,y,x+160,y+120)).resize((396,297),Image.Resampling.LANCZOS),(left,353))
    im.save(dir/f"support_{r['n']}.jpg",quality=96,subsampling=0)
if __name__=='__main__':
    for r in rows:
        if r['n'] in test and (len(sys.argv)==2 or str(r['n'])==sys.argv[2]):
            dict(prepare=prepare,generate=generate,score=score)[sys.argv[1]](r)
