"""Factorial, diagnostic only. Separate half-step resampling and visible-region colour bias."""
from detail20_lift import devrows,rows,files,base,np,cv2,f,sys
from key20_trust import maps,grid
from region500_metrics import dump,cuts
def audit(pilot):
    res=[]
    for r in devrows() if pilot else rows():
        folder,_,b=files(r,pilot)
        info=maps(folder)
        path=folder/'sweep'
        a,prev=[f.rgb(path/'video'/v) for v in ('24.png','23.png')]
        gray=lambda v:cv2.cvtColor(np.rint(v*255).astype('uint8'),cv2.COLOR_RGB2GRAY)
        flow=cv2.calcOpticalFlowFarneback(gray(a),gray(prev),None,.5,4,15,4,5,1.2,0)
        remap=lambda v:cv2.remap(v,grid-.5*flow,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        ref=f.rgb(path/'A/24.png')
        seen=np.load(path/'24.npz')['visible']&(ref.max(2)>.01)
        bias=np.median((a-ref)[seen],axis=0).clip(-.15,.15)
        corrected=np.clip(a-bias,0,1)
        assert np.max(np.abs(remap(corrected)-info['video']))<1e-5
        masks=np.load(folder/'mask.npz')
        gt=f.rgb(folder/'GT.png')
        for region in ['visible','unseen']:
            m=masks[region]&info['valid']
            for name,pic in [('raw',a),('flow',remap(a)),('colour',corrected),('both',info['video']),('W',f.rgb(b/'W.png'))]:
                res.append(dict(n=r['n'],scene=r['scene'],region=region,group=name,mae=np.abs(gt-pic)[m].mean(),
                    bias=(pic-gt)[m].mean(),saturation=(pic[m]>.99).mean()))
    prefix='bias_'+('pilot' if pilot else 'main')
    dump(base/(prefix+'_scenes.csv'),res)
    summary=[dict(**key,n=len(g),**{j:np.mean([v[j] for v in g]) for j in ['mae','bias','saturation']}) for key,g in cuts(res,['region','group'])]
    dump(base/(prefix+'_macro.csv'),summary)
if __name__=='__main__':audit(sys.argv[1]=='pilot')
