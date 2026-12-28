"""Development-only tradeoff between contrast and correspondence with the photographed edges."""
from key20_color import *
import key20_summary as au
from region500_metrics import dump,read,cuts
ecd=hashlib.sha256(Path(__file__).read_bytes()+hashcode.encode()).hexdigest()
# low band, high band, blur radius, anchoring, transfer type
candidates={'Contour':(.15,.90,3.,.16,'base'),'Trim':(.10,.85,2.,.22,'clip'),
    'Crisp':(.06,1.2,1.,.20,'clip'),'Rim':(.04,1.4,1.,.24,'line'),
    'Ridge':(.0,2.,.9,.21,'line'),'FrameSoft':(.18,.90,3.,.2,'taper'),
    'Tone':(.25,.72,6.,.21,'taper'),'SharpMask':(.15,1.,3.,.18,'line'),
    'Shape':(.4,.85,10.,.2,'taper'),'TonePlain':(.35,.72,5.,.2,'base')}
def transfer(R,U,F,A,need,m,src,cfg):
    lo,hi,radius,b,kind=cfg
    B=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
    prior=cv2.GaussianBlur(src.mean(1)[:,None,:],(1,125),sigmaX=21,sigmaY=21)
    Z=(1-b)*B(R,2.)+b*prior
    broad=B(U,radius)
    detail=U-broad
    weight=hi*np.ones_like(F)
    if kind in ('clip','line','taper'):weight*=np.sqrt(F)
    if kind=='taper':weight*=.50+.50*A
    if kind=='line':
        # Suppress isolated texture. Robust strength at edge locations.
        strength=cv2.magnitude(cv2.Sobel(U.mean(2),cv2.CV_32F,1,0),cv2.Sobel(U.mean(2),cv2.CV_32F,0,1))
        weight*=(.15+.85*np.clip(cv2.dilate(strength,np.ones((3,3),'uint8'))/.7,0,1))
    if kind in ('line','clip'):detail=np.clip(detail,-.16,.16)
    return (Z+lo*(broad-Z)+weight[...,None]*detail).clip(0,1),weight
def apply(test,r,groups,save):
    with patch.multiple(pl,calc=transfer,digest2=ecd):pl.runplus(test,r,groups,save)
def report(test,rec,groups,title,ref):
    edges=[]
    for r in rec:
        k=r['scene']
        folder=base/k
        gt=read(ref(r))
        m=np.load(folder/'mask.npz')['unseen']
        for g in groups:
            im=read(folder/(g+'.png'))
            edges.append(dict(scene=k,group=g,**au.stats(gt,im,m)))
    em=[dict(**key,**{m:np.mean([e[m] for e in vals]) for m in ['found','unsupported','total_gt','precision','recall','f1']}) for key,vals in cuts(edges,['group'])]
    dump(base/(title+'_edges.csv'),edges)
    dump(base/(title+'_edge_macro.csv'),em)
if __name__=='__main__':
    if sys.argv[1]=='dev':
        for r in rows(False):apply(False,r,candidates,False)
    else:
        from key20_score import score
        score(False,list(candidates),'edge_dev')
        report(False,rows(False),candidates,'edge_dev',lambda r:base/r['scene']/'GT.png')

