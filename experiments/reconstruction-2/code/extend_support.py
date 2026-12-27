from extend_fit import *
import scene as sc
from extend_inputs import OUT
from PIL import Image
@torch.no_grad()
def check(n,method):
    k,b,d,a,gen,held=paths(n)
    i=gen[-1]
    out=R/k/method
    K,T=a["K"][i],a["T"][i]
    fx,fy=sc.focal2fov(K[0,0],512),sc.focal2fov(K[1,1],320)
    P=sc.getProjectionMatrix(.01,100.,fx,fy,2*K[0,2]/512-1,2*K[1,2]/320-1).cuda().T
    V=torch.as_tensor(T,dtype=torch.float32,device="cuda").T
    C=-V[3,:3]@V[:3,:3].T
    pc=torch.load(out/"final.pt",weights_only=True,map_location="cuda")
    z=np.load(out/"insert.npz")
    mask=z["foreground"]|z["edge"]
    col=torch.zeros_like(pc["xyz"])
    col[:442368,0]=1
    col[442368:,1]=1
    col[442368:,2]=torch.from_numpy(mask).cuda().float()
    old,added,layer=sc.render_predicted(sc.render_cfg,pc,V,V@P,P,C,(fx,fy),(320,512),V.new_zeros((3,)),1,
                           override_color=col)["render"].cpu().numpy()
    coverage=np.zeros_like(layer)
    coverage[z["y"][mask],z["x"][mask]]=1
    if mask.sum():
        print(n,method,mask.sum(),np.mean(layer[coverage>0]),np.mean(old[coverage>0]),flush=True)
    images=[rgb(b/"video"/f"{i:02}.png"),rgb(out/f"{i:02}.png"),np.stack([coverage,layer,added],2)]
    return np.concatenate([arr[160:,312:] if n==0 else arr[40:200,:200] for arr in images],axis=1)
if __name__=="__main__":
    arr=np.concatenate([check(n,g) for n in (0,1) for g in sys.argv[1:]],axis=0)
    Image.fromarray(np.uint8(255*arr.clip(0,1))).save(OUT/"support.jpg",quality=94)
