"""Measure the transmittance of inserted surfaces using the frozen renderer."""
from structure_fit import R,paths,torch,start,cv2,np,render,rgb
import scene as sc
from region500_metrics import dump
@torch.no_grad()
def check():
    start("transmission",12000)
    rows=[]
    for n in range(3):
        k,b,d,a,gen,held=paths(n)
        i=gen[-1]
        K,T=a["K"][i],a["T"][i]
        fx,fy=sc.focal2fov(K[0,0],512),sc.focal2fov(K[1,1],320)
        P=sc.getProjectionMatrix(.01,100.,fx,fy,2*K[0,2]/512-1,2*K[1,2]/320-1).cuda().T
        V=torch.as_tensor(T,dtype=torch.float32,device="cuda").T
        C=-V[3,:3]@V[:3,:3].T
        m=np.load(R/k/"placement.npz")
        z=m["depth"]
        src=np.load(b/"depth_layers.npy")[0]
        near=z<.6*np.median(src)
        for method in ["G","L","T2"]:
            pc=torch.load(R/k/method/"final.pt",weights_only=True,map_location="cuda")
            col=torch.zeros_like(pc["xyz"])
            col[:442368,0]=1
            col[442368:,1]=1
            col[:442368,2]=pc["xyz"][:442368]@V[:3,2]+V[3,2]
            old,added,pz=sc.render_predicted(sc.render_cfg,pc,V,V@P,P,C,(fx,fy),(320,512),V.new_zeros((3,)),1,
                               override_color=col)["render"].cpu().numpy()
            for label,u in [("near",near),("far",~near)]:
                mm=m["mask"]&u
                if not mm.any():continue
                a0=old[mm]
                a1=added[mm]
                h=mm&(added<.15)&(old>.6)
                row=dict(scene=k,group=method,region=label,pixels=int(mm.sum()),old=float(a0.mean()),
                         added=float(a1.mean()),blocked=int(h.sum()),depth_ratio=float(np.median((pz[h]/old[h])/z[h])) if h.any() else 0.)
                print(row,flush=True)
                rows.append(row)
            cv2.imwrite(str(R/k/f"{method}_contribution.png"),np.uint8(255*added.clip(0,1)))
    dump(R/"reports/contribution.csv",rows)
check()
