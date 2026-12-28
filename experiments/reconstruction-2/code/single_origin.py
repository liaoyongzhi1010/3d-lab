"""Offline only. Estimate if misplaced edges were also present in the generated keyframe."""
import cv2,numpy as np,torch,lpips,sys
from single_figures import shots,regions,paths,idx,rep,root
import single_figures as fg
import final_tracks as ft
from region500_metrics import tensor,cuts,dump,structural_similarity
from single_score import load

@torch.no_grad()
def main():
    assert (rep/"held_target_deltas.csv").exists()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    fg.level="60"
    ft.f.active=lambda:idx
    spatial=lpips.LPIPS(net="alex",version="0.1",spatial=True,verbose=False).cpu().eval()
    rows=[]
    for n,k,j,e in ft.f.entries():
        _,b,d,a,gen,held=paths(n)
        i=gen[-1]
        assert i==j and i not in held
        target=ft.f.p.frame(e,i)
        padded=regions(d,i)["new"]
        inner=cv2.erode(np.uint8(padded),np.ones((5,5),np.uint8)).astype(bool)
        def edges(im):return cv2.Canny(np.asarray(im.convert("L")),40,90,L2gradient=True).astype(bool)&inner
        def near(mask):return cv2.distanceTransform(np.uint8(~mask),cv2.DIST_L2,5)<=2
        truth=edges(target)
        video=edges(shots(n,i,"PC"))
        vbad=video&~near(truth)
        missed=truth&~near(video)
        gt=np.asarray(target)
        for g in ["A","PC","B","C","D","KBase","KVideo","KBand","KHalf","KTarget"]:
            pic=shots(n,i,g)
            im=np.asarray(pic)
            pred=edges(pic)
            bad=pred&~near(truth)
            _,ss=structural_similarity(gt,im,channel_axis=-1,data_range=255,gaussian_weights=True,
                                      sigma=1.5,use_sample_covariance=False,full=True)
            lp=spatial(tensor(im),tensor(gt))[0,0].numpy()
            mse=np.mean((gt[padded].astype(float)-im[padded])**2)
            def rate(a,b):return float(a/b) if b else ""
            rows.append(dict(scene=k,frame=i,group=g,psnr=10*np.log10(255**2/mse),ssim=float(ss[padded].mean()),
                lpips=float(lp[padded].mean()),unmatched=int(bad.sum()),video_unmatched=int(vbad.sum()),
                video_unmatched_rate=rate(vbad.sum(),video.sum()),also_in_video=rate((bad&near(vbad)).sum(),bad.sum()),
                copied_false=rate((vbad&near(bad)).sum(),vbad.sum()),recovered_missing=rate((missed&near(pred)).sum(),missed.sum())))
    dump(rep/"origin_views.csv",rows)
    macro=[]
    for key,rs in cuts(rows,["group"]):
        row=dict(**key,scenes=len(rs))
        assert len(rs)==10
        for m in ("psnr","ssim","lpips","video_unmatched_rate","also_in_video","copied_false","recovered_missing"):
            valid=[r[m] for r in rs if r[m]!=""]
            row[m]=np.mean(valid) if valid else ""
            row[m+"_scenes"]=len(valid)
        macro.append(row)
    dump(rep/"origin_macro.csv",macro)
    for r in macro:print(r["group"],r["lpips"],r["copied_false"])
if __name__=="__main__":main()
