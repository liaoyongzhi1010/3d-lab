"""Validation trajectory only. Offline measurements never used in mask construction."""
import cv2, numpy as np
from wide15 import paths, root
from region500_metrics import read,dump
from region500_panels import canvas, image
from PIL import Image
R=root/"results/structure15"
def blur(x):return cv2.GaussianBlur(x,(0,0),10)
def summarize():
    page,draw,text=canvas(1552,950)
    rows=[]
    for n in range(3):
        k,b,d,a,gen,held=paths(n)
        o=R/k
        for i in gen[1:]:
            f=f"{i:02}.png"
            assert i not in held
            A=read(b/"A"/f).astype("f")
            V=read(b/"video"/f).astype("f")
            s=np.load(d/f"{i:02}.npz")
            m=s["visible"]
            dif=V-A
            keep=np.mean(np.abs(dif),axis=-1)<np.percentile(np.abs(dif[m]).mean(1),75)
            bias=np.median(dif[keep&m],axis=0)
            corr=np.clip(V-bias,0,255)
            gt=read(root/"data/evaluation/wide15-v1"/k/f).astype("f")
            for name,x in [("A",A),("video",V),("balanced",corr)]:
                diff=x-gt
                low=blur(diff)
                for reg,mask in [("visible",m),("new",s["new"])]:
                    if mask.sum()<100:continue
                    rows.append(dict(scene=k,frame=i,region=reg,kind=name,mae=np.abs(diff[mask]).mean(),
                        bias=diff[mask].mean(),rms=(np.mean(diff[mask]**2))**.5,
                        smooth_rms=(np.mean(low[mask]**2))**.5,
                        high_rms=(np.mean((diff-low)[mask]**2))**.5))
            if i==gen[-1]:
                z=np.load(o/f"z{i:02}.npy")
                lo,hi=np.percentile(z,[2,98])
                col=cv2.applyColorMap(np.uint8(255*np.clip((hi-z)/(hi-lo),0,1)),cv2.COLORMAP_INFERNO)[:,:,::-1]
                idx=np.zeros_like(A)
                idx[s["new"]]=[249,100,25]
                idx[s["edge"]]=[5,140,180]
                for j,v in enumerate([image(b/"source.png"),image(b/"video"/f),Image.fromarray(gt.astype("uint8")),
                                      Image.fromarray(col),Image.fromarray((.5*A+.5*idx).astype("uint8"))]):
                    page.paste(v.resize((304,190)),(4+j*310,n*310+50))
                text(6,n*310+12,k+"     原始首帧 / 视频末帧 / 对应实拍 / 视频预测深度 / 橙色为新显露",23)
                text(6,n*310+256,"RGB 中位偏差 "+str(bias)+"     新显露百分比 %.1f"%(s["new"].mean()*100),20)
        for reg in ["visible","new"]:
            for name in ["A","video","balanced"]:
                rs=[r for r in rows if r["scene"]==k and r["kind"]==name and r["region"]==reg]
                print(n,reg,name,*[round(float(np.mean([r[c] for r in rs])),2) for c in ["mae","bias","rms","smooth_rms","high_rms"]])
    out=R/"reports"
    out.mkdir(exist_ok=True)
    dump(out/"bands.csv",rows)
    page.save(out/"diagnosis.jpg",quality=85)
if __name__=="__main__":summarize()
