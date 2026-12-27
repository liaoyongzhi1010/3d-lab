"""Fixed 112x96 crops from the prior endpoint review, applied also to the adjacent held camera."""
import numpy as np
from skimage.metrics import structural_similarity
from rgb_steps_panels import OUT, folders, cases, CHECKPOINTS
from rgb_percept_metrics import dump, read


def compare():
    rows = []
    for c in cases:
        dirs = folders(c)
        x,y,r,b = cases[c][5]
        held,end = cases[c][3][-1],cases[c][4]
        patch = np.s_[y:b+1,x:r+1]
        for i,target,split in [(end,"ViewCrafter","fit"), (end,"同机位实拍","endpoint"), (held,"同机位实拍","held")]:
            f = f"{i:02}.png"
            gt = read(dirs[target]/f)[patch]
            assert gt.shape == (96,112,3)
            for n in [0,*CHECKPOINTS]:
                name = f"{n} 步" if n else "Flash3D"
                im = read(dirs[name]/f)[patch]
                diff = im.astype(float) - gt
                psnr = 10*np.log10(255**2 / (diff**2).mean())
                ss = structural_similarity(gt,im,channel_axis=-1,data_range=255,
                        gaussian_weights=True,sigma=1.5,use_sample_covariance=False)
                rows.append(dict(case=c,frame=i,split=split,reference="generated" if split=="fit" else "real",
                                 step=n,x=x,y=y,width=112,height=96,psnr=round(float(psnr),6),ssim=round(float(ss),6)))
    dump(OUT/"crop.csv",rows)


if __name__ == "__main__":
    compare()
