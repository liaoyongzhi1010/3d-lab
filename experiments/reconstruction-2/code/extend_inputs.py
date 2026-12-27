"""Camera and input diagnostics. No reference images."""
from wide15 import paths,root
from PIL import Image
import numpy as np,sys
R=root/"results/completion15"
OUT=R/"reports"
OUT.mkdir(exist_ok=True,parents=True)
def pcdir(b):return b.parent.with_name(b.parent.name+"-frontpoints-v1")/b.name
if __name__=="__main__":
    for n in range(3):
        k,b,d,a,gen,held=paths(n)
        i=gen[-1]
        z=np.load(b/"depth_layers.npy")[0]
        t=a["T"][i]
        print(k,"K",np.round(a["K"][i],2),"T",np.round(t,2))
        print("edge z",np.round(z[::32,::64],1))
        f=f"{i:02}.png"
        panel=Image.new("RGB",(512*2,320*2))
        for j,p in enumerate([b/"source.png",b/"A"/f,b/"video"/f,pcdir(b)/"video"/f]):
            if p.exists():panel.paste(Image.open(p),((j%2)*512,(j//2)*320))
        panel.save(OUT/f"input{n}.jpg",quality=91)
