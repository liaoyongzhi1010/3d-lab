"""Preview the validation-camera coverage using source RGB, source depth and camera metadata only."""
from gate import *
from prepare import data
import gzip,pickle
from PIL import Image,ImageDraw,ImageFont

def main(base,output,public):
    k="21e794f71e31becb"
    d=base/k
    with gzip.open(data/"test.pickle.gz") as f: meta=pickle.load(f)[k]
    src=read(d/"source.png")
    z=np.load(d/"depth_layers.npy")[0]
    a=np.load(d/"poses.npz")
    pose=lambda i:np.vstack([meta["poses"][i],[0,0,0,1]])
    w=1084 if public else 1616
    panel=Image.new("RGB",(w,518),"#f5f7f9")
    def label(x,y,s,size):
        ImageDraw.Draw(panel).text((x,y),s,font=ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc",size),fill="#142f47")
    label(20,14,"厨房   /   视角变化与原图覆盖范围",26)
    if not public:
        panel.paste(Image.open(d/"source.png"),(20,106))
        label(20,67,"唯一真实输入  ·  0°",21)
    for n,i in enumerate([27,70]):
        assert np.allclose(meta["intrinsics"][0,:4],meta["intrinsics"][i,:4])
        T=pose(i)@np.linalg.inv(pose(0))
        T[:3,3]*=a["scale"]
        angle=np.degrees(np.arccos((np.trace(T[:3,:3])-1)/2))
        rgb,seen,edge=project(src,z,a["K"][0],a["K"][0],T)
        pixels=np.rint(rgb[:,:,::-1]*255).astype('uint8')
        if public:pixels[:]=[207,222,235]
        pixels[~seen]=[14,115,162]
        pixels[edge]=[252,178,65]
        x=20+532*(n+int(not public))
        label(x,67,f"机位 {i}   ·   {angle:.1f}°    /    未覆盖 {100*(1-seen.mean()):.1f}%",21)
        panel.paste(Image.fromarray(pixels),(x,106))
    label(20,441,"蓝色为原图未覆盖的候选区，橙色为暂不采信的边界。未覆盖率含边界内的未覆盖像素。",18)
    label(20,473,"只用输入图、预测前表面深度和相机位姿做几何预检。未使用目标实拍或生成帧。",18)
    panel.save(output)
if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2],len(sys.argv)>3)
