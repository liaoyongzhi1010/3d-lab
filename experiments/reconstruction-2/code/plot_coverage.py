"""Export only diagnostic masks, with no underlying video RGB."""
from gate import *
from PIL import Image,ImageDraw,ImageFont

def main(d,out):
    z=np.load(d/"depth_layers.npy")[0]
    camera=np.load(d/"poses.npz")
    K,T=camera["K"],camera["T"]
    canvas=Image.new("RGB",(1084,470),"#f4f6f7")
    draw=ImageDraw.Draw(canvas)
    def text(x,y,t,size):
        draw.text((x,y),t,font=ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc",size),fill="#132a40")
    text(20,14,"走廊 · 轨迹末端 27    /    同一前表面深度的可见性估计",24)
    for n,(projector,name) in enumerate([(point_project,"四邻域点投影"),(project,"三角形投影与孤立点补充")]):
        src=np.zeros((H,W,3),"f")
        _,s,e=projector(src,z,K[0],K[27],T[27])
        mask=np.where(s[:,:,None],[213,224,232],[28,104,166])
        mask[e]=[251,181,62]
        im=Image.fromarray(mask.astype("uint8"))
        ImageDraw.Draw(im).rectangle((415,6,506,312),outline="#da1f3b",width=3)
        x=20+532*n
        canvas.paste(im,(x,94))
        text(x,57,f"{name}   ·   未覆盖 {100*(1-s.mean()):.2f}%",19)
    text(20,432,"浅灰为已覆盖，蓝色为未覆盖，橙色叠加显示边界。未覆盖率含边界内的未覆盖像素。",17)
    canvas.save(out)

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
