"""Count direct attention interventions per ROI. Does not estimate accuracy."""
from board75 import ROOT,NAMES,ARCH,Image,ImageDraw,NAVY,RED,TEAL,BLUE,MUTED,RULE,text,grid,read,dash
import csv,numpy as np

def allowed(i):
    g=np.load(ROOT/'geo'/f'{i}-20.npz')
    fg,st,xy=g['fg'],g['state'],g['xy'][:,:6]
    ix=np.where(fg)[0]
    v=ix//400
    uv=np.stack([ix%20,(ix//20)%20],-1)
    near=((xy[ix][:,v]-uv[None])**2).sum(-1)<=1.5**2
    near&=v[:,None]!=v[None,:]
    out=np.zeros(len(fg),bool);c=out.copy()
    c[ix]=near.any(1)
    out[ix]=(st[ix,6]==-1)&(near&(st[ix][:,v]==1)).any(1)
    assert not (out & ~c).any()
    for a,q in [('C',c),('O',out)]:
        for f in (ROOT/'runs').glob(f'{i}-*-{a}/meta.json'):
            assert read(f)['queries']==q.sum()
    return c,out
def main():
    ids=['H05','H01','H19','X082','N24','X162']
    rows=[]
    reg=read(ROOT/'regions.json')
    focus=[(4,5),(3,4),(2,3),(2,5),(2,5),(3,5)]
    im=Image.new('RGB',(1720,1230),'white');d=ImageDraw.Draw(im)
    text(d,42,58,'遮挡与共视检查后，实际改到了哪些位置？',43,NAVY,True,'lm')
    text(d,42,132,'每格 16 × 16 像素　 ·　 红框为观察区域　 ·　 青色实点为 O 实际干预的位置　 ·　 空心点为其余位置',27,MUTED,False,'lm')
    d.line((42,193,1678,193),RULE,2)
    y,x=np.mgrid[8:320:16,8:320:16]
    for col,i in enumerate(ids):
        C,O=allowed(i)
        rgb=grid(ARCH/'bases'/i/'raw.png')
        X=42+col*274
        text(d,X+124,245,NAMES[i],29,NAVY,True)
        for js,box in reg[i]['query'].items():
            j=int(js)-1
            a,b,w,h=box
            inside=(x>=a)&(x<a+w)&(y>=b)&(y<b+h)
            c=C.reshape(6,20,20)[j];o=O.reshape(6,20,20)[j]
            r=dict(id=i,view=j+1,query=inside.sum(),C=int(c[inside].sum()),O=int(o[inside].sum()),C_all=int(C.sum()),O_all=int(O.sum()))
            rows.append(r)
            if j+1 not in focus[col]:continue
            Y=284+focus[col].index(j+1)*415
            tile=rgb[j].resize((248,248),Image.Resampling.LANCZOS)
            im.paste(tile,(X,Y))
            for yy,xx in zip(*np.where(inside)):
                u=X+round(x[yy,xx]*248/320);v=Y+round(y[yy,xx]*248/320)
                d.ellipse((u-5,v-5,u+5,v+5),fill='#1CF3DA' if o[yy,xx] else None,outline='#0D3936' if o[yy,xx] else '#BFCBDA',width=2)
            dash(d,X+round(a*.775),Y+round(b*.775),round(w*.775),round(h*.775))
            text(d,X+124,Y+296,f"V{j+1}   ·   O  {r['O']} / {r['query']}",27,TEAL if r['O'] else RED,True)
            text(d,X+124,Y+345,f"无可见性检查 C　{r['C']}",23,MUTED)
    d.line((42,1105,1678,1105),RULE,2)
    text(d,42,1165,'背景为 F 的 TGS 深度。分母为全部框内查询点，包括背景。数字仅表示直接干预的范围，后续去噪仍可能改变其他位置。',23,MUTED,False,'lm')
    im.save(ROOT/'coverage.png')
    with (ROOT/'coverage.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
