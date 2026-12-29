"""Render diagnostic panels, never used for mask computation."""
from trust7_score import *
from trust7_tracks import edges
from PIL import ImageDraw,ImageFont
cv.setNumThreads(2)
names={'102':'白色楼梯','123':'厨房与楼梯','038':'红木厨房','030':'木质旋梯','078':'储物间与门框','013':'厨房与侧窗','P0':'窗框与书架','P1':'开放式厨房','P2':'客厅门洞'}
def label(im,x,y,msg,size=20,ink='#203952',anchor='mm'):
    ImageDraw.Draw(im).text((x,y),msg,font=ImageFont.truetype('cache/priqa/sc.ttf',size),fill=ink,anchor=anchor)
def paint(im,arr,x,y,w,h):
    im.paste(Image.fromarray(np.uint8(np.clip(arr,0,1)*255+.5)).resize((w,h),Image.Resampling.LANCZOS),(x,y))
def mark(arr,mask,color):
    r=arr.copy()
    r[cv.dilate(mask.astype('uint8'),np.ones((3,3),'uint8'))>0]=color
    return r
def block(t,clip):
    d=dest/t['name']
    a,v,g=rgb(t['A']),rgb(t['V']),readref(t)
    q=np.load(d/'policy.npz')
    z=np.load(dest/'tracks'/t['scene']/'24.extra.npz')
    x,y=z['x'],z['y']
    ix=np.random.default_rng(123).permutation(len(x))
    ix=ix[np.argsort(-z['joint'][ix],kind='stable')[:max(1,round(.2*len(x)))]]
    eg,grad=edges(g)
    hit=np.zeros(len(x),bool)
    for dx in range(-2,3):
        for dy in range(-2,3):
            if dx**2+dy**2>4:continue
            u,w=(x+dx).clip(0,511),(y+dy).clip(0,319)
            hit|=eg[w,u]&((grad[w,u]*z['direction']).sum(-1)>=np.cos(np.pi/6))
    check=next(r for r in csv.DictReader((dest/'high_views.csv').open()) if r['scene']==t['scene'] and r['rule']=='joint' and r['budget']=='20')
    assert int(check['signed'])==hit[ix].sum() and int(check['n'])==len(ix)
    mask=np.zeros((320,512),bool);mask[y[ix],x[ix]]=True
    ok=mask.copy();ok[y,x]=hit
    errmap=mark(mark(v*.60,mask&ok,(.10,1.,.56)),mask&~ok,(1.,.47,.12))
    # Frame-level box locked exclusively from the selected map, independent of matches.
    w,h=160,140
    area=cv.integral(mask.astype('uint8'))
    val=area[h:,w:]+area[:-h,:-w]-area[h:,:-w]-area[:-h,w:]
    Y,X=np.where(val==val.max())
    l,u=int(np.median(X)),int(np.median(Y))
    k=np.argmin(abs(X-l)+abs(Y-u))
    l,u=X[k],Y[k]
    clr=tuple(round(c) for c in (l,u,l+w-1,u+h-1))
    pics=[]
    for p in (a,v,errmap,g):
        img=Image.fromarray(np.rint(p*255).astype('uint8'))
        crop=img.crop((l,u,l+w,u+h))
        ImageDraw.Draw(img).rectangle(clr,outline='#ff3131',width=3)
        pics.append((img,crop))
    name=t['name']
    label(clip,70,99+78,name,21)
    label(clip,70,99+112,names[name],18)
    label(clip,70,99+166,f'{int(hit[ix].sum())} / {len(ix)}',19,'#0a6262')
    for col,(img,crop) in enumerate(pics):
        left=145+col*344
        clip.paste(img.resize((332,208),Image.Resampling.LANCZOS),(left,98))
        clip.paste(crop.resize((192,168),Image.Resampling.BICUBIC),(left+70,311))
    return clip
def sheet(ts,name):
    pane=Image.new('RGB',(1526,116+394*len(ts)),'white')
    label(pane,23,25,'约 20°  |  新显露区域的生成轮廓能否对应实拍',25,anchor='lm')
    label(pane,1504,27,'绿色为符合位置与明暗方向的入选点，橙色为未匹配点。计数覆盖整张图。',17,'#476475',anchor='rm')
    for a,title in enumerate(['Flash3D','ViewCrafter 1024','前 20% 入选轮廓核验','同机位实拍']):
        label(pane,311+344*a,70,title,21)
    for i,t in enumerate(ts):
        im=block(t,Image.new('RGB',(1526,484),'white'))
        pane.paste(im.crop((0,93,1526,484)),(0,94+394*i))
    label(pane,763,pane.height-15,'红框由入选点最密集的窗口确定。颜色来自离线核验，只用于展示。',16,'#546979')
    pane.save(dest/(name+'.jpg'),quality=95,subsampling=0)
def maps(ts,name):
    pane=Image.new('RGB',(1548,113+193*len(ts)),'white')
    label(pane,18,23,'候选监督的筛选结果  |  '+('高斯引导 1024' if name=='quality20' else '点云引导 512'),25,anchor='lm')
    label(pane,1530,24,'青色覆盖新显露内部得分最高的 20% 像素。实拍仅用于核验。',18,'#476475',anchor='rm')
    for c,title in enumerate(['Flash3D','生成帧','PR-IQA 绝对分','PR-IQA 分差','同机位实拍']):
        label(pane,145+c*310+8,66,title,21)
    for i,t in enumerate(ts):
        v=rgb(t['V'])
        q=np.load(dest/t['name']/'policy.npz')
        mask=q['zones']==2
        def show(k):
            m=choose(q[k],mask,round(.2*mask.sum()))
            arr=v*.77
            arr[m]=v[m]*.32+np.array([0,.68,.61])
            return arr
        for c,arr in enumerate([rgb(t['A']),v,show('quality'),show('margin'),readref(t)]):
            x,y=5+c*310,91+193*i
            paint(pane,arr,x,y,298,186)
            if not c:
                ImageDraw.Draw(pane).rectangle((x,y,x+103,y+24),fill='#17334b')
                label(pane,x+52,y+12,names[t['name']],15,'#ffffff')
    pane.save(dest/(name+'.jpg'),quality=94,subsampling=0)
if __name__=='__main__':
    rows=list(trials())
    maps(rows[:6],'quality20');maps(rows[6:],'quality15')
    sheet(rows[:3],'edges_a');sheet(rows[3:6],'edges_b')
