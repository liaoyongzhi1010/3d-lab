"""Offline only, use adjacent synthetic frames to approximate the half-step for diagnosis."""
from detail20_lift import *
from key20_trust import maps
from key20_summary import stats
from region500_metrics import dump,cuts,read
def main(dev):
    res=[];panels=[]
    from PIL import ImageDraw,ImageFont
    for i,r in enumerate(devrows() if dev else rows()):
        folder,loc,b=files(r,dev)
        k=r['scene']
        info=maps(folder)
        gt=read(folder/'GT.png')
        raw=f.rgb(folder/'sweep/video/24.png')
        mask=np.load(folder/'mask.npz')
        vals={g:f.rgb(b/(g+'.png')) for g in (['W','Uniform','Clean','Joint','Ray'] if dev else ['W','Uniform','Clean','Joint','Ray'])}
        vals.update(Video=info['video'],Raw=raw)
        for reg in ['unseen','visible']:
            m=mask[reg]&info['valid']
            target=gt.astype('f')/255
            err=lambda p:np.abs(p-target).mean(2)
            for g,v in vals.items():
                d=err(v)
                res.append(dict(n=r['n'],scene=k,region=reg,group=g,mae=d[m].mean(),beats_W=float((d[m]<err(vals['W'])[m]).mean()),power=np.abs(v-smooth(v,2))[m].mean(),**stats(gt,np.uint8((v.clip(0,1)*255).round()),m)))
        if dev and i<2:
            x,y=[(0,58),(0,122)][i]
            sheet=Image.new('RGB',(1820,604),'white')
            draw=ImageDraw.Draw(sheet)
            for j,(g,v) in enumerate([('Flash3D',vals['W']),('视频（近邻机位）',raw),('等权优化',vals['Uniform']),('补点后局部优化',vals['Joint']),('同机位实拍',target)]):
                left=j*364+3
                draw.text((left+179,6),g,anchor='mt',font=ImageFont.truetype('cache/priqa/sc.ttf',23),fill='#17394c')
                im=Image.fromarray(np.rint(255*v).astype('uint8'))
                sheet.paste(im.resize((358,224),Image.Resampling.LANCZOS),(left,42))
                draw.rectangle((left+round(x*.7),42+round(y*.7),left+round((x+160)*.7),42+round((y+120)*.7)),outline='#e3231b',width=3)
                sheet.paste(im.crop((x,y,x+160,y+120)).resize((356,267),Image.Resampling.LANCZOS),(left+1,279))
            draw.text((8,565),['旧场景 04   /   木梯与栏杆，19.87°','旧场景 12   /   餐桌与花束，20.06°'][i],font=ImageFont.truetype('cache/priqa/sc.ttf',22),fill='#17394c')
            panels.append(sheet)
    if dev:
        pic=Image.new('RGB',(1820,1208),'white')
        for j,im in enumerate(panels):pic.paste(im,(0,j*604))
        pic.resize((1456,966),Image.Resampling.LANCZOS).save(base/'prior_cases.jpg',quality=96,subsampling=0)
    prefix='prior_pilot' if dev else 'prior_main'
    dump(base/(prefix+'_scenes.csv'),res)
    out=[dict(**key,scenes=len(rr),**{j:float(np.mean([x[j] for x in rr])) for j in ['mae','beats_W','power','precision','recall','f1']}) for key,rr in cuts(res,['region','group'])]
    dump(base/(prefix+'_macro.csv'),out)
if __name__=='__main__':main(sys.argv[1]=='pilot')
