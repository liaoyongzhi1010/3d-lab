"""Strip chosen by projected coverage alone, with real 20-degree targets shown only for review."""
from signal6_fig import *
from focus4_side import edgebox

def strips(groups,captions,out):
    for j in [24,25]:
        sheet=Image.new('RGB',(128+163*len(groups),1118),'white')
        label(sheet,sheet.width/2,24,('约 20°' if j==24 else '约 18°')+' 留出机位  ·  投影缺失较多的一侧',22)
        for a,h in enumerate(captions):label(sheet,200+163*a,65,h,17)
        for i,r in enumerate(cases()):
            d=base/r['scene']
            x,y,u,v=edgebox(r)
            top=90+336*i
            label(sheet,61,top+135,names[r['n']],18)
            label(sheet,61,top+164,'左侧' if x==0 else '右侧',17)
            for a,g in enumerate(groups):
                if g=='GT':p=reference(r,j)
                elif g=='video':p=keypose(d)[0]/'video'/'24.png'
                else:p=(d if g=='W' else dest/d.name)/f'{g}_{j}.png'
                tile=Image.open(p).convert('RGB').crop((x,y,u,v))
                ImageDraw.Draw(tile).rectangle((0,0,119,319),outline='#e4282a',width=2)
                sheet.paste(tile,(140+163*a,top))
        label(sheet,sheet.width/2,1096,'每个场景固定 120 × 320 窗口。视频末帧约 20.4°，仅供观察，其他列为同机位。',17)
        sheet.save(out/f'sides{j}.jpg',quality=96,subsampling=0)

if __name__=='__main__':
    out=dest/'inspect'
    out.mkdir(exist_ok=True)
    strips(['W','video','Equal','Rim','Rim_Detail_Grow','Rim_Seed_Grow','GT'],
           ['Flash3D','视频末帧','等权','边界加权','局部补点及增密','大范围补点及增密','同机位实拍'],out)
    make('inspect',['W','Equal','Rim','Rim_Detail_Grow','Rim_Seed_Grow','GT'],
           ['Flash3D','等权','边界加权','局部补点及增密','大范围补点及增密','同机位实拍'])
    make('final',['W','Equal','Equal_Grow','Rim_Grow','Rim_Detail_Grow','GT'],
           ['Flash3D','等权优化','等权 + 动态增密','边界加权 + 动态增密','再加局部补点','同机位实拍'])
    if 'long' in sys.argv:
        make('duration',['W','Equal_Long','Rim_Long','Rim_Detail_Grow','Rim_Detail_Grow_Long','GT'],
             ['Flash3D','等权 360','边界加权 360','局部补点增密 120','局部补点增密 360','同机位实拍'])
