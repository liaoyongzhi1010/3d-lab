// Compose unmodified model outputs in a fixed camera grid.
const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path')
const root=process.argv[2]||'.', ink='#152d42',gray='#4d6073',green='#006b5b'
const labels=['无引导','独立深度','统一三维','真实深度','扫描真值']
const names=['杯子','螺旋桨飞机','玩具龟车','卧室模型']
function compare(i,s,pre){
 const el=[],defs=[]
 function box(x,y,w,h,c,st='none',sw=0){el.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+st+'" stroke-width="'+sw+'"/>')}
 function txt(x,y,t,n,c=ink,b=true,mid=false){el.push('<text x="'+x+'" y="'+y+'" text-anchor="'+(mid?'middle':'start')+'" font-family="Hiragino Sans GB, PingFang SC, Noto Sans CJK SC, sans-serif" font-weight="'+(b?700:400)+'" font-size="'+n+'" fill="'+c+'">'+t+'</text>')}
 const ref=(key,w,h)=>defs.push('<image id="'+key+'" width="'+w+'" height="'+h+'" xlink:href="data:image/jpeg;base64,'+fs.readFileSync(path.join(root,key+i+'-'+s+'.jpg')).toString('base64')+'"/>')
 function tile(id,x,y,w,h,q){el.push('<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" overflow="hidden" viewBox="'+q.join(' ')+'"><use xlink:href="#'+id+'"/></svg>')}
 const W=1350,H=1323
 ;['v','sv','rv','av'].forEach(id=>ref(id,1512,1080))
 const rows=[['v',0,'无引导','Zero123++'],['v',1,'独立深度','各视角分别估计'],['v',2,'统一三维 ①','体素融合'],['sv',2,'统一三维 ②','表面点投影'],['rv',2,'统一三维 ③','按可见性融合'],['av',2,'统一三维 ④','输入轮廓约束'],['v',4,'扫描真值','参考渲染']]
 box(0,0,W,H,'#f4f6fa')
 txt(24,46,'杯口的变化   /   同一输入，四版融合方法',36)
 txt(1100,44,'GSO    ·    seed '+s,21,gray)
 txt(25,93,'红框标出相同区域。第二版出现尖顶，第三版重新画出开口，第四版的杯口又接近平面。',23,gray,false)
 ;['V1','V3','V5','V3  杯口放大'].forEach((n,j)=>txt([320,546,772,1110][j],144,n,21,ink,true,true))
 rows.forEach(([id,j,name,detail],r)=>{
    const y=160+r*153,col=r===4?green:ink
    box(14,y-2,1322,148,r===4?'#ddf4ed':'white')
    txt(29,y+61,name,23,col)
    txt(29,y+99,detail,18,gray,false)
    for(const [t,idx] of [1,3,5].entries()){
      const x=214+t*226
      tile(id,x,y,213,143,[216*idx,j*216+14,213,143])
      box(x+29,y+4,155,70,'none','white',4)
      box(x+29,y+4,155,70,'none','#e11330',2)
    }
    tile(id,892,y+1,430,140,[216*3+21,j*216+25,172,56])
    box(892,y+1,430,140,'none','#e11330',2)
 })
 txt(22,1273,'这里检查的是杯口形状。无引导和独立深度也能画出开口，不能把第三版计作优于基线。',23,ink)
 txt(22,1306,'Zero123++ v1.1   ·   36 步   ·   相同种子与机位   ·   Google Scanned Objects  /  CC BY 4.0',18,gray,false)
 cp.execFileSync('rsvg-convert',['-o',path.join(root,'mouth4.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'"><defs>'+defs.join('')+'</defs>'+el.join('')+'</svg>',env:{...process.env,XDG_CACHE_HOME:process.env.TMPDIR||'/tmp'}})
}
compare(0,42,'')
