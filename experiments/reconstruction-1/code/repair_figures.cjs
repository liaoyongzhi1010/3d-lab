// Compose unmodified model outputs in a fixed camera grid.
const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path')
const root=process.argv[2]||'.', ink='#152d42',gray='#4d6073',green='#006b5b'
const labels=['无引导','全局引导','局部修复','扫描真值']
const names=['兔子车','粉笔盒','木偶家庭','玩具马']
function draw(i,s,pre){
 const el=[],defs=[]
 function box(x,y,w,h,c,st='none',sw=0){el.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+st+'" stroke-width="'+sw+'"/>')}
 function txt(x,y,t,n,c=ink,b=true,mid=false){el.push('<text x="'+x+'" y="'+y+'" text-anchor="'+(mid?'middle':'start')+'" font-family="Hiragino Sans GB, PingFang SC, Noto Sans CJK SC, sans-serif" font-weight="'+(b?700:400)+'" font-size="'+n+'" fill="'+c+'">'+t+'</text>')}
 const ref=(key,w,h)=>defs.push('<image id="'+key+'" width="'+w+'" height="'+h+'" xlink:href="data:image/jpeg;base64,'+fs.readFileSync(path.join(root,key+i+'-'+s+'.jpg')).toString('base64')+'"/>')
 function tile(id,x,y,w,h,q){el.push('<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" overflow="hidden" viewBox="'+q.join(' ')+'"><use xlink:href="#'+id+'"/></svg>')}
 const h=188,top=154,left=301
 const k=i+'-'+s
 const withMesh=fs.existsSync(path.join(root,'m'+k+'.jpg'))
 const data=JSON.parse(fs.readFileSync(path.join(root,'b'+k+'.json'),'utf8'))
 const [area,view,x,y,w,t]=data.box
 ref('v',2240,1280)
 if(withMesh)ref('m',1440,720)
 const W=left+7*h+12+(withMesh?h:0), H=998
 box(0,0,W,H,'#f3f6f8')
 txt(23,49,names[i]+'  /  统一三维深度与局部修复',34)
 txt(W-454,47,'Zero123++ v1.1    ·    36 步    ·    种子 '+s,21,gray)
 txt(24,91,data.hard?'红框固定在无引导时最大的冲突区域。右侧按同一位置放大。红框不代表已修复。':'无引导时未检出强冲突。此组用于检查是否引入新错误。',21,gray,false)
 txt(24,134,'对照',19)
 txt(206,134,'条件',19,gray,true,true)
 for(let j=0;j<6;j++)txt(left+j*h+92,134,'V'+(j+1)+'    '+[30,90,150,210,270,330][j]+'°',19,ink,true,true)
 txt(left+6*h+92,134,area?'V'+(view+1)+' 放大':'V1 细节',19,ink,true,true)
 if(withMesh)txt(left+7*h+92,134,'重建网格',19,ink,true,true)
 const size=area?Math.min(320,Math.max(84,Math.max(w,t)*1.75)):160
 const ox=area?Math.max(0,Math.min(320-size,Math.round(x+w/2-size/2))):80
 const oy=area?Math.max(0,Math.min(320-size,Math.round(y+t/2-size/2))):80
 for(let j=0;j<4;j++){
   let yy=top+j*h
   box(11,yy-2,W-22,h-1,j===2?'#def4ef':'white')
   txt(22,yy+81,labels[j],21,j===2?green:ink)
   txt(22,yy+115,['输入原图','统一深度','权重图','仅评测'][j],16,gray,false)
   if(j<3)tile('v',115,yy,185,185,[0,320*j,320,320])
   for(let n=0;n<6;n++){
     const xx=left+n*h
     tile('v',xx,yy,185,185,[320*(n+1),320*j,320,320])
     if(n===view&&area&&data.hard){
       let q=[xx+ox*185/320,yy+oy*185/320,size*185/320,size*185/320]
       box(...q,'none','white',4);box(...q,'none','#e51937',2)
     }
   }
   tile('v',left+6*h,yy,185,185,[320*(view+1)+ox,320*j+oy,size,size])
   if(withMesh)tile('m',left+7*h,yy,185,185,[360*j,360,360,360])
 }
 txt(22,941,'第三行的黑白图显示允许重生成的范围。越亮，局部引导越强。最后一行由扫描模型直接渲染。',20,gray,false)
 txt(22,975,'RTX A6000    /    同种子与深度条件    /    Google Scanned Objects   ·   CC BY 4.0',18,gray,false)
 let name='case-'+k+(withMesh?'-mesh':'')
 cp.execFileSync('rsvg-convert',['-o',path.join(root,name+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'"><defs>'+defs.join('')+'</defs>'+el.join('')+'</svg>',env:{...process.env,XDG_CACHE_HOME:process.env.TMPDIR||'/tmp'}})
}
for(let i=0;i<4;i++)for(const s of [42,123,2026])if(fs.existsSync(path.join(root,'v'+i+'-'+s+'.jpg'))&&fs.existsSync(path.join(root,'b'+i+'-'+s+'.json')))draw(i,s,'')
