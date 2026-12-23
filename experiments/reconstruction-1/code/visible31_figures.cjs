// Render a comparison chart from stored experiment outputs. The overlay never alters source pixels.
const fs=require('fs'),cp=require('child_process'),path=require('path')
const [root,out,config]=process.argv.slice(2)
const data=JSON.parse(fs.readFileSync(config))
const spec={
 W116:[ [47,17,220],[56,45,205],[50,58,213],[[96,129],[133,124],[154,114],[175,108]],[[96,150],[152,150],[208,150]],[[73,145],[124,145],[179,145],[234,145]],'4 根','3 根','4 根' ],
 W118:[ [80,48,166],[56,45,205],[50,58,213],[[123,131],[146,128],[168,126],[190,124],[210,121]],[[95,150],[132,150],[170,150],[207,150]],[[74,145],[104,145],[136,145],[169,145],[203,145],[237,145]],'5 根','4 根','6 根' ],
 G17:[ [88,148,166],[54,126,175],[88,148,166],[],[],[],'挂片开孔','挂片连成片','挂片实心' ]
}
const red='#ec193b', ink='#112e47',green='#006f63'
for(const [code,title,v,w,k,notes,boxes,desc] of data){
 const p=path.join(root,code+'-42')
 if(!fs.existsSync(path.join(p,'data.json')))continue
 const m=JSON.parse(fs.readFileSync(path.join(p,'data.json')))
 const files={},draw=(W,H)=>{
 let head='',body=''
 const txt=(x,y,s,size=22,c=ink,b=1,mid=0)=>{body+='<text x="'+x+'" y="'+y+'" font-family="PingFang SC, Hiragino Sans GB, Arial, sans-serif" font-weight="'+(b?700:400)+'" font-size="'+size+'" fill="'+c+'" text-anchor="'+(mid?'middle':'start')+'">'+s+'</text>'}
 function tile(name,i,x,y,w,box,color=red){
  let mesh=name.includes('mesh'),u=mesh?400:320,cols=mesh?8:name=='ref'?1:2
  let uri=files[name]??=fs.readFileSync(path.join(p,name+'.png')).toString('base64')
  if(!head.includes('id="'+name+'"'))head+='<image id="'+name+'" width="'+u*cols+'" height="'+(cols==2?960:u)+'" xlink:href="data:image/png;base64,'+uri+'"/>'
  body+='<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" viewBox="'+[i%cols*u,Math.floor(i/cols)*u,u,u].join(' ')+'" overflow="hidden"><use xlink:href="#'+name+'"/></svg>'
  if(box){
    let [a,b,c,d]=box.map(j=>j*w/u)
    for(let [stroke,t] of [['white',6],[color,4]])body+='<rect fill="none" stroke="'+stroke+'" stroke-width="'+t+'" x="'+(x+a)+'" y="'+(y+b)+'" width="'+c+'" height="'+d+'" rx="3"/>'
  }
 }
 function finish(key){
 const str='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'"><defs>'+head+'</defs><rect width="100%" height="100%" fill="#fff"/>'+body+'</svg>'
 cp.execFileSync('rsvg-convert',['-o',path.join(out,key+'.png')],{input:str})
 }
 function detail(name,i,x,y,w,box,num,col){
  let u=name==='input'?640:320,cols=name==='input'?1:2,h=cols===1?640:960
  let data=files[name]??=fs.readFileSync(path.join(p,name+'.png')).toString('base64')
  let [a,b,d]=box
  body+='<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" overflow="hidden" viewBox="'+[i%cols*u+a,Math.floor(i/cols)*u+b,d,d].join(' ')+'"><image width="'+(u*cols)+'" height="'+h+'" xlink:href="data:image/png;base64,'+data+'"/></svg>'
  if(num.length){
   num.forEach(([cx,cy],j)=>{
    let X=x+(cx-a)*w/d,Y=y+(cy-b)*w/d
    body+='<circle cx="'+X+'" cy="'+Y+'" r="12" fill="white" stroke="'+ink+'" stroke-width="1.5"/>'
    txt(X,Y+6,''+(j+1),17,ink,1,1)
   })
  } else if(name!=='input'){
   let [e,f,g,l]=name==='GT'?boxes[2]:i===v-1?boxes[0]:boxes[1]
   body+='<rect fill="none" stroke="'+col+'" stroke-width="4" x="'+(x+(e-a)*w/d)+'" y="'+(y+(f-b)*w/d)+'" width="'+(g*w/d)+'" height="'+(l*w/d)+'" rx="4"/>'
  }
 }
 return {tile,txt,finish,detail}
 }
 {
 const {txt,detail,finish}=draw(1352,489)
 let z=spec[code]
 txt(20,43,title,30)
 let names=['原始输入','生成 V'+v+'  ·  '+z[6],'生成 V'+w+'  ·  '+z[7],'GT V'+(code==='G17'?v:w)+'  ·  '+z[8]]
 for(let j=0;j<4;j++){
  let color=j===0?ink:j===3?green:red
  txt(178+332*j,88,names[j],23,color,1,1)
  detail(['input','A','A','GT'][j],[0,v-1,w-1,(code==='G17'?v:w)-1][j],18+332*j,107,320,j===0?[0,0,640]:z[j-1],j===0?[]:z[j+2],color)
 }
 txt(21,466,code+'   /   '+(code==='G17'?'对照橙色挂片的中间。右侧 GT 来自原始扫描的同角度渲染。':'只数靠背红色立柱，包含两端。白色编号按各图从左到右排列，不代表跨视角编号。'),20,ink,0)
 finish(code+'-compare')
 }
 {
 const {tile,txt,finish}=draw(1360,942)
 txt(25,48,title,33)
 txt(1235,45,code+'    /    Seed 42',20,'#476275',1,1)
 txt(25,88,'Zero123++ v1.1   ·   无深度引导   /   36 步   /   FreeSplatter-O-2DGS   ·   同一重建设置',20,'#52687d',0)
 const a=['单图输入','V'+v+'   '+notes[0],'V'+w+'   '+notes[1],notes[2]]
 const b=['GT 原始网格','V'+v+'   GT 渲染','V'+w+'   GT 渲染','GT 六视图重建']
 for(let j=0;j<4;j++){
 let x=22+331*j
 txt(x+160,132,a[j],22,j?red:ink,1,1)
 txt(x+160,512,b[j],22,green,1,1)
 tile(['ref','A','A','A42-mesh'][j],[0,v-1,w-1,k][j],x,149,320,[null,boxes[0],boxes[1],boxes[4]][j])
 tile(['truth-mesh','GT','GT','oracle-mesh'][j],[k,v-1,w-1,k][j],x,528,320,[null,boxes[2],boxes[3],null][j],green)
 }
 txt(24,887,desc,20,ink,0)
 txt(24,922,'整体 F-score@0.02     无引导 '+m.rows[1].fscore.toFixed(4)+'     /     GT 六图对照 '+m.rows[2].fscore.toFixed(4)+'      ·      下排使用真实几何渲染的图像，仅用于诊断。',19,'#436278',0)
 finish(code)
 }
 {
 let {tile,txt,finish}=draw(1740,636)
 txt(19,42,code+'    /    完整视图     上排为无引导输出，下排为 GT 同相机渲染',26)
 for(let j=0;j<7;j++){
  let x=12+246*j
  txt(x+121,88,j?'V'+j:'输入',22,ink,1,1)
  tile(j?'A':'ref',j?j-1:0,x,108,242)
  tile(j?'GT':'ref',j?j-1:0,x,355,242)
 }
 txt(19,624,'输入图按模型预处理比例展示。六个视角按模型原始顺序排列。',18,ink,0)
 finish(code+'-six')
 }
}
