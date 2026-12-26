// Quantitative chart rendered from camera-space z buffers, with the same mapping for all 36 depth tiles.
const {ids,titles,data}=require('./read.cjs')
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),regions=require('./regions.json')
const palette=[[255,243,178],[123,227,201],[41,170,194],[62,107,173],[88,61,134]]
const bg=[14,27,45], gray=[129,152,176], orange=[255,164,55], cyan=[57,224,222],pink=[240,74,128]
function color(z){
 if(z<=0)return bg
 const n=Math.max(0,Math.min(3.999999,(z-1.4)/1.1*4)),lo=Math.floor(n)
 return palette[lo].map((c,i)=>Math.round(c+(palette[lo+1][i]-c)*(n-lo)))
}
function u32(n){const out=Buffer.alloc(4);out.writeUInt32BE(n);return out}
function chunk(k,a){const d=Buffer.concat([Buffer.from(k),a]);return Buffer.concat([u32(a.length),d,u32(zlib.crc32(d))])}
function plot(values,mode,v){
 const N=320,buf=Buffer.alloc(N*(3*N+1))
 const {tgs,gt,alpha,conflicts}=values
 for(let j=0;j<N*N;j++){
  const i=j+(v-1)*N*N,a=tgs[i],b=gt[i],c=mode==='truth'?
    (a&&b?gray:a?orange:b?cyan:bg):mode==='risk'?(a?(conflicts[i]>=2?pink:gray):bg):mode==='weak'?(a?(alpha[i]<.9?pink:gray):bg):color(mode==='gt'?b:a)
  const pos=1+j*3+Math.floor(j/N)
  for(let k=0;k<3;k++)buf[pos+k]=c[k]
 }
 return Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),chunk('IHDR',Buffer.concat([u32(N),u32(N),Buffer.from([8,2,0,0,0])])),chunk('IDAT',zlib.deflateSync(buf)),chunk('IEND',Buffer.alloc(0))]).toString('base64')
}
const objects=ids.map(data)
let b=[]
const rect=(x,y,w,h,fill,stroke='none',sw=0)=>b.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>')
const text=(x,y,s,sz=18,bold=0,col='#163248',a='start')=>b.push('<text x="'+x+'" y="'+y+'" font-size="'+sz+'" fill="'+col+'" text-anchor="'+a+'" font-weight="'+(bold?700:400)+'">'+s+'</text>')
function img(png,x,y,w){b.push('<image x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" xlink:href="data:image/png;base64,'+png+'"/>')}
function tile(j,v,mode,x,y,w,marked=1,crop){
 const r=regions[ids[j]][v],c=crop||[0,0,320],z=w/c[2]
 b.push('<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" viewBox="'+[c[0],c[1],c[2],c[2]].join(' ')+'">')
 img(plot(objects[j],mode,v),0,0,320);b.push('</svg>')
 if(r&&marked){
  const [l,t,rw,rh]=r
  for(const [color,width] of [['#fff',4.8],['#ff2534',2.9]])rect(x+(l-c[0])*z,y+(t-c[1])*z,rw*z,rh*z,'none',color,width)
 }
}
function legend(x,y){
 text(x,y+14,'近  1.40',17,1)
 for(let k=0;k<220;k++)rect(x+72+k,y,1.5,15,'rgb('+color(1.4+k/219*1.1)+')')
 text(x+306,y+14,'2.50  远',17,1)
 rect(x+406,y,18,16,'#0e1b2d');text(x+434,y+14,'背景',16)
}
function save(name,W,H){
 const xml='<svg width="'+W+'" height="'+H+'" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" font-family="Hiragino Sans GB, sans-serif"><rect width="100%" height="100%" fill="#f5f8fb"/>'+b.join('')+'</svg>'
 cp.execFileSync('rsvg-convert',['--unlimited','-o','figures/'+name+'.png'],{input:xml});b=[]
}
const angles=['30° / +30°','90° / −20°','150° / +30°','210° / −20°','270° / +30°','330° / −20°']
for(let j=0;j<3;j++){
 const N=218,W=1650,H=616
 text(22,41,titles[j]+'    '+ids[j]+'    /    六视角深度',28,1)
 text(22,75,'相机坐标系 Z 值，共用色标。红框在两行位置相同。视角标注为方位角 / 仰角。',18,0,'#49647c')
 legend(1132,28)
 text(130,115,'输入原图',19,1,'#163248','middle')
 rect(15,230,232,232,'#dce4ed');img(objects[j].input,15,230,232)
 text(286,244,'TGS',19,1,'#175e73','middle');text(286,269,'预测',16,0,'#416481','middle')
 text(286,466,'GT',19,1,'#175e73','middle');text(286,491,'真值',16,0,'#416481','middle')
 for(let v=1;v<=6;v++){
  const x=326+(v-1)*N
  text(x+106,115,'V'+v+'   '+angles[v-1],17,1,'#163248','middle')
  tile(j,v,'tgs',x,134,N-5);tile(j,v,'gt',x,134+N,N-5)
 }
 text(20,597,['检查 V2、V5   |   观察靠背中部的立柱之间是否仍有空隙。','检查 V1、V2、V4、V5   |   对照灯头外缘、灯座及相邻支架的空隙。','检查 V1、V2、V4、V5   |   对照齿缝和齿顶。V3、V6 接近侧视，投影重叠不作计数依据。'][j],17,0,'#3c5875')
 save(ids[j],W,H)
}

function local(name,rows,cols,title,desc,size){
 const h=134, pad=133, W=pad+size*cols.length+16
 text(22,40,title,26,1)
 text(22,73,desc,17,0,'#3c5875')
 cols.forEach(([k,t],c)=>text(pad+size*(c+.5),111,t,18,1,'#163248','middle'))
 rows.forEach(([j,v],r)=>{
 const y=h+r*size
 const [lx,ly,w,h0]=regions[ids[j]][v],d=Math.max(w,h0)+18
 const limit=x=>Math.min(320-d,Math.max(0,Math.round(x-d/2)))
 const crop=[limit(lx+w/2),limit(ly+h0/2),d]
 text(15,y+size*.46,titles[j],19,1)
 text(15,y+size*.46+27,ids[j]+' · V'+v,16,0,'#50617c')
 cols.forEach(([k,t],c)=>{
 const x=pad+size*c
 if(k==='input'){rect(x,y,size-5,size-5,'#dce4ed');img(objects[j].input,x,y,size-5)}
 else tile(j,v,k,x,y,size-5,k==='tgs'||k==='gt',crop)
 })
 })
 save(name,W,h+size*rows.length+11)
}
const key=[[0,2],[1,5],[2,5]]
local('closeup',key,[['input','输入原图'],['tgs','TGS 深度'],['gt','GT 深度'],['truth','前景误差分布']],'同一视角放大   /   空隙是否保留？','最右列中，橙色为误填，青色为漏掉的前景，灰蓝为两者均有前景。颜色不表示距离误差大小。',250)
local('detection',key,[['tgs','TGS 深度'],['truth','用 GT 核对误填'],['weak','低不透明度'],['risk','多视角投影冲突']],'只看 3DGS，能定位到哪些误填？','第二列的橙色是待识别的误填。后两列粉色为各自报警位置，仅使用原始高斯渲染信息。',257)
