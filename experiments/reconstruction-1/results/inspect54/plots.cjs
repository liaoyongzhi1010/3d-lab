// Quantitative chart rendered from camera-space z buffers, with the same mapping for all 36 depth tiles.
const {ids,titles,data}=require('./read.cjs')
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),regions=structuredClone(require('./regions.json'))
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
 const {tgs,gt}=values
 for(let j=0;j<N*N;j++){
  const i=j+(v-1)*N*N,a=tgs[i],b=gt[i]
  const key=mode.split('_')[0],flag=values[key+'_flag']?.[i]
  const hit=[255,179,60],falsePositive=[55,208,233],miss=[218,78,141],base=[92,114,138]
  let c=bg
  if(mode==='truth')c=a?(b?base:hit):bg
  else if(mode==='tgs'||mode==='gt')c=color(mode==='gt'?b:a)
  else if(a)c=mode.endsWith('_err')?(flag?(b?falsePositive:hit):b?base:miss):flag?hit:base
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

const named=[['scale','高斯尺度'],['variance','深度方差'],['shape','局部形态']]
const main=[['tgs','TGS 深度'],['gt','GT 深度'],['truth','GT 对照误填'],...named]
local('comparison',key,main,'三种信号能找到被填住的空隙吗？','第 3 列橙色为实际误填。后 3 列橙色为每个信号在整张前景中得分最高的 20%。同一行裁剪范围相同。',218)
const hitcols=[['truth','GT 对照误填'],...named.map(([k,s])=>[k+'_err',s])]
local('hits',key,hitcols,'每种信号分别找对了什么？','首列橙色为全部误填。其余三列中，橙色为命中，青色为误报，粉色为漏报。灰蓝色为未报警的重合前景。',247)
for(let j=0;j<3;j++){
 const list=Object.keys(regions[ids[j]]).map(v=>[j,+v])
 local(ids[j]+'-boxes',list,main,titles[j]+'  /  全部红框区域','比较同一视角下的真实误填和三种报警位置。橙色分别表示误填目标或信号选中区域。',218)
 const n=202,start=149
 text(22,39,titles[j]+'   '+ids[j]+'   /   六视角检查',27,1)
 text(22,74,'GT 对照行的橙色表示前景误填。其余三行的橙色表示各自最高的 20%。红框只用于评价。',16,0,'#364e6c')
 for(let v=1;v<=6;v++)text(start+(v-.5)*n,112,'V'+v,18,1,'#163248','middle')
 main.forEach(([k,label],a)=>{
  const yy=126+a*n
  text(19,yy+n*.5,label,18,1)
  for(let v=1;v<=6;v++)tile(j,v,k,start+(v-1)*n,yy,n-5, k==='truth'||k==='tgs'||k==='gt')
 })
 save(ids[j],start+n*6+12,126+n*6+12)
}

const extra=require('./extra.json')
const extraCols=[['input','输入原图'],['tgs','TGS 深度'],['truth','GT 对照误填'],...named]
const selections=[]
for (let [id,spec] of Object.entries(extra)){
 const j=objects.length
 objects.push(data(id));ids.push(id);titles.push(spec.name);regions[id]=spec.boxes
 const rows=Object.keys(regions[id]).map(v=>[j,+v])
 local(id+'-boxes',rows,extraCols,spec.name+'   '+id+'  /  补充检查','第 3 列橙色为实际误填，后三列为各信号选中的 20% 前景。右侧各列和 TGS 红框使用相同的放大视角。',212)
 selections.push(rows[0])
}
local('extra',selections,extraCols,'此前冲突组的其余七件物体  /  每件展示编号最小的核查视角','按原有清单展示。第三列橙色为实际误填，后三列橙色为各信号标出的位置。完整视角请打开单件对照。',177)

local('examples',[[ids.indexOf('H13'),5],[ids.indexOf('X080'),1]],extraCols,'补充例子  /  局部形态何时有帮助？','事后选取两个便于定位的视角。橙色分别为实际误填和各信号的报警位置，请同时留意未命中和误报。',226)
