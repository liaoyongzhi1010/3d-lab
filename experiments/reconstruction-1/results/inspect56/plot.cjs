// Quantitative graphics from unedited float depth buffers. Requires Node.js 25, unzip and rsvg-convert.
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),assert=require('assert'),crypto=require('crypto')
const {load56,table,prev,list}=require('./reader.cjs')
const palette=[[255,243,178],[123,227,201],[41,170,194],[62,107,173],[88,61,134]]
const bg=[14,27,45], gray=[129,152,176], orange=[255,164,55], cyan=[57,224,222],pink=[240,74,128]
function color(z){
 if(z<=0)return bg
 const n=Math.max(0,Math.min(3.999999,(z-1.20)/1.55*4)),lo=Math.floor(n)
 return palette[lo].map((c,i)=>Math.round(c+(palette[lo+1][i]-c)*(n-lo)))
}
function u32(n){const out=Buffer.alloc(4);out.writeUInt32BE(n);return out}
function chunk(k,a){const d=Buffer.concat([Buffer.from(k),a]);return Buffer.concat([u32(a.length),d,u32(zlib.crc32(d))])}

let b=[]
const rect=(x,y,w,h,fill,stroke='none',sw=0)=>b.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>')
const text=(x,y,s,sz=18,bold=0,col='#163248',a='start')=>b.push('<text x="'+x+'" y="'+y+'" font-size="'+sz+'" fill="'+col+'" text-anchor="'+a+'" font-weight="'+(bold?700:400)+'">'+s+'</text>')
function img(png,x,y,w){b.push('<image x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" xlink:href="data:image/png;base64,'+png+'"/>')}
function save(name,W,H){
 const xml='<svg width="'+W+'" height="'+H+'" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" font-family="Hiragino Sans GB, sans-serif"><rect width="100%" height="100%" fill="#f5f8fb"/>'+b.join('')+'</svg>'
 cp.execFileSync('rsvg-convert',['--unlimited','-o','figures/'+name+'.png'],{input:xml});b=[]
}

const hit=[255,174,49],other=[183,144,115],miss=[230,73,128],fp=[44,194,210],slate=[84,108,132]
function map(d,v,k){
 if(d.cache[k+v])return d.cache[k+v]
 const N=320,buf=Buffer.alloc(N*(3*N+1))
 for(let j=0;j<102400;j++){
  const a=j+(v-1)*102400,m=d.tgs[a],t=d.gt[a],g=d.bridge[a]
  let c=bg
  if(k==='gt'||k==='tgs')c=color(d[k][a])
  else if(m){
   if(k==='truth')c=g?hit:t?slate:other
   else if(k==='raw'||k==='source'||k==='center')c=d[k==='raw'?'guided':k==='source'?'projected':'evidence'][a]?hit:slate
   else c=d[k][a]?(g?hit:t?fp:other):(g?miss:slate)
  }
  const pos=1+j*3+Math.floor(j/N)
  for(let u=0;u<3;u++)buf[pos+u]=c[u]
 }
 return d.cache[k+v]=Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),chunk('IHDR',Buffer.concat([u32(N),u32(N),Buffer.from([8,2,0,0,0])])),chunk('IDAT',zlib.deflateSync(buf)),chunk('IEND',Buffer.alloc(0))]).toString('base64')
}
function draw(d,v,k,x,y,size,zoom=0,mark=true){
 if(k==='input'){rect(x,y,size,size,'#dee5eb');img(d.input,x,y,size);return}
 let box=d.box.boxes[v-1]
 let [l,t,w,h]=box||[0,0,320,320]
 const pad=Math.max(5,Math.round(.09*Math.max(w,h)))
 let side=zoom&&box?Math.min(320,Math.max(92,Math.round(Math.max(w,h)*2.3))):320
 let edge=a=>Math.min(320-side,Math.max(0,Math.round(a-side/2))),left=edge(l+w/2),top=edge(t+h/2)
 b.push('<svg x="'+x+'" y="'+y+'" width="'+size+'" height="'+size+'" viewBox="'+[left,top,side,side].join(' ')+'">')
 img(map(d,v,k),0,0,320);b.push('</svg>')
 if(!box||!mark)return
 const z=size/side,px=Math.max(2,l-pad-left),py=Math.max(2,t-pad-top),mx=Math.min(side-2,l+w+pad-left),my=Math.min(side-2,t+h+pad-top)
 for(const [col,a] of [['#fff',3.9],['#f21f32',2.25]])rect(x+px*z,y+py*z,(mx-px)*z,(my-py)*z,'none',col,a)
}
const labels={edge:'厚度＋明暗边缘',input:'输入原图',tgs:'TGS 深度',gt:'GT 深度',truth:'真实错误区域',thick:'仅局部厚度',guided:'厚度＋输入空隙',raw:'组合原始报警',source:'表面投影报警',center:'中心投影报警',projected:'仅输入空隙',combined:'中心＋厚度'}
function panel(name,title,items,zoom=true,cols=['input','tgs','gt','truth','thick','source','guided'],size=215,pair=['thick','guided']){
 const cache={},pairs=items.map(spec=>{let [id,j]=spec.split(':');return [cache[id]??=load56(id),Number(j)]})
 const pad=146,top=144,W=pad+cols.length*size+13,H=top+pairs.length*size+45
 text(21,36,title,26,1)
 text(21,67,'红框沿用上轮 GT 对照。报警列橙色为原始检测。核对时，橙色为命中粘连，粉色为漏检，青色为误报，棕色为其他误填。',16,0,'#375978')
 text(21,94,(zoom?'同一局部放大，输入图保留全图。':'整幅深度图使用统一色标，浅近深远。')+'左侧为该视角全部粘连核心的检出率，按'+labels[pair[0]]+' → '+labels[pair[1]]+'排列。',16,0,'#375978')
 cols.forEach((k,c)=>text(pad+(c+.5)*size,127,labels[k],18,1,'#17334a','middle'))
 pairs.forEach(([d,j],r)=>{
  const v=j||d.box.view,y=top+r*size
  text(12,y+.37*size,d.name,19,1)
  text(12,y+.37*size+28,d.i+' · V'+v,16)
  let scores=pair.map(k=>{
   let ok=0,n=0
   for(let a=(v-1)*102400;a<v*102400;a++)if(d.bridge[a]){ok+=d[k][a];n++}
   return n?(ok===n?'100':ok===0?'0':(ok/n*100).toFixed(1))+'%':'—'
  })
  text(12,y+.37*size+55,scores.join(' → '),15,1,'#146659')
  cols.forEach((k,c)=>draw(d,v,k,pad+c*size,y,size-5,zoom,!['source','raw','center'].includes(k)))
 })
 text(18,H-16,'空隙取自原图透明通道。仅厚度与组合方法都标记预测前景的 20%。明暗边缘与空隙分别测试。全程未改动深度。',15,0,'#456580')
 save(name,W,H)
}
if(process.argv[2]==='panel')panel(process.argv[3],process.argv[4],process.argv.slice(5))

function raw(f,k,t){
 const z=cp.execFileSync('unzip',['-p',f,k+'.npy'],{maxBuffer:4e6}),p=10+z.readUInt16LE(8)
 const h=z.subarray(0,p).toString('ascii')
 assert(h.includes('False')&&h.includes(t===Uint8Array?'u1':'<u2'))
 return new t(z.buffer.slice(z.byteOffset+p,z.byteOffset+z.length))
}
function projection(d,v,location,x,y,n,zoom){
 const f='data/'+d.i+'/trace.npz',m=raw(f,'mask',Uint8Array),w=raw(f,'v'+v,Uint16Array)
 let xs=[],ys=[],good=0,fg=0
 for(let k=0;k<w.length;k+=4){xs.push(w[k]);ys.push(w[k+1]);fg+=w[k+2];good+=w[k+3]}
 assert(+location.core===xs.length&&+location.onto_gap===good&&+location.onto_object===fg)
 const box=(a)=>[Math.min(...a),Math.max(...a)]
 const [l,r]=box(xs),[t,bb]=box(ys)
 const side=zoom?Math.min(640,Math.max(106,Math.ceil(Math.max(r-l,bb-t)*1.6))):640
 const clip=a=>Math.min(640-side,Math.max(0,Math.floor((a-side)/2)))
 const left=clip(l+r),top=clip(t+bb)
 if(!d.sourceMask){
  const N=640,line=3*N+1,buf=Buffer.alloc(N*line)
  for(let a=0;a<m.length;a++){
   let c=m[a]?[109,135,160]:d.gap[a]?[23,81,84]:bg
   const idx=3*a+Math.floor(a/N)+1
   for(let k=0;k<3;k++)buf[idx+k]=c[k]
  }
  d.sourceMask=Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),chunk('IHDR',Buffer.concat([u32(N),u32(N),Buffer.from([8,2,0,0,0])])),chunk('IDAT',zlib.deflateSync(buf)),chunk('IEND',Buffer.alloc(0))]).toString('base64')
 }
 b.push('<svg x="'+x+'" y="'+y+'" width="'+n+'" height="'+n+'" viewBox="'+[left,top,side,side].join(' ')+'">')
 img(d.sourceMask,0,0,640)
 for(let k=0;k<w.length;k+=4){
  const col=w[k+3]?'#ffb231':w[k+2]?'#ff5195':'#f9f6db'
  b.push('<circle cx="'+(w[k]+.5)+'" cy="'+(w[k+1]+.5)+'" r="'+(zoom?1.45:3.7)+'" fill="'+col+'"/>')
 }
 b.push('</svg>')
}
function where(){
 const rows=['N07:2','H17:5','N25:2','G11:4'],s=215,x0=162,y0=145,W=x0+6*s+12,H=y0+rows.length*s+45
 const audit=table('projection_audit.csv')
 text(19,34,'多出来的几何，投回输入图后落在哪里？',26,1)
 text(20,66,'左侧数字为落进输入空隙的像素数 / 该视角粘连核心像素总数。只用 GT 选出需分析的点，位置按 TGS 深度计算。',17,0,'#45637b')
 text(20,95,'右两列为输入轮廓。蓝灰为前景，深绿为空隙。橙点落入空隙，粉点落在前景，白点落在边缘或其他背景。',17,0,'#45637b')
 ;['输入原图','TGS 深度','GT 深度','橙色粘连核心','投回输入轮廓','输入轮廓放大'].forEach((v,c)=>text(x0+(c+.5)*s,128,v,18,1,'#17334a','middle'))
 rows.forEach((a,r)=>{
  const [id,j]=a.split(':'),v=+j,d=load56(id),y=y0+s*r,q=audit.find(o=>o.id===id&&o.view==j)
  text(15,y+72,d.name,19,1);text(15,y+101,id+' · V'+v,16)
  text(15,y+133,q.onto_gap+' / '+q.core,19,1,'#11685b')
  ;['input','tgs','gt','truth'].forEach((k,c)=>draw(d,v,k,x0+c*s,y,s-5,true))
  for(let c=4;c<6;c++)projection(d,v,q,x0+c*s,y,s-5,c===5)
 })
 text(20,H-15,'只用于解释报警来源。中间三列放大同一局部，红框沿用原位置。右两列画出该视角全部粘连核心的投影，点大小为便于阅读而放大。',15,0,'#40617b')
 save('where',W,H)
}
if(process.argv[2]==='where')where()

function stats(){
 const data=table('cases.csv').filter(x=>x.split==='test'&&x.clear==='1')
 const rows=data.filter(x=>x.rule==='thick'),W=1140,H=810,X=760
 text(22,39,'加入原图空隙，14 个输入的粘连召回率如何变化？',26,1)
 text(22,74,'各输入先汇总六个视角。增幅最大的两例是家具组和直升机，中位变化为 −0.17 个百分点。',17,0,'#42627a')
 const col=[27,242,394,546],headers=['样本','仅厚度','加空隙','加明暗边缘']
 headers.forEach((h,j)=>text(col[j],114,h,17,1,'#14354c',j?'middle':'start'))
 text(859,114,'加空隙与仅厚度之差（百分点）',17,1,'#14354c','middle')
 const fmt=n=>(100*n).toFixed(1)+'%'
 let y=151
 for(let row of rows){
   const get=k=>+data.find(z=>z.id===row.id&&z.rule===k).bridge_recall
   const a=get('thick'),c=get('guided'),d=get('edge')
   if(row.id==='G01')y+=17
   rect(20,y-26,W-40,36,Math.floor((y-151)/41)%2?'#fff':'#edf3f7')
   ;[row.id+'    '+list[row.id].name,fmt(a),fmt(c),fmt(d)].forEach((v,j)=>text(col[j],y,v,17,j===2,'#19364c',j?'middle':'start'))
   let diff=(c-a)*100,l=diff*29,color=diff>0?'#057a68':diff===0?'#718392':'#ac4835'
   rect(X,y-26,1.3,36,'#91aabd');rect(X+Math.min(0,l),y-15,Math.abs(l),16,color)
   text(X+l+(diff<0?-8:8),y,(diff>0?'+':'')+diff.toFixed(2),16,1,color,diff<0?'end':'start')
   y+=41
 }
 text(25,773,'前 5 例为程序化模型，后 9 例为扫描模型。加入空隙后 5 例上升、1 例持平、8 例下降。',17,1)
 save('stability',W,H)
}
function gallery(){
 const full=['input','tgs','gt','truth','thick','source','guided','edge']
 panel('gained','局部改善  /  选取视角，完整结果按每例六视角统计',['N07:2','G05:4','G11:4'])
 panel('limits','同一物体换个视角  /  仍然漏检的区域',['N07:1','G05:6','G11:2'])
 panel('familiar','五柱长椅与举臂玩偶  /  同一批输入的复查',['N25:2','H17:5','H20:2'])
 panel('color','单独增加明暗边缘  /  举臂和腿间的错误连接',['H17:5','H20:2','N25:2','G11:4'],true,['input','tgs','gt','truth','thick','edge'],244,['thick','edge'])
 panel('center','第一轮  /  高斯中心很少投进原图空隙',['N25:2','H17:5','G11:4'],true,['input','tgs','gt','truth','thick','center','combined'],214,['thick','combined'])
 panel('overview','同时查看几何与原始报警  /  新旧方法共用同一个高斯场',['N07:2','G11:4','N25:2','H17:5'],false,['input','tgs','gt','truth','thick','raw','guided'],223)
 for(const i of Object.keys(list)){
  panel(i,list[i].name+'    '+i+'    /    '+(i in require('./dev.json')?'开发复查':'配对复查')+'   ·   六视角',Array.from({length:6},(_,j)=>i+':'+(j+1)),false,full,211)
 }
 where();stats()
}
if(process.argv[2]==='all')gallery()
if(process.argv[2]==='stats')stats()
