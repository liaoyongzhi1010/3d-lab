// Quantitative graphics from unedited float depth buffers. Requires Node.js 25, unzip and rsvg-convert.
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),assert=require('assert'),crypto=require('crypto')
const list={...require('./test.json'),X082:{name:'六柱椅背'},X080:{name:'四柱椅背'},N10:{name:'五灯支架'},H13:{name:'举臂玩偶'},N24:{name:'五齿工具'}}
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

const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex')
function load55(i){
 const p='data/'+i+'/',h=require('./'+p+'render.json'),q=require('./'+p+'truth.json')
 assert(sha(p+'truth.npz')===q.archive&&sha(p+'signals.npz')===h.signals&&sha(p+'input.png')===h.input&&q.input===h.input)
 function arr(file,mode,u8=false){
  const buf=cp.execFileSync('unzip',['-p',p+file+'.npz',mode+'.npy'],{maxBuffer:6e6}),len=10+buf.readUInt16LE(8)
  const a=buf.subarray(0,len).toString('ascii')
  assert(a.includes('(6, 320, 320)')&&a.includes(u8?'u1':'<f4')&&a.includes('False'))
  const r=new (u8?Uint8Array:Float32Array)(buf.buffer.slice(buf.byteOffset+len,buf.byteOffset+buf.length));assert(r.length===614400)
  return r
 }
 const box=require('./'+p+'boxes.json')
 let d={i,box,name:list[i].name,input:fs.readFileSync(p+'input.png').toString('base64'),tgs:arr('signals','tgs'),gt:arr('truth','gt'),cache:{}}
 for(let k of ['baseline','thick','bridge'])d[k]=arr('masks',k,true)
 return d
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
   else if(k==='flag')c=d.thick[a]?hit:slate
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
const labels={input:'输入原图',tgs:'TGS 深度',gt:'GT 深度',truth:'真实错误区域',baseline:'原方法核对',thick:'新方法核对',flag:'新方法原始检测'}
function panels(name,title,pairs,zoom=0,s=250,cols=['input','tgs','gt','truth','baseline','thick']){
 const pad=143,header=146,W=pad+cols.length*s+12,H=header+pairs.length*s+42
 text(20,36,title,26,1)
 text(21,67,cols.includes('flag')?'原始检测列的橙色为全部报警。其余对照列中，橙色为粘连核心，棕色为其他误填，粉色为漏检，青色为误报。':'红框定位该视角最大的粘连候选。橙色为粘连核心，棕色为其他误填。核对列用粉色标漏检，青色标误报。',17,0,'#40617b')
 text(21,94,(zoom?'放大同一局部，输入图保留全图。':'深度统一色标，浅色近、深色远。')+'左侧百分比为该视角全部粘连核心的检出率，按原方法 → 新方法排列。',16,0,'#40617b')
 cols.forEach((k,i)=>text(pad+s*(i+.5),129,labels[k],19,1,'#163248','middle'))
 pairs.forEach(([d,a],r)=>{
  let v=a||d.box.view,y=header+r*s
  text(13,y+.39*s,d.name,19,1);text(13,y+.39*s+28,d.i+' · V'+v,17)
  let scores=['baseline','thick'].map(k=>{
   let hit=0,n=0
   for(let j=(v-1)*102400;j<v*102400;j++)if(d.bridge[j]){hit+=d[k][j];n++}
   return n?(hit===n?'100':hit===0?'0':(100*hit/n).toFixed(1))+'%':'—'
  })
  text(13,y+.39*s+57,scores.join(' → '),15,1,'#266969')
  cols.forEach((k,c)=>draw(d,v,k,pad+c*s,y,s-5,zoom,k!=='flag'))
 })
 text(18,H-13,'同一视角核对几何，不做校正。红框来自 GT 对照。每种方法均取整图预测前景的前 20%。无合格粘连时不计算检出率。',15,0,'#4a657a')
 save(name,W,H)
}
const ps=items=>items.map(id=>{let [i,j]=id.split(':');return [load55(i),+j]})

if(process.argv[2]==='panel')panels(process.argv[3],process.argv[4],ps(process.argv.slice(6)),Number(process.argv[5]))

if(process.argv[2]==='all'){
 const seven=['input','tgs','gt','truth','flag','baseline','thick']
 panels('first','玩偶、长椅与小桌  /  选定视角的局部对照',ps(['H17:1','N25:2','G12:6']),1)
 panels('second','手臂粘连与跨视角差异',ps(['H17:5','H12:4','H20:2','H20:5']),1)
 panels('third','扫描物体  /  剪刀孔与两处漏检',ps(['G14:2','G01:2','G11:2']),1)
 panels('overview','从完整视角看粘连  /  检测与 GT 分开显示',ps(['N25:2','H17:5','G14:2','G01:2']),0,227,seven)
 panels('old','开发用例  /  沿用旧高斯场，重新检测',ps(['X080:1','X082:5','H13:5','N24:5','N10:5']),1)
 for(const id in list){
  const d=load55(id)
  panels(id,d.name+'  /  '+id+'   ·   '+(id in require('./dev.json')?'开发复查':id[0]==='G'?'扫描模型':'程序化模型')+'   ·   六视角',
    Array.from({length:6},(_,j)=>[d,j+1]),0,234,seven)
 }
}

if(process.argv[2]==='all'||process.argv[2]==='stats'){
 const lines=fs.readFileSync('test_cases.csv','utf8').trim().split('\n'),head=lines.shift().split(',')
 const rows=lines.map(line=>Object.fromEntries(line.split(',').map((x,i)=>[head[i],x]))).filter(r=>r.clear==='1')
 const cases=rows.filter(r=>r.rule==='baseline').map(a=>({a,b:rows.find(r=>r.id===a.id&&r.rule==='thick')}))
 const view=(x,y,fill)=>b.push('<circle cx="'+x+'" cy="'+y+'" r="6.4" fill="'+fill+'" stroke="white" stroke-width="1.2"/>')
 const old='#526c8b',now='#008578',W=1120,H=814
 text(22,40,'14 例明显粘连  /  新方法找回了多少误填像素？',26,1)
 text(22,73,'六视角按输入汇总，再对输入取平均。所有方法按每张图前景的 20% 标记疑点。',17,0,'#47617a')
 view(34,107,old);text(49,113,'原局部形态',17);view(196,107,now);text(210,113,'法向厚度',17)
 text(555,113,'粘连核心召回率',17,1,'#34536a','middle');text(990,113,'原方法 → 新方法',17,1,'#34536a','middle')
 const X=t=>244+618*t
 for(let j=0;j<6;j++){
  const x=X(j/5)
  rect(x,150,1,H-210,'#dce4ee')
  text(x,144,j*20+'%',15,0,'#5b7284','middle')
 }
 let y=155
 for(let group of [false,true]){
  rect(20,y,W-40,33,'#dfeaf1')
  text(30,y+23,group?'扫描模型    9 例中 4 例提升，平均 25.9% → 24.4%':'程序化模型    5 例全部提升，平均 25.4% → 39.0%',17,1)
  y+=53
  for(const {a,b:cur} of cases.filter(x=>x.a.id.startsWith('G')===group)){
    const u=+a.bridge_recall,v=+cur.bridge_recall
    text(30,y+6,a.id+'    '+list[a.id].name,17)
    rect(Math.min(X(u),X(v)),y-2,Math.abs(X(u)-X(v)),4,'#b5cadd')
    view(X(u),y,old);view(X(v),y,now)
    text(985,y+6,(100*u).toFixed(1)+'% → '+(100*v).toFixed(1)+'%',17,1,v>u?'#00695f':'#9f4534','middle')
    y+=35
  }
 }
 text(26,792,'9 例上升，5 例下降。新方法仅在五柱长椅和小桌上检出过半粘连核心。',18,1)
 save('stability',W,H)
}
