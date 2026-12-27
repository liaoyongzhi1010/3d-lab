// Quantitative graphics from unedited float depth buffers. Requires Node.js 25, unzip and rsvg-convert.
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),assert=require('assert'),crypto=require('crypto')
const list={...require('./test.json'),X082:{name:'六柱椅背'},X080:{name:'四柱椅背'},N10:{name:'五灯支架'},H13:{name:'举臂玩偶'},N24:{name:'五齿工具'}}
const prev=fs.existsSync('../inspect55/data/N25/signals.npz')?'../inspect55/':'../15-局部几何形态与粘连识别/'
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex')

function get(i){
 const p=prev+'data/'+i+'/',u='data/'+i+'/',h=require(p+'render.json'),q=require(p+'truth.json'),r=require('./'+u+'record.json')
 assert(sha('reliability.py')===r.code&&r.archive===h.signals&&r.input===h.input)
 assert(sha(p+'truth.npz')===q.archive&&sha(p+'signals.npz')===h.signals&&sha(p+'input.png')===h.input&&q.input===h.input)
 const full=fs.existsSync(u+'confidence.npz')&&sha(u+'confidence.npz')===r.result
 if(!full&&!process.env.PREVIEW)throw Error('Missing verified float array '+i)
 function arr(file,mode,u8=false){
  const buf=cp.execFileSync('unzip',['-p',(file==='map'?'display/'+i+'/':file==='confidence'?u:p)+file+'.npz',mode+'.npy'],{maxBuffer:6e6}),len=10+buf.readUInt16LE(8)
  const a=buf.subarray(0,len).toString('ascii')
  assert(a.includes(mode==='gap'?'(640, 640)':'(6, 320, 320)')&&a.includes(u8?'u1':'<f4')&&a.includes('False'))
  const r=new (u8?Uint8Array:Float32Array)(buf.buffer.slice(buf.byteOffset+len,buf.byteOffset+buf.length));assert(r.length===(mode==='gap'?409600:614400))
  return r
 }
 const box=require(p+'boxes.json')
 let d={i,box,name:list[i].name,input:fs.readFileSync(p+'input.png').toString('base64'),tgs:arr('signals','tgs'),gt:arr('truth','gt'),cache:{}}

 d.confidence=full?arr('confidence','confidence'):Float32Array.from(arr('map','confidence',true),a=>a/255)
 if(full){
 const a=arr('confidence','alpha'),sd=arr('confidence','dispersion')
 d.rank=new Float32Array(a.length)
 for(let v=0;v<6;v++){
    const idx=[];for(let j=v*102400;j<(v+1)*102400;j++)if(a[j]>.5)idx.push(j)
    for(let [values,sign] of [[a,1],[sd,-1]]){
      idx.sort((s,t)=>sign*(values[s]-values[t]))
      for(let j=0;j<idx.length;){
        let k=j+1;while(k<idx.length&&values[idx[k]]===values[idx[j]])k++
        for(let h=j;h<k;h++)d.rank[idx[h]]+=(j+k)/(4*idx.length)
        j=k
      }
    }
 }
 }
 return d
}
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


const ok=[42,151,150],warn=[255,194,85],bad=[238,88,65],extra=[223,98,189],missing=[132,155,184]
const clrs=[[80,52,128],[110,91,181],[45,166,184],[129,221,158],[255,239,113]]
function conf(z){
 const n=Math.max(0,Math.min(3.999999,z*4)),lo=Math.floor(n)
 return clrs[lo].map((c,i)=>Math.round(c+(clrs[lo+1][i]-c)*(n-lo)))
}
function er(m,t){return !m?(t?missing:bg):!t?extra:Math.abs(m-t)/t<=.05?ok:Math.abs(m-t)/t<=.1?warn:bad}
function map(d,v,k){
 if(d.cache[k+v])return d.cache[k+v]
 const N=320,buf=Buffer.alloc(N*(3*N+1))
 for(let j=0;j<102400;j++){
  const a=j+(v-1)*102400,m=d.tgs[a],t=d.gt[a]
  let c=bg
  if(k==='gt'||k==='tgs')c=color(d[k][a])
  else c=k==='err'?er(m,t):m?conf(d.confidence[a]):bg
  const pos=1+j*3+Math.floor(j/N)
  for(let u=0;u<3;u++)buf[pos+u]=c[u]
 }
 return d.cache[k+v]=Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),chunk('IHDR',Buffer.concat([u32(N),u32(N),Buffer.from([8,2,0,0,0])])),chunk('IDAT',zlib.deflateSync(buf)),chunk('IEND',Buffer.alloc(0))]).toString('base64')
}
function draw(d,v,k,x,y,size,zoom=0,mark=true){
 if(k==='input'){rect(x,y,size,size,'#dee5eb');img(d.input,x,y,size);return}
 let box=d.box.boxes[v-1]
 let [l,t,w,h]=box||[0,0,320,320]
 const pad=1
 let side=zoom&&box?Math.min(320,Math.max(92,Math.round(Math.max(w,h)*2.3))):320
 let edge=a=>Math.min(320-side,Math.max(0,Math.round(a-side/2))),left=edge(l+w/2),top=edge(t+h/2)
 b.push('<svg x="'+x+'" y="'+y+'" width="'+size+'" height="'+size+'" viewBox="'+[left,top,side,side].join(' ')+'">')
 img(map(d,v,k),0,0,320);b.push('</svg>')
 if(!box||!mark)return
 const z=size/side,px=Math.max(2,l-pad-left),py=Math.max(2,t-pad-top),mx=Math.min(side-2,l+w+pad-left),my=Math.min(side-2,t+h+pad-top)
 for(const [col,a] of [['#fff',3.9],['#f21f32',2.25]])rect(x+px*z,y+py*z,(mx-px)*z,(my-py)*z,'none',col,a)
}

let labels=['输入原图','TGS 深度','GT 深度','真实误差','综合置信度 C']
const rgb=c=>'rgb('+c.join(',')+')'
function header(title,sub,size,left){
 text(24,40,title,26,1);text(24,72,sub,17,0,'#415872')
 for(let k=0;k<5;k++)text(left+k*(size+8)+size/2,110,labels[k],18,1,'#165b70','middle')
}
function footer(y){
 let x=30
 for(let [c,l,w] of [[ok,'误差 ≤5%',135],[warn,'5%～10%',136],[bad,'超过 10%',130],[extra,'多余前景',130],[missing,'缺失前景',160]]){
  rect(x,y,18,18,rgb(c));text(x+27,y+15,l,16);x+=w
 }
 for(let [col,title,x] of [[palette,'近',755],[clrs,'低',971]]){
  text(x-22,y+15,title,15); for(let j=0;j<5;j++)rect(x+j*29,y,29,17,rgb(col[j]))
  text(x+152,y+15,x===755?'远':'高',15)
 }
}
function row(d,v,y,size,left){
 let i=0;for(let k of ['input','tgs','gt','err','confidence'])draw(d,v,k,left+(size+8)*i++,y,size)
}
function show(ids,name,title,sub){
 const size=218,left=30
 header(title,sub,size,left)
 let y=123
 for(const [id,v,tag] of ids){
  const d=get(id)
  text(left,y+20,id+'  ·  '+d.name+'    V'+v+'       '+tag,17,1)
  row(d,v,y+30,size,left);y+=263
 }
 footer(y+10);save(name,1182,y+54)
}
function viewset(i){
 const d=get(i)
 header(i+'    '+d.name+'   /   六视角几何可靠性','标框沿用上一轮的多余连接区域。紫色表示置信度低，黄色表示置信度高。输入图是参考相机，红框只对应同一行的目标视角。',208,80)
 let y=123
 for(let v=1;v<=6;v++){text(24,y+108,'V'+v,20,1);row(d,v,y,208,80);y+=214}
 footer(y+10);save(i,1182,y+54)
}
function previews(){
 show([['N25',5,'椅背间隙'],['H17',5,'头部与手臂之间'],['X082',2,'椅背立柱']],'preview','深度误差与置信度    /    多余连接','红框沿用前一轮的几何标注。第四列看紫红色的多余表面，第五列看同一像素的分数。深紫为低分，黄色为高分。')
}

function patches(d){
 let out={}
 const s=24
 for(let v=1;v<=6;v++)for(let x=24;x<280;x+=6)for(let y=24;y<280;y+=6){
    let cnt=0,n=0,g=0,c=0,e=0
    for(let u=0;u<s;u++)for(let h=0;h<s;h++){
      let j=(v-1)*102400+(y+h)*320+x+u
      if(d.tgs[j]&&d.gt[j]){
       let l=Math.abs(d.tgs[j]-d.gt[j])/d.gt[j]
       cnt++;g+=+(l<=.05);c+=d.rank[j];e+=l
      }
    }
    if(cnt<.95*s*s)continue
    let key=g/cnt>.95?'correct':g/cnt<.05?'wrong':null
    let a=c/cnt
    if(!key)continue
    for(let dir of [1,-1]){
     let t=key+dir
     if(!out[t]||dir*out[t].rank<dir*a)out[t]={id:d.i,v,x,y,rank:a,err:e/cnt,n:cnt,good:g}
    }
 }
 return out
}

function local(){
 const d=get('H12'),q=patches(d),size=218,left=30
 labels[4]='两项排名均值 R'
 d.confidence=d.rank
 header('同一个玩偶    /    高分能保证深度准确吗？','红框为 24 × 24 像素示例。只在预测与真值都有表面的像素上取平均。示例按误差和分数挑选，全部物体的统计另列。',size,left)
 let y=123,rec=[]
 for(let [k,t] of [['correct1','高分，深度准确'],['wrong-1','较低分，深度偏差大'],['wrong1','高分，深度仍偏差大']]){
  let a=q[k]
  rec.push(a)
  d.box.boxes[a.v-1]=[a.x,a.y,24,24]
  text(left,y+20,'H12    V'+a.v+'      '+t+'       平均分 '+a.rank.toFixed(2)+'      平均相对误差 '+(100*a.err).toFixed(1)+'%',17,1)
  row(d,a.v,y+30,size,left);y+=263
 }
 footer(y+10);save('local',1182,y+54)
 fs.writeFileSync('regions.json',JSON.stringify(rec,null,2)+'\n')
}
previews()
show([['N10',5,'相邻灯头之间'],['N24',5,'齿间空隙'],['N07',2,'靠背立柱之间']],'thin','深度误差与置信度    /    细长部件','同一行的红框落在相同目标像素。真实误差一列的灰蓝色表示缺少预测，这些位置不能计算置信度。')
local()
if(!process.env.PREVIEW)for(let i in list){labels[4]='综合置信度 C';viewset(i)}
