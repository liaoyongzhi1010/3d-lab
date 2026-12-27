// Quantitative graphics from unedited float depth buffers. Requires Node.js 25, unzip and rsvg-convert.
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),assert=require('assert'),crypto=require('crypto')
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



function unpack(file,k){
 let x=cp.execFileSync('unzip',['-p',file,k+'.npy'],{maxBuffer:5e6})
 return x.slice(10+x.readUInt16LE(8))
}
function tile(data,v,f){
 const n=320,buf=Buffer.alloc(n*(n*3+1))
 for(let j=0;j<n*n;j++){
   const k=j+(v-1)*n*n,a=j*3+1+Math.floor(j/n),m=f(data,k)
   buf.set(m?[64,161,157]:[12,33,54],a)
 }
 return Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),chunk('IHDR',Buffer.concat([u32(n),u32(n),Buffer.from([8,2,0,0,0])])),chunk('IDAT',zlib.deflateSync(buf)),chunk('IEND',Buffer.alloc(0))]).toString('base64')
}
const names=['原始 TGS','缩小 25%','缩小 45%','原彩色','RGB 75%','RGB 55%','翻转还原','翻转 75%','翻转 55%','GT']
let w=150
for(let j=0;j<10;j++)text(80+w*j+w/2,28,names[j],16,1,'#225472','middle')
for(const [r,[i,v]] of [['X082',2],['X082',5],['N10',5],['N24',2],['N24',5]].entries()){
 let y=46+w*r
 text(8,y+60,i,15,1);text(8,y+85,'V'+v,15)
 for(let j=0;j<9;j++){
   let k=Math.floor(j/3)+'_'+['1.0','0.75','0.55'][j%3]
   img(tile(unpack('probe/'+i+'/flags.npz',k),v,(d,k)=>(d[k>>3]>>(7-k%8))&1),80+w*j,y,w-3)
 }
 img(tile(unpack('../inspect55/data/'+i+'/truth.npz','gt'),v,(d,k)=>d.readFloatLE(k*4)>0),80+w*9,y,w-3)
}
save('probe',80+w*10,46+w*5)
