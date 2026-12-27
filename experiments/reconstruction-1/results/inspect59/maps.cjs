// Quantitative graphics from unedited float depth buffers. Requires Node.js 25, unzip and rsvg-convert.
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),assert=require('assert'),crypto=require('crypto')
function u32(n){const out=Buffer.alloc(4);out.writeUInt32BE(n);return out}
function chunk(k,a){const d=Buffer.concat([Buffer.from(k),a]);return Buffer.concat([u32(a.length),d,u32(zlib.crc32(d))])}

function unpack(file,k){
 let x=cp.execFileSync('unzip',['-p',file,k+'.npy'],{maxBuffer:5e6})
 return x.slice(10+x.readUInt16LE(8))
}

const gates=[]
for(let base of ['','supplement/','contrast/']){
 if(!fs.existsSync(base+'runs'))continue
 for(let sub of fs.readdirSync(base+'runs')){
   const root=base+'runs/'+sub+'/',file=root+'gate.npz'
   if(!fs.existsSync(file))continue
   const g=unpack(file,'gate'),pts=unpack(file,'gaps')
   const n=640,h=960,buf=Buffer.alloc(h*(n*3+1))
   let vals=[],counts=[]
   for(let v=0;v<6;v++){
     let total=0,u=0
     for(let y=0;y<320;y++)for(let x=0;x<320;x++){
      const off=(Math.floor(v/2)*320+y)*(n*3+1)+1+3*((v%2)*320+x)
      const a=g.readFloatLE(4*(v*1600+40*Math.floor(y/8)+Math.floor(x/8)))
      const hit=pts[v*320*320+320*y+x]
      assert(a>=-1e-6&&a<=1.000001);u+=hit
      total+=a
      buf.set(hit?[255,206,73]:[13+Math.round(23*a),32+Math.round(147*a),57+Math.round(127*a)],off)
     }
     counts.push(u);vals.push((total/(320*320)).toFixed(5))
   }
   assert.deepEqual(counts,JSON.parse(fs.readFileSync(root+'mask.json')).gaps)
   gates.push([sub,...counts,...vals])
   const out=Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),chunk('IHDR',Buffer.concat([u32(n),u32(h),Buffer.from([8,2,0,0,0])])),chunk('IDAT',zlib.deflateSync(buf)),chunk('IEND',Buffer.alloc(0))])
   fs.writeFileSync(root+'gate.png',out)
 }
}
fs.writeFileSync('gates.csv',['sample,gaps1,gaps2,gaps3,gaps4,gaps5,gaps6,mean_g1,mean_g2,mean_g3,mean_g4,mean_g5,mean_g6',...gates.map(q=>q.join(','))].join('\n')+'\n')
