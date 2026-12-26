// Quantitative graphics from unedited float depth buffers. Requires Node.js 25, unzip and rsvg-convert.
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),assert=require('assert'),crypto=require('crypto')
const list={...require('./test.json'),X082:{name:'六柱椅背'},X080:{name:'四柱椅背'},N10:{name:'五灯支架'},H13:{name:'举臂玩偶'},N24:{name:'五齿工具'}}
const prev=fs.existsSync('../inspect55/data/N25/signals.npz')?'../inspect55/':'../15-局部几何形态与粘连识别/'
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex')
function load56(i){
 const p=prev+'data/'+i+'/',u='data/'+i+'/',h=require(p+'render.json'),q=require(p+'truth.json'),r=require('./'+u+'record.json')
 assert(sha(u+'detection.npz')===r.archive&&sha('input_gap.py')===r.script&&r.signals===h.signals&&r.input===h.input)
 assert(sha(p+'truth.npz')===q.archive&&sha(p+'signals.npz')===h.signals&&sha(p+'input.png')===h.input&&q.input===h.input)
 function arr(file,mode,u8=false){
  const buf=cp.execFileSync('unzip',['-p',(['surface','detection','edge'].includes(file)?u:p)+file+'.npz',mode+'.npy'],{maxBuffer:6e6}),len=10+buf.readUInt16LE(8)
  const a=buf.subarray(0,len).toString('ascii')
  assert(a.includes(mode==='gap'?'(640, 640)':'(6, 320, 320)')&&a.includes(u8?'u1':'<f4')&&a.includes('False'))
  const r=new (u8?Uint8Array:Float32Array)(buf.buffer.slice(buf.byteOffset+len,buf.byteOffset+buf.length));assert(r.length===(mode==='gap'?409600:614400))
  return r
 }
 const box=require(p+'boxes.json')
 let d={i,box,name:list[i].name,input:fs.readFileSync(p+'input.png').toString('base64'),tgs:arr('signals','tgs'),gt:arr('truth','gt'),cache:{}}
 for(let k of ['thick','bridge'])d[k]=arr('masks',k,true)
 d.thickness=arr('signals','thick');d.share=arr('detection','share')
 for(let k of ['gap','evidence','combined'])d[k]=arr('detection',k,true)
 assert.deepStrictEqual(d.thick,arr('detection','thick',true))
 if(fs.existsSync(u+'surface.json')){
  const v=require('./'+u+'surface.json')
  assert(sha(u+'surface.npz')===v.archive&&sha('surface.py')===v.script)
  for(let k of ['projected','guided'])d[k]=arr('surface',k,true)
 }
 if(fs.existsSync(u+'edge.json')){
  const v=require('./'+u+'edge.json')
  assert(sha(u+'edge.npz')===v.archive&&sha('edge.py')===v.script)
  d.edge=arr('edge','edge',true);d.gradient=arr('edge','gradient')
 }
 return d
}

function table(file){
 const lines=fs.readFileSync(file,'utf8').trim().split('\n'),cols=lines.shift().split(',')
 return lines.map(line=>Object.fromEntries(line.split(',').map((x,i)=>[cols[i],x])))
}
function saveCsv(file,rows){
 const cols=Object.keys(rows[0])
 fs.writeFileSync(file,[cols.join(','),...rows.map(row=>cols.map(c=>row[c]??'').join(','))].join('\n')+'\n')
}
module.exports={load56,table,saveCsv,prev,list}
