const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),crypto=require('crypto')
const ids=['X082','N10','N24']
const titles=['六柱椅背','五灯支架','五齿工具']
function data(id){
 const prefix='data/'+id+'/',f=prefix+'fields.npz',meta=JSON.parse(fs.readFileSync(prefix+'source.json'))
 const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex')
 if(sha(f)!==meta.sha_archive||sha(prefix+'input.png')!==meta.input||sha('inspect_depth.py')!==meta.sha_script)throw Error('file changed '+id)
 function read(field){
  const a=cp.execFileSync('unzip',['-p',f,field+'.npy'],{maxBuffer:5000000})
  const h=10+a.readUInt16LE(8),s=a.subarray(0,h).toString('ascii')
  if(!s.includes('(6, 320, 320)')||!s.includes('False'))throw Error(s)
  const b=a.buffer.slice(a.byteOffset+h,a.byteOffset+a.length)
  const arr=field=='conflicts'?new Uint8Array(b):new Float32Array(b)
  if(arr.length!==6*320*320)throw Error('unexpected length')
  return arr
 }
 return {tgs:read('tgs'),gt:read('gt'),alpha:read('alpha'),conflicts:read('conflicts'),input:fs.readFileSync(prefix+'input.png').toString('base64')}
}
module.exports={ids,titles,data}
