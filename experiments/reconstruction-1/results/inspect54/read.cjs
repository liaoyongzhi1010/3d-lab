const fs=require('fs'),cp=require('child_process'),crypto=require('crypto'),assert=require('node:assert/strict')
const ids=['X082','N10','N24'],titles=['六柱椅背','五灯支架','五齿工具'],signals=['scale','variance','shape']
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex')
const prior=fs.existsSync('../inspect53/data/X082/fields.npz')?'../inspect53/':'../13-原始深度核查与错误识别/'
function array(f,k){
 const a=cp.execFileSync('unzip',['-p',f,k+'.npy'],{maxBuffer:5000000})
 const h=10+a.readUInt16LE(8),s=a.subarray(0,h).toString('ascii')
 assert(s.includes('(6, 320, 320)')&&s.includes('False')&&s.includes('<f4'))
 const v=new Float32Array(a.buffer.slice(a.byteOffset+h,a.byteOffset+a.length))
 assert(v.length===6*320*320&&v.every(x=>Number.isFinite(x)&&x>=0))
 return v
}
function data(i){
 const old=(ids.includes(i)?prior:'')+'data/'+i+'/',d='data/'+i+'/',n=d+'signals.npz',f=old+'fields.npz'
 const h=JSON.parse(fs.readFileSync(old+'source.json')),r=JSON.parse(fs.readFileSync(d+'probe.json'))
 assert.equal(sha(old+'input.png'),h.input);assert.equal(h.sha_gs,r.gs_hash);assert.equal(h.sha_raw,r.raw_hash)
 assert.equal(h.sha_archive,sha(f));assert.equal(sha(n),r.sha);assert.equal(sha('probe.py'),r.script)
 assert.deepEqual(require('./regions.json'),JSON.parse(fs.readFileSync(prior+'regions.json')))
 let record={id:i,tgs:array(f,'tgs'),gt:array(f,'gt'),input:fs.readFileSync(old+'input.png').toString('base64')}
 const area=320*320
 for(const s of signals){
  const v=record[s]=array(n,s),flag=record[s+'_flag']=new Uint8Array(area*6)
  for(let j=0;j<6;j++){
   let order=[]
   for(let q=j*area;q<(j+1)*area;q++)if(record.tgs[q]>0)order.push(q)
   order.sort((a,b)=>v[b]-v[a]||a-b)
   let keep=Math.round(order.length*.2)
   assert(v[order[keep-1]]!==v[order[keep]],'tie at threshold')
   for(let rank=0;rank<keep;rank++)flag[order[rank]]=1
  }
 }
 return record
}
module.exports={ids,titles,signals,data,prior}
