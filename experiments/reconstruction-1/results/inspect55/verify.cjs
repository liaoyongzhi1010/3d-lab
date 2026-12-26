// Independent check: derive each top-20% mask directly from the stored float scores.
const cp=require('child_process'),fs=require('fs'),assert=require('node:assert/strict'),crypto=require('crypto')
function table(path){
 const l=fs.readFileSync(path,'utf8').trim().split('\n'),header=l.shift().split(',')
 return l.map(r=>Object.fromEntries(r.split(',').map((x,j)=>[header[j],x])))
}
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex')
for(const split of ['dev','test']){
 const csv=table(split+'_views.csv')
 for(const i of Object.keys(require('./'+split+'.json'))){
  const path='data/'+i+'/',meta=require('./'+path+'render.json'),truth=require('./'+path+'truth.json')
  assert.equal(sha(path+'signals.npz'),meta.signals);assert.equal(sha(path+'input.png'),truth.input)
  assert.equal(sha('detect.py'),meta.script);assert.equal(sha(path+'truth.npz'),truth.archive)
  if(split==='test')assert.equal(sha(path+'gs_raw.npz'),meta.gs)
  const get=(file,k)=>{
   const a=cp.execFileSync('unzip',['-p',path+file+'.npz',k+'.npy'],{maxBuffer:3e6}),n=10+a.readUInt16LE(8)
   const C=file==='masks'?Uint8Array:Float32Array
   const u=new C(a.buffer.slice(a.byteOffset+n,a.byteOffset+a.length))
   assert.equal(u.length,614400);return u
  }
  const tgs=get('signals','tgs'),gt=get('truth','gt'),b=get('masks','bridge')
  for(let k of ['baseline','thick']){
   const s=get('signals',k),flag=get('masks',k)
   for(let j=0;j<6;j++){
    const row=csv.find(r=>r.id===i&&r.view==j+1&&r.rule===k)
    let fg=0,fp=0,bc=0,alarms=0,hits=0,nb=0,th=Infinity,next=-Infinity
    for(let q=102400*j;q<102400*(j+1);q++){
     if(tgs[q]===0){if(flag[q]||b[q])throw Error(i);continue}
     fg++
     if(gt[q]===0)fp++
     else if(b[q])throw Error(i)
     bc+=b[q]
     if(flag[q]){alarms++;hits+=+(gt[q]===0);nb+=b[q];th=Math.min(th,s[q])}
     else next=Math.max(next,s[q])
    }
    assert(th>next&&alarms===Math.round(.2*fg))
    assert.deepEqual([fg,fp,bc,alarms,hits,nb],[row.foreground,row.false_fg,row.bridge,row.flag,row.hit,row.bridge_hit].map(Number))
   }
  }
 }
 console.log(split,csv.length,'maps verified')
}
