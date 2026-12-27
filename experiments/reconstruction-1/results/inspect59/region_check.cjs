// For visual diagnosis only. Fixed rectangles in the 320 x 320 camera frames.
const {load}=require('./scan.cjs'),fs=require('fs'),cp=require('child_process')
const cases=[['H17',5,48,13,178,153],['N30',5,44,62,269,132],['N30',2,51,61,259,132],['N05',4,44,66,261,202]]
const rows=['id,seed,view,x0,y0,x1,y1,area,gap_pixels,mean_g,mean_scale,red_A,red_F,red_K,red_GT']
function unpack(file,k){
 const buf=cp.execFileSync('unzip',['-p',file,k+'.npy'],{maxBuffer:5e6})
 return buf.slice(10+buf.readUInt16LE(8))
}
for(let [i,v,x,y,u,w] of cases)for(let seed of [42,123,2026]){
 let root='runs/'+i+'-'+seed+'/',reg=unpack(root+'gate.npz','gate'),gaps=unpack(root+'gate.npz','gaps')
 let score=0,n=0,s=(u-x)*(w-y)
 for(let j=y;j<w;j++)for(let a=x;a<u;a++){
  score+=reg.readFloatLE(4*((v-1)*1600+Math.floor(j/8)*40+Math.floor(a/8)))
  n+=gaps[(v-1)*320*320+j*320+a]
 }
 let red=[]
 for(let arm of ['A','F','K','GT']){
   if(i!=='H17'){red.push('');continue}
   const f=load((arm==='GT'||arm==='A'&&seed===42?'data/'+i+'/':root)+arm+'.png')
   let count=0
   for(let j=y;j<w;j++)for(let a=x;a<u;a++){
     let [r,g,b]=f(v,a,j)
     if(r-g>70&&r-b>75)count++
   }
   red.push(count)
 }
 rows.push([i,seed,v,x,y,u,w,s,n,(score/s).toFixed(5),(.75*(1-score/s)).toFixed(5),...red].join(','))
}
fs.writeFileSync('region_check.csv',rows.join('\n')+'\n')
