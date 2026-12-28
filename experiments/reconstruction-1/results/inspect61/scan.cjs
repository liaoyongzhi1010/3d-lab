// Read RGB rows, only for measuring archived images and drawing the same scan lines.
const fs=require('fs'),zlib=require('zlib'),path=require('path')
function load(file) {
 const raw=fs.readFileSync(file),w=raw.readUInt32BE(16),h=raw.readUInt32BE(20),b=raw[25]===6?4:3
 if(w!==640||h!==960||raw[24]!==8||![2,6].includes(raw[25])||raw[28])throw Error(file)
 const step=w*b,chunks=[]
 for(let i=8;i<raw.length;){const n=raw.readUInt32BE(i);if(raw.toString('ascii',i+4,i+8)==='IDAT')chunks.push(raw.subarray(i+8,i+n+8));i+=12+n}
 const z=zlib.inflateSync(Buffer.concat(chunks)),u=Buffer.alloc(step*h)
 function pred(a,b,c){const s=a+b-c,da=Math.abs(s-a),db=Math.abs(s-b),dc=Math.abs(s-c);return da<=db&&da<=dc?a:db<=dc?b:c}
 for(let y=0;y<h;y++){
 const t=z[(step+1)*y]
 for(let x=0;x<step;x++){
   let j=step*y+x,l=x<b?0:u[j-b],p=y===0?0:u[j-step],q=x<b||!y?0:u[j-step-b]
   u[j]=z[j+y+1]+(t===0?0:t===1?l:t===2?p:t===3?((l+p)>>1):pred(l,p,q))
 }}
 return (v,x,y)=>{const j=((y+320*Math.floor((v-1)/2))*640+x+320*((v-1)%2))*b;return [u[j],u[j+1],u[j+2]]}
}
function scan(f,v,y,t=12,chair=false) {
 const sides=[];for(let j=0;j<320;j++)sides.push(f(v,j,2),f(v,j,317),f(v,2,j),f(v,317,j))
 let bg=[0,1,2].map(c=>sides.map(z=>z[c]).sort((a,b)=>a-b)[640]),a=[],s=-1
 for(let x=0;x<=320;x++){
   const ok=x<320&&(chair?f(v,x,y)[0]-f(v,x,y)[1]>t:f(v,x,y).reduce((sum,c,j)=>sum+(c-bg[j])**2,0)>3*t*t)
   if(ok&&s<0)s=x
   if(!ok&&s>=0){if(x-s>=3)a.push([s,x-1]);s=-1}
 }
 return a
}
module.exports={load,scan}
