// Diagnostic only. Measure the separation of the yellow tops, not the joint 3D object count.
const fs=require('fs'),{load}=require('./scan.cjs')
function parts(im,v,t,base=false) {
 const L=322,m=new Uint8Array(L*L),p=[]
 for(let y=0;y<320;y++)for(let x=0;x<320;x++){
  const [r,g,b]=im(v,x,y)
  if(base ? r-g>t&&g-b<45 : r-b>2*t&&g-b>t)m[(y+1)*L+x+1]=1
 }
 for(let i=0;i<m.length;i++)if(m[i]){
  const q=[i];m[i]=0
  let s=0,u=0,w=0
  for(let j=0;j<q.length;j++){
    const k=q[j]
    s++;u+=k%L-1;w+=Math.floor(k/L)-1
    for(const d of [-L-1,-L,-L+1,-1,1,L-1,L,L+1])if(m[k+d]){q.push(k+d);m[k+d]=0}
  }
  if(s>=120)p.push([Math.round(u/s),Math.round(w/s),s])
 }
 return p.sort((a,b)=>a[0]-b[0])
}
const file=(i,n,a)=>(['N26','N28','H18'].includes(i)?'supplement/':'')+(a==='GT'||(a==='A'&&n===42)?'data/'+i:i==='N10'&&n<2718?'archive/'+i+'-'+n:'runs/'+i+'-'+n)+'/'+a
module.exports={parts,file}
if(require.main===module){
 const rows=['id,seed,arm,view,threshold,min_area,yellow_regions,areas'],bases=['id,seed,arm,view,threshold,min_area,red_regions,areas']
 for(let i of ['N10','N30','N03','N26'])for(let n of (i==='N10'?[42,123,2026,2718,31415]:[42,123,2026]))for(let a of i==='N26'?['A','F','K','GT']:['F','K','GT']){
  const f=file(i,n,a)+'.png'
  if(!fs.existsSync(f))continue
  const im=load(f)
  if(i==='N26')for(let v of [2,5])for(let t of [55,65,75]){
   const p=parts(im,v,t,true)
   bases.push([i,n,a,v,t,120,p.length,p.map(z=>z[2]).join(' ')].join(','))
  }
  for(let v of i==='N26'?[2,5]:[5])for(let t of [25,35,45]){
    const p=parts(im,v,t)
    rows.push([i,n,a,v,t,120,p.length,p.map(z=>z[2]).join(' ')].join(','))
  }
 }
 fs.writeFileSync('sockets.csv',bases.join('\n')+'\n')
 fs.writeFileSync('bulbs.csv',rows.join('\n')+'\n')
}
