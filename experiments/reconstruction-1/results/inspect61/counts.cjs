// Descriptive measurements of the two selected views. Never used at generation.
const fs=require('fs'),{load,scan}=require('./scan.cjs')
const ids=['X106','X082','N24'],arms=['A','F','J','K','GT'],data={}
function caps(f,v,t){
 const top=Array.from({length:320},(_,x)=>{
  for(let y=5;y<165;y++){const [r,g,b]=f(v,x,y);if(r-Math.max(g,b)>t)return y}
  return 300
 })
 const peaks=[]
 for(let i=6;i<314;i++)if(top[i]<295&&top[i]===Math.min(...top.slice(i-5,i+6))){
   if(peaks.length&&i-peaks.at(-1).at(-1)<8)peaks.at(-1).push(i)
   else peaks.push([i])
 }
 return peaks.map(p=>[Math.round((p.at(-1)+p[0])/2),top[p[0]]])
}
const csv=['id,seed,arm,view,rule,cutoff,y,primary,count,xy']
for(const id of ids)for(const n of [42,123,2026]){
 data[id+'-'+n]={}
 for(const arm of arms){
  data[id+'-'+n][arm]={}
  const p=arm==='GT'?'truth/'+id+'/GT.png':'runs/'+id+'-'+n+'/'+arm+'.png'
  if(!fs.existsSync(p))continue
  const f=load(p)
  for(const v of [2,5]){
   const chair=id==='X082',cap=id==='X106'
   const y=chair?(v===2?130:140):120
   for(const d of [-1,0,1]){
    const t=cap?80+d*10:chair?90:10
    const pts=cap?caps(f,v,t):scan(f,v,y+d*4,t,chair).filter(([x,b])=>b-x>=4).map(([x,b])=>[Math.round((x+b)/2),y+d*4])
    if(d===0)data[id+'-'+n][arm][v]=pts
    csv.push([id,n,arm,v,cap?'red_cap_outline':chair?'red_run':'foreground_run',t,cap?'':y+d*4,+(d===0),pts.length,pts.map(p=>p.join('/')).join(' ')].join(','))
   }
  }
 }
}
fs.writeFileSync('tables/counts.csv',csv.join('\n')+'\n')
module.exports=data
