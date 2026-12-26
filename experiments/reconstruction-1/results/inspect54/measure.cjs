const {ids,titles,data,signals}=require('./read.cjs')
const regions=structuredClone(require('./regions.json')),fs=require('fs'),assert=require('node:assert/strict')
const more=require('./extra.json'),all=ids.concat(Object.keys(more))
for (let [i,a] of Object.entries(more))regions[i]=a.boxes
function roc(d,s,q){
 const p=q.slice().sort((a,b)=>d[s][a]-d[s][b])
 let pos=0,neg=0,credit=0
 for(let i=0;i<p.length;){
  let j=i,yes=0,no=0
  while(j<p.length&&d[s][p[i]]===d[s][p[j]]){
   if(d.gt[p[j]]===0)yes++;else no++
   j++
  }
  credit+=yes*(neg+.5*no);pos+=yes;neg+=no;i=j
 }
 return pos&&neg?credit/(pos*neg):null
}
const fields=['fg','extra','flags','hits']
const div=(a,b)=>b?a/b:null
function score(r){
 return {...r,precision:div(r.hits,r.flags),recall:div(r.hits,r.extra),F1:div(2*r.hits,r.flags+r.extra),base_rate:div(r.extra,r.fg)}
}
function measure(d,v,box){
 const [x,y,w,h]=box||[0,0,320,320]
 const pixels=[]
 for(let b=y;b<y+h;b++)for(let a=x;a<x+w;a++){
  const k=102400*(v-1)+b*320+a
  if(d.tgs[k]>0)pixels.push(k)
 }
 return signals.map(s=>{
  const r={id:d.id,scope:box?'box':'full',view:v,signal:s,fg:pixels.length,extra:0,flags:0,hits:0,AUROC:roc(d,s,pixels)}
  for(const k of pixels){
   const wrong=d.gt[k]===0,alarm=d[s+'_flag'][k]
   if(wrong)r.extra++
   r.flags+=alarm
   if(wrong&&alarm)r.hits++
  }
  if(!box)assert.equal(r.flags,Math.round(.2*r.fg))
  return score(r)
 })
}
function merge(rows,id,scope,signal){
 const q=rows.filter(z=>z.scope===scope&&z.signal===signal&&z.id===id)
 const result={id,scope,view:q.map(x=>x.view).join('+'),signal}
 for(let k of fields)result[k]=q.reduce((acc,a)=>acc+a[k],0)
 const aucs=q.map(a=>a.AUROC).filter(x=>x!=null)
 result.AUROC=aucs.reduce((a,b)=>a+b,0)/aucs.length
 return score(result)
}
let rows=[],summary=[]
const check=[3702,6735,19860]
for(const i of all){
 const d=data(i)
 for(let v=1;v<=6;v++){
  rows.push(...measure(d,v))
  if(regions[i][v])rows.push(...measure(d,v,regions[i][v]))
 }
 for(let scope of ['box','full'])for(let signal of signals){
  let r=merge(rows,i,scope,signal)
  if(scope==='box'&&ids.includes(i))assert.equal(r.extra,check[ids.indexOf(i)])
  summary.push(r)
 }
}
const table=(name,arr)=>fs.writeFileSync(name+'.csv',[Object.keys(arr[0]).join(','),...arr.map(r=>Object.values(r).join(','))].join('\n')+'\n')
table('views',rows.filter(x=>ids.includes(x.id)));table('summary',summary.filter(x=>ids.includes(x.id)))
table('extra_views',rows.filter(x=>!ids.includes(x.id)));table('extra_summary',summary.filter(x=>!ids.includes(x.id)))
for(const r of summary)console.log(r.id,r.scope,r.signal,r.extra,r.flags,r.hits,...['AUROC','precision','recall','F1','base_rate'].map(f=>r[f]?.toFixed(3)))
