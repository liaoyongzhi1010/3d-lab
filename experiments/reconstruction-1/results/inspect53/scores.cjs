const {ids,titles,data}=require('./read.cjs')
const R=require('./regions.json'),fs=require('fs')
function counts(i,d,v,box){
 const {tgs,gt,alpha,conflicts}=d
 const [x,y,w,h]=box||[0,0,320,320]
 const a={id:i,scope:box?'box':'full',view:v,fg:0,extra:0,missed:0,common:0,sum_zerr:0,opaque_silent:0}
 for(let s of ['alpha','conflict','either']){a[s+'_flags']=0;a[s+'_hits']=0}
 for(let r=y;r<y+h;r++)for(let c=x;c<x+w;c++){
 const k=(v-1)*102400+r*320+c,A=tgs[k]>0,B=gt[k]>0
 if(A!==(alpha[k]>.5)) throw Error('mask mismatch')
 if(B&&!A)a.missed++
 if(!A)continue
 a.fg++
 if(B){a.common++;a.sum_zerr+=Math.abs(tgs[k]-gt[k])}
 else a.extra++
 const weak=alpha[k]<.9,conf=conflicts[k]>=2
 for(let [s,m] of [['alpha',weak],['conflict',conf],['either',weak||conf]])if(m){a[s+'_flags']++;if(!B)a[s+'_hits']++}
 if(!B&&alpha[k]>=.9&&conflicts[k]===0)a.opaque_silent++
 }
 return a
}
const result=[]
function merge(arr,scope){
 const dest={id:arr[0].id,scope,view:'merged'}
 for(let k of Object.keys(arr[0]).slice(3))dest[k]=arr.reduce((a,b)=>a+b[k],0)
 return dest
}
for(const i of ids){
 const d=data(i),rows=[],boxes=[]
 for(let v=1;v<=6;v++){
 rows.push(counts(i,d,v))
 if(R[i][v])boxes.push(counts(i,d,v,R[i][v]))
 }
 result.push(...rows,...boxes,merge(rows,'full'),merge(boxes,'box'))
}
for(let r of result){
 r.mae=r.sum_zerr/r.common
 for(let s of ['alpha','conflict','either']){
 r[s+'_precision']=r[s+'_flags']?r[s+'_hits']/r[s+'_flags']:null
 r[s+'_recall']=r.extra?r[s+'_hits']/r.extra:null
 }
 if(r.view=='merged'||(r.scope=='box'&&r.view==(r.id=='X082'?2:5)))console.log(r.id,r.view,r.scope,r.extra,r.either_hits,r.either_flags,r.opaque_silent,...[r.alpha_recall,r.conflict_recall,r.either_recall,r.either_precision,r.opaque_silent/r.extra,r.mae].map(a=>a.toFixed(4)))
}
fs.writeFileSync('diagnosis.csv',[Object.keys(result[0]).join(','),...result.map(x=>Object.values(x).join(','))].join('\n')+'\n')
