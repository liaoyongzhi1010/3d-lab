// All labels stay on evaluation side. Double check ranking and the prior counts.
const {load56,table,saveCsv,prev,list}=require('./reader.cjs'),assert=require('node:assert/strict')
const first=process.argv[2]==='center'
const methods=first?['thick','evidence','combined']:['thick','evidence','combined','projected','guided','edge']
const output=first?'center/':''
const divide=(a,b)=>b?a/b:null
function score(r){
 return {...r,coverage:divide(r.flag,r.foreground),bridge_recall:divide(r.bridge_hit,r.bridge),
        bridge_precision:divide(r.bridge_hit,r.flag),precision:divide(r.hit,r.flag),recall:divide(r.hit,r.false_fg),
        F1:divide(2*r.hit,r.false_fg+r.flag),false_alarm:divide(r.flag-r.hit,r.foreground-r.false_fg)}
}
const fields=['foreground','false_fg','bridge','flag','hit','bridge_hit']
function evaluate(d,split,previous){
 const obj=[],images=[]
 for(let j=0;j<6;j++){
  let index=[]
  for(let k=j*102400;k<(j+1)*102400;k++){
    if(!d.tgs[k]){assert(!(d.thick[k]||d.evidence[k]||d.combined[k]||d.bridge[k]));continue}
    index.push(k)
    assert(d.share[k]>=0&&d.share[k]<=1&&+(d.share[k]>.5)===d.evidence[k])
    assert(!d.bridge[k]||!d.gt[k])
  }
  index.sort((a,b)=>d.evidence[b]-d.evidence[a]||d.thickness[b]-d.thickness[a]||a-b)
  const n=Math.round(.2*index.length)
  for(let m=0;m<index.length;m++)assert.equal(d.combined[index[m]],+(m<n))
  if(!first){
   index.sort((a,b)=>d.projected[b]-d.projected[a]||d.thickness[b]-d.thickness[a]||a-b)
   for(let m=0;m<index.length;m++)assert.equal(d.guided[index[m]],+(m<n))
   for(let k=(j*102400);k<(j+1)*102400;k++)if(!d.tgs[k])assert(!(d.projected[k]||d.guided[k]))
  }
  if(!first){
   index.sort((a,b)=>d.thickness[a]-d.thickness[b]||a-b)
   const priority=new Float64Array(614400)
   index.forEach((v,k)=>{priority[v]=(k+.5)/index.length+d.gradient[v]})
   index.sort((a,b)=>priority[b]-priority[a]||a-b)
   for(let m=0;m<index.length;m++)assert.equal(d.edge[index[m]],+(m<n))
   for(let k=j*102400;k<(j+1)*102400;k++)if(!d.tgs[k])assert(!d.edge[k])
  }
  const past=previous.find(r=>r.id===d.i&&r.rule==='thick'&&+r.view===j+1)
  assert.equal(+past.clear,+d.box.clear)
  for(let key of methods){
   let z={id:d.i,split,view:j+1,rule:key,clear:+d.box.clear,foreground:index.length,false_fg:0,bridge:0,flag:0,hit:0,bridge_hit:0}
   for(const k of index){
    const f=d[key][k],b=d.bridge[k],t=+(d.gt[k]===0)
    z.false_fg+=t;z.bridge+=b;z.flag+=f;z.hit+=f*t;z.bridge_hit+=f*b
   }
   if(key==='thick')for(const k of fields)assert.equal(z[k],+past[k])
   if(!['evidence','projected'].includes(key))assert.equal(z.flag,n)
   images.push(score(z))
  }
 }
 for(let key of methods){
  const z={id:d.i,split,view:'all',rule:key,clear:+d.box.clear}
  for(const k of fields)z[k]=images.filter(x=>x.rule===key).reduce((s,x)=>s+x[k],0)
  obj.push(score(z))
 }
 return [images,obj]
}
const cases=[],views=[]
for(const split of ['dev','test']){
 const previous=table(prev+split+'_views.csv')
 for(const id of Object.keys(require('./'+split+'.json'))){
  const [a,b]=evaluate(load56(id),split,previous)
  cases.push(...b);views.push(...a)
 }
}
saveCsv(output+'cases.csv',cases);saveCsv(output+'views.csv',views)
const all=cases.filter(x=>x.split==='test'),clear=all.filter(x=>x.clear)
const groups={clear,scans:clear.filter(x=>x.id[0]==='G'),procedural:clear.filter(x=>x.id[0]!=='G'),any:all.filter(x=>x.bridge),none:all.filter(x=>!x.bridge),all,dev:cases.filter(x=>x.split==='dev')}
const summary=[]
const mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null
for(const [group,items] of Object.entries(groups)){
 for(const rule of methods){
  const select=items.filter(x=>x.rule===rule)
  const r={group,rule,n:select.length,n_with_bridge:select.filter(x=>x.bridge>0).length,n_with_flags:select.filter(x=>x.flag>0).length}
  for(const k of ['bridge_recall','coverage','bridge_precision','precision','recall','F1','false_alarm']){
   r[k]=(k==='bridge_recall'&&group==='all')?null:mean(select.map(x=>x[k]).filter(x=>x!=null))
  }
  r.over_half=select.filter(x=>x.bridge_recall>.5).length
  for(const k of ['bridge_recall','F1']){
   let gain=0,loss=0,tie=0
   for(const a of select){
    const b=items.find(x=>x.id===a.id&&x.rule==='thick')
    if(a[k]===null)continue
    if(a[k]>b[k])gain++;else if(a[k]<b[k])loss++;else tie++
   }
   r[k+'_win']=gain;r[k+'_tie']=tie;r[k+'_loss']=loss
  }
  if(group==='all')for(let k of ['over_half','bridge_recall_win','bridge_recall_loss','bridge_recall_tie'])r[k]=null
  summary.push(r)
 }
}
assert.equal(clear.length,14*methods.length);assert.equal(all.length,30*methods.length)
saveCsv(output+'summary.csv',summary)
for(const r of summary)if(!first&&!["evidence","combined"].includes(r.rule)&&r.group!=="none")console.log(r.group,r.rule,r.n,'bridge',r.bridge_recall?.toFixed(4),'F1',r.F1?.toFixed(4),'precision',r.precision?.toFixed(4),'flags',r.coverage.toFixed(4),'over50',r.over_half,r.bridge_recall_win,r.bridge_recall_tie,r.bridge_recall_loss)
