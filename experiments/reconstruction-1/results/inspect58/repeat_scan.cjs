// Diagnostic only. Changing these scan lines never alters the generated RGB.
const {load,scan}=require('./scan.cjs'),fs=require('fs')
const out=['id,seed,arm,view,y,cutoff,min_width,runs,centers,intervals']
for (const i of ['X082','N24'])for (const n of [42,123,2026])for (const a of (n===42?['A','F','E','K','GT']:['A','F','E','K'])){
 const folder=n!==42?(a==='K'?'repeatK/':'extra/')+i+'-'+n:a==='E'?'data/'+i:a==='K'?'confirm/'+i:process.argv[2]+'/'+i
 const f=load(folder+'/'+a+'.png'), chair=i==='X082',cut=chair?90:10
 let info=[i,n,a]
 for(const v of [2,5]){
    const y=chair?(v===2?130:140):120
    let counts=[]
    for(const k of [y-4,y,y+4]){
       const segs=scan(f,v,k,cut,chair).filter(([x,z])=>z-x>=4)
       counts.push(segs.length)
       out.push([i,n,a,v,k,cut,5,segs.length,segs.map(([x,z])=>Math.round((x+z)/2)).join(' '),segs.map(z=>z.join('-')).join(' ')].join(','))
    }
    info.push(counts.join('/'))
 }
 console.log(...info)
}
fs.writeFileSync('repeat_scan.csv',out.join('\n')+'\n')
