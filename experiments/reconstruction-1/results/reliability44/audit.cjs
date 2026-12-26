// Read-only analysis of archived chapter 3 data. Node >=18, unzip. No model calls.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const sha=p=>require('node:crypto').createHash('sha256').update(fs.readFileSync(p)).digest('hex')
const json=p=>JSON.parse(fs.readFileSync(p,'utf8'))
const src=process.argv[2]||path.resolve(__dirname,'../02-共享三维引导-六视图对照')
const cur=process.argv[3]||path.resolve(__dirname,'../03-固定深度与去噪交换')
const out=process.argv[4]||__dirname
const mean=a=>a.reduce((u,v)=>u+v,0)/a.length
function csv(file,rows){
  const keys=Object.keys(rows[0])
  fs.writeFileSync(path.join(out,file),[keys.join(','),...rows.map(r=>keys.map(k=>r[k]).join(','))].join('\n')+'\n')
}
const S=320,L=S*S
function npz(archive,name){
  const buf=require('node:child_process').execFileSync('unzip',['-p',archive,name+'.npy'],{maxBuffer:4<<20})
  assert.equal(buf[0],147);assert.equal(buf[6],1)
  const n=10+buf.readUInt16LE(8),h=buf.toString('latin1',10,n)
  assert(h.includes('(6, 320, 320)')&&h.includes('False'))
  const b=h.includes("'|b1'")
  assert(b||h.includes("'<f4'"));assert.equal(buf.length-n,6*L*(b?1:4))
  return new (b?Uint8Array:Float32Array)(buf.buffer.slice(buf.byteOffset+n,buf.byteOffset+buf.length))
}
// R: per-tile 7x7 max, 5x5 mean with zero padding, area resize to the per-view 40² ControlNet grid.
function map40(c){
  let a=c
  for(const [stride,max] of [[1,true],[S,true],[1,false],[S,false]]){
    const z=new Float32Array(L),rad=max?3:2
    for(let p=0;p<L;p++){
      let v=0,k=stride===1?p%S:(p/S)|0
      for(let q=Math.max(-k,-rad);q<=Math.min(S-1-k,rad);q++){
        const b=a[p+q*stride];v=max?Math.max(v,b):v+b
      }
      z[p]=max?v:v/5
    }
    a=z
  }
  const cell=i=>((i/2560)|0)*40+((i%S)>>>3),w=new Float64Array(1600)
  for(let i=0;i<L;i++)w[cell(i)]+=a[i]/64
  return Float32Array.from(a,(_,i)=>w[cell(i)])
}
// Pairwise ranking of TP vs FP confined to TGS foreground. Ties count one half.
function auc(inds,score,target){
  const v=inds.slice().sort((a,b)=>score[a]-score[b])
  let neg=0,pos=0,hits=0
  for(let j=0;j<v.length;){
    const val=score[v[j]];let n=0,p=0
    do{if(target[v[j]])p++;else n++;j++}while(j<v.length&&score[v[j]]===val)
    hits+=p*(neg+n*.5);pos+=p;neg+=n
  }
  assert(pos>0&&neg>0);return hits/(pos*neg)
}
// Candidate scores use only TGS, not the target masks, target RGB or target depth.
function compare40(alpha,c,z,mask,fx){
  const cell=i=>((i/2560)|0)*40+((i%S)>>>3)
  const make=()=>new Float64Array(1600),a=make(),cf=make(),n=make(),sum=make(),sum2=make()
  for(let i=0;i<L;i++){
    const k=cell(i);a[k]+=alpha[i]/64;cf[k]+=c[i]/64
    if(mask[i]){n[k]++;sum[k]+=z[i];sum2[k]+=z[i]*z[i]}
  }
  const decode=t=>Float32Array.from(z,(_,i)=>t[cell(i)])
  const stable=n.map((s,k)=>{
    if(s<2)return 0
    const mu=sum[k]/s,dev=Math.sqrt(Math.max(0,sum2[k]/s-mu*mu))
    return 1/(1+dev/(8*mu/fx))
  })
  return {cover40:decode(n.map(x=>x/64)),alpha40:decode(a),conf40:decode(cf),stable40:decode(stable)}
}
// Two different targets: camera z in object coordinates, or the
// normalized value actually used to make the 8-bit ControlNet map.
function norm(z,m){
  let a=Infinity,b=-Infinity
  for(let i=0;i<L;i++)if(m[i]){a=Math.min(a,z[i]);b=Math.max(b,z[i])}
  assert(a>0&&b>a&&b<5)
  return Float64Array.from(z,(v,i)=>m[i]?Math.round(255*(v-a)/(b-a))/255:0)
}
function depthTest(hit,score,z,zgt,x,g){
  const out={}
  for(const kind of ['z','encoded']){
    const p=kind==='z'?z:norm(z,x),q=kind==='z'?zgt:norm(zgt,g)
    const err=Float64Array.from(p,(v,i)=>Math.abs(v-q[i]))
    const median=hit.map(i=>err[i]).sort((a,b)=>a-b)[Math.floor(hit.length/2)]
    const ok=Uint8Array.from(err,v=>v<=median?1:0)
    out[kind+'_mae']=mean(hit.map(i=>err[i]))
    for(const [name,s] of Object.entries(score))
      out[kind+'_auc_'+name]=auc(hit,s,ok)
  }
  return out
}
const fingerprints=[],pairs=[],views=[],ids=fs.readFileSync(cur+'/tables/cases.csv','utf8').split(/\r?\n/).filter(s=>/^main,[^,]+,\d+,A,/.test(s)).map(s=>s.split(',')[1])
assert.equal(new Set(ids).size,14);assert.equal(ids.length,14)
for(const id of ids){
  const d=src+'/raw/'+id+'/',r=cur+'/raw/'+id+'/',p=src+'/geometry/'+id+'/raw.npz'
  const seed=json(d+'source.json').seed,ref=sha(d+'reference.png'),gt=sha(d+'GT.png')
  const row={id,seed},metrics={}
  for(const arm of ['A','B','R','G','GT']){
    const base=('RG'.includes(arm)?r:d),m=json(base+'measure_'+arm+'.json'),s=json(base+arm+'.json')
    assert.equal(sha(base+arm+'.png'),s.rgb);assert.equal(m.sha,s.rgb);assert.equal(m.gt,gt)
    if(arm!=='GT'){
      assert.equal(s.seed,seed);assert.equal(s.steps,36);assert.equal(s.reference,ref)
      if(arm!=='A'){assert.equal(s.depth,sha(d+'raw.png'));assert.equal(s.scale,.5)}
    }
    metrics[arm]=m
    for(const k of ['met3r','lpips','overlap']){
      row[arm+'_'+k]=m.means[k]
      assert(Math.abs(mean(m.views.map(w=>w[k]))-m.means[k])<1e-6)
    }
  }
  assert.equal(sha(p),json(r+'meta43.json').raw_sha)
  const a=npz(p,'alpha'),c=npz(p,'confidence'),pred=npz(p,'mask'),mask=npz(d+'gt_mask.npz','mask')
  const f=path.join(__dirname,'gt',id+'.npz'),zref=npz(f,'depth'),zp=npz(p,'depth'),cam=json(d+'camera.json')
  assert.deepEqual(npz(f,'mask'),mask)
  fingerprints.push({id,geometry:sha(p),gt_depth:sha(f),gt_mask:sha(d+'gt_mask.npz')})
  const check=json(d+'audit.json').by_arm.raw
  for(let v=0;v<6;v++){
    const tile=z=>z.subarray(v*L,(v+1)*L),g=tile(mask),x=tile(pred),al=tile(a),cf=tile(c),w=map40(cf)
    const z=tile(zp),zgt=tile(zref),sc=compare40(al,cf,z,x,cam.intrinsic[v][0][0])
    const fg=[],hit=[],fp=[],miss=[]
    for(let i=0;i<L;i++){
      assert.equal(x[i],Number(al[i]>.5))
      if(x[i]){fg.push(i);(g[i]?hit:fp).push(i)}
      else if(g[i])miss.push(i)
    }
    const at=(points,s)=>mean(points.map(i=>s[i]))
    const iou=hit.length/(fg.length+miss.length)
    assert(Math.abs(iou-check[v].iou)<1e-7)
    const t={id,view:v+1,iou,precision:hit.length/fg.length,recall:hit.length/(hit.length+miss.length),
      auc_alpha:auc(fg,al,g),auc_conf:auc(fg,cf,g),auc_gate40:auc(fg,w,g),conf_TP:at(hit,cf),conf_FP:at(fp,cf),
      peak_TP:.5+.09*at(hit,w),peak_FP:.5+.09*at(fp,w),mean_conf:at(fg,cf)}
    for(const arm of ['A','B','R','G'])for(const k of ['met3r','lpips'])t[arm+'_'+k]=metrics[arm].views[v][k]
    for(const [name,b] of Object.entries(sc))t['auc_'+name]=auc(fg,b,g)
    Object.assign(t,depthTest(hit,{alpha:al,conf:cf,gate40:w,...sc},z,zgt,x,g))
    views.push(t)
  }
  const own=views.slice(-6)
  for(const k of Object.keys(own[0]).slice(2))if(!(k in row))row[k]=mean(own.map(w=>w[k]))
  pairs.push(row)
}
csv('files.csv',fingerprints);csv('views.csv',views);csv('cases.csv',pairs)
const summary={}
for(const k in pairs[0])if(!['id','seed'].includes(k))summary[k]=mean(pairs.map(x=>x[k]))
const stats=[]
for(const [x,y] of ['AB','AR','AG','BR','BG','RG']){
  const z={from:x,to:y,n:pairs.length}
  for(const k of ['met3r','lpips']){
    const f=r=>r[y+'_'+k]-r[x+'_'+k],d=pairs.map(f)
    z[k+'_delta']=mean(d);z[k+'_relative_pct']=100*mean(d)/summary[x+'_'+k]
    z[k+'_wins']=d.filter(t=>t<0).length
    let state=441
    const rnd=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296}
    const boot=Array.from({length:10000},()=>mean(d.map(()=>d[Math.floor(rnd()*d.length)]))).sort((a,b)=>a-b)
    z[k+'_q025']=boot[249];z[k+'_q975']=boot[9749]
  }
  z.both_wins=pairs.filter(r=>r[y+'_met3r']<r[x+'_met3r']&&r[y+'_lpips']<r[x+'_lpips']).length
  stats.push(z)
}
csv('paired.csv',stats);csv('mean.csv',[summary])
console.log(summary)
console.log(stats.map(z=>Object.values(z).map(v=>typeof v==='number'?+v.toFixed(5):v).join(' ')).join('\n'))
console.log('AUC confidence > alpha by case and by view',...[pairs,views].map(ar=>ar.filter(x=>x.auc_conf>x.auc_alpha).length))
