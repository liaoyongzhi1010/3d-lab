// Quantitative graphics from unedited float depth buffers. Requires Node.js 25, unzip and rsvg-convert.
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),assert=require('assert'),crypto=require('crypto')
function u32(n){const out=Buffer.alloc(4);out.writeUInt32BE(n);return out}
function chunk(k,a){const d=Buffer.concat([Buffer.from(k),a]);return Buffer.concat([u32(a.length),d,u32(zlib.crc32(d))])}

let b=[]
const rect=(x,y,w,h,fill,stroke='none',sw=0)=>b.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>')
const text=(x,y,s,sz=18,bold=0,col='#163248',a='start')=>b.push('<text x="'+x+'" y="'+y+'" font-size="'+sz+'" fill="'+col+'" text-anchor="'+a+'" font-weight="'+(bold?700:400)+'">'+s+'</text>')
function img(png,x,y,w){b.push('<image x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" xlink:href="data:image/png;base64,'+png+'"/>')}
function save(name,W,H){
 const xml='<svg width="'+W+'" height="'+H+'" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" font-family="Hiragino Sans GB, sans-serif"><rect width="100%" height="100%" fill="#f5f8fb"/>'+b.join('')+'</svg>'
 fs.writeFileSync('paper/'+name+'.svg',xml);cp.execFileSync('rsvg-convert',['--unlimited','-o','figures/'+name+'.png'],{input:xml});b=[]
}




function rows(file){
 const [head,...rest]=fs.readFileSync(file+'.csv','utf8').trim().split('\n')
 return rest.map(line=>Object.fromEntries(head.split(',').map((k,j)=>[k,line.split(',')[j]])))
}
let data=rows('delta'),stats=rows('paired').find(r=>r.group==='all'&&r.before==='F'&&r.after==='K')
const W=1224,H=1048,col='#087e72',neg='#b34725',neutral='#637080'
text(25,40,'跨视角复核相对固定引导的逐物体变化',26,1)
text(25,73,'差值为 K 减 F。两项指标均越低越好。每行是一件物体，按一致性变化排序，两个横轴的尺度不同。',17)
text(28,132,'样本',17,1)
data.sort((a,b)=>a.met3r_KF-b.met3r_KF)
for(const [j,r] of data.entries()){
 let y=168+j*32
 rect(13,y-21,W-26,31,j%2?'#edf2f6':'white')
 text(25,y,r.id,16,1);text(88,y,r.object,15)
}
for(const [k,label,c,scale] of [['met3r','MEt3R',411,.10],['lpips','LPIPS',905,.018]]){
 const win=+stats[k+'_win'],tie=+stats[k+'_tie']
 text(c,113,label+'      改善 '+win+'   持平 '+tie+'   变差 '+(26-win-tie),17,1,'#153b59','middle')
 for(let x of [-1,0,1]){
  const t=c+182*x
  rect(t,147,x?1:1.4,831,x?'#d5dfe6':'#8d9dac')
  text(t,139,x?(x>0?'+':'')+x*scale:'0',14,0,neutral,'middle')
 }
 for(const [j,r] of data.entries()){
   const d=+r[k+'_KF'],y=162+j*32,p=c+182*d/scale,co=d<0?col:d>0?neg:neutral
   rect(Math.min(p,c),y-1.9,Math.abs(p-c),3.8,co)
   b.push('<circle cx="'+p+'" cy="'+y+'" r="4.6" fill="'+co+'"/>')
   text(c+274,y+6,(d>0?'+':'')+d.toFixed(5),15,1,co,'end')
 }
}
text(26,1018,'26 件中有 '+stats.both+' 件两项同时改善。方向相反的物体也全部列出。原始值及配对区间见 delta.csv 和 paired.csv。',17)
save('effects',W,H)
