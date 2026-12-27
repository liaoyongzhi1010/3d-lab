const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||'raw';const out=process.argv[3]||'figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=155, W=left+N*cols.length+18,H=126+N*rows.length+17;
 let buf=[],ds=new Map()
 const rect=(x,y,w,h,b,stroke='none',s=0)=>buf.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+b+'" stroke="'+stroke+'" stroke-width="'+s+'"/>')
 const t=(x,y,msg,sz=19,bold=0,col='#18304b',anchor='start')=>buf.push('<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+sz+'" font-weight="'+(bold?700:400)+'" fill="'+col+'">'+msg+'</text>')
 const pic=(file,x,y,v=-1,box,crop,points)=>{
 if(v===-2){
 const data=fs.readFileSync(path.join(root,file+'.jpg')).toString('base64')
 rect(x,y,N-4,N-4,'#eef2f5')
 buf.push('<image x="'+x+'" y="'+y+'" width="'+(N-4)+'" height="'+(N-4)+'" preserveAspectRatio="xMidYMid meet" xlink:href="data:image/jpeg;base64,'+data+'"/>')
 return
 }
 const key=resolve(file)
 if(!ds.has(key))ds.set(key,{id:'im'+ds.size,raw:fs.readFileSync(key).toString('base64'),w:v>=20?1920:v>=10?960:640,h:v<0?640:v>=10?320:960})
 const id=ds.get(key).id
 let dim=v<0?640:320,ox=v<0?0:(v%2)*320,oy=v<0?0:Math.floor(v/2)*320
 if(v>=10){ox=(v-10)*320;oy=0}
 if(v>=20){ox=(v-20)*320;oy=0}
 if(crop){ox+=crop[0];oy+=crop[1];dim=crop[2]}
 rect(x,y,N-4,N-4,v<0?'#808080':'#192d40')
 buf.push('<svg x="'+x+'" y="'+y+'" width="'+(N-4)+'" height="'+(N-4)+'" viewBox="'+[ox,oy,dim,dim].join(' ')+'"><use xlink:href="#'+id+'"/></svg>')
 if(points) for (const [px,py,label] of points){
 const xx=x+(px-ox%320)*(N-4)/dim,yy=y+(py-oy%320)*(N-4)/dim
 buf.push('<circle cx="'+xx+'" cy="'+yy+'" r="8.3" fill="#15324e" stroke="white" stroke-width="1.15"/>')
 t(xx,yy+4.3,label,12.5,1,'white','middle')
 }
 if(box){const [a,b,c,d]=box.map((value,index)=>(value-(index===0?ox%320:index===1?oy%320:0))*(N-4)/dim);rect(x+a,y+b,c,d,'none','#fff',4);rect(x+a,y+b,c,d,'none','#f22c31',2.6)}
 }
 rect(0,0,W,H,'#f6f8fb');t(19,35,title,25,1); t(19,66,sub,16,0,'#465c76')
 cols.forEach((c,j)=>t(left+N*(j+.5),105,c,18,1,'#20405a','middle'))
 rows.forEach(([a,b,items],i)=>{let y=122+i*N;t(16,y+N*.47,a,18,1);t(16,y+N*.47+27,b,15,0,'#486278');items.forEach((v,j)=>pic(v[0],left+j*N,y,v[1],v[2],v[3],v[4]))})
 const defs=Array.from(ds.values()).map(m=>'<image id="'+m.id+'" width="'+m.w+'" height="'+m.h+'" xlink:href="data:image/png;base64,'+m.raw+'"/>').join('')
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,dest+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB, sans-serif"><defs>'+defs+'</defs>'+buf.join('')+'</svg>'})
}





const hand={1:[170,43,98,146],2:[146,40,114,177],4:[60,40,85,168],5:[60,40,88,168]}
const reach={1:[177,75,94,96],2:[175,78,109,90],4:[31,79,114,88],5:[45,74,105,95]}
const box={H05:hand,H13:hand,H14:reach,H15:hand,
H01:{1:[158,19,114,155],2:[65,13,115,175]},
H19:{2:[100,73,132,94],3:[96,57,133,109],5:[94,68,132,108]},
X214:{1:[100,104,97,153],2:[67,104,91,162],5:[163,99,100,155]},
X082:{2:[54,76,216,100],5:[39,52,234,148]},
X080:{1:[45,42,173,140],5:[42,59,213,146]},
X106:{1:[49,45,225,107],5:[53,45,225,115]},
N18:{1:[39,42,203,134],5:[37,38,214,154]},
N24:{1:[78,39,159,140],2:[79,54,167,134],4:[80,44,164,142],5:[75,49,174,132]}}

for(const id of ['T10','T10s2718'])box[id]={2:[58,84,207,178],4:[58,82,207,178],6:[54,89,207,173]}


box.N10={1:[45,48,213,91],2:[67,40,187,105],4:[62,48,180,94],5:[60,57,200,97]}
box.X216={1:[130,130,143,91],2:[86,75,105,77],3:[46,145,131,62],5:[143,53,62,90]}
const config=JSON.parse(fs.readFileSync("generation/samples.json"))
const name=i=>config.names[i.split('s')[0]]
const ids=['dev','scans','synth','repeat'].flatMap(k=>config[k].split(' '))
function resolve(file){return path.join(/\/[DR]$/.test(file)?'rankgen':root,file+'.png')}
const pick=(i,m,v)=>[i+'/'+m,v-1,box[i.split('s')[0]]?.[v]]
const direct=fs.existsSync('rankgen/H05/D.png')
const items=[['H05',1],['H05',5],['X082',2],['X082',5]]
function compare(list,dest){
 draw(dest,'空间分数对照    /    同一深度与随机种子','比较同一相机中的部件。F 全程固定，P 与 R 分时控制。'+(direct?'D 只根据排名均值调节空间强度，全程不变。':'')+'',['输入原图','无引导 A','固定 F','原分数 P','排名分时 R',...(direct?['直接调节 D']:[]),'GT'],list.map(([i,v])=>[name(i),i+'  /  V'+v,[[i+'/input',-1],...['A','F','P','R',...(direct?['D']:[]),'GT'].map(m=>pick(i,m,v))]]),201)
}
compare(items,'compare')
if(!process.env.PREVIEW){
 compare([['N10',5],['N24',5],['X216',1]],'fine')
 for(let i of ids.filter(i=>!config.repeat.split(' ').includes(i))){
  const labels={raw:'TGS 深度',A:'无引导 A',F:'固定 F',T:'纯分时 T',P:'原分数 P',R:'排名分时 R',...(fs.existsSync('rankgen/'+i+'/D.png')?{D:'直接调节 D'}:{}),GT:'GT 真值'}
  draw('gen-'+i,name(i)+'    /    '+i+'     ·     随机种子 '+require('./rankgen/'+i+'/R.json').seed,'同一列为同一目标相机。先在每一行内核查可共见部件，再沿列比较不同引导。红框只用于定位。',['输入原图','V1','V2','V3','V4','V5','V6'],Object.keys(labels).map(m=>[labels[m],'',[[i+'/input',-1],...[1,2,3,4,5,6].map(v=>m==='raw'?[i+'/raw',v-1]:pick(i,m,v))]]),165)
 }
}

if(direct) {
 const win=[['H05',5],['X214',2],['X206',1],['H14',5],['N12',5]]
 draw('wins','同时超过两条基线的五件物体    /    26 件中选出','入选条件是六视图平均 MEt3R 和 LPIPS 都低于 A 与 F。每件展示一个相机，红框仅沿用已有观察位置，不代表部件已修复。',['输入','无引导 A','固定 F','直接调节 D','GT'],win.map(([i,v])=>[name(i),i+'  /  V'+v,[[i+'/input',-1],...['A','F','D','GT'].map(m=>pick(i,m,v))]]),186)
}
