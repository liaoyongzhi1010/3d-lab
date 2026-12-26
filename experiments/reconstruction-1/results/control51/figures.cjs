const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||'../chapter47/raw';const out=process.argv[3]||'figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=138, W=left+N*cols.length+18,H=126+N*rows.length+17;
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






const prev=process.argv[4]||'../control50/raw'
const box=JSON.parse(fs.readFileSync("regions.json"))
const all=JSON.parse(fs.readFileSync("samples.json"))
fs.mkdirSync(out,{recursive:true})
function resolve(p){
 const [i,a]=p.split('/')
 return path.join(['D','U'].includes(a)?'raw':a=='L'?prev:root,p+'.png')
}
const focus=[['X082',2],['X082',5],['N10',1],['N10',5]]
function subset(name,ids,title,zoom=false){
 if(!ids.every(([i])=>fs.existsSync('raw/'+i+'/D.png')))return
 draw(name,title,'F 为固定强度 0.75，L 使用分歧和 TGS 置信度，D 只使用扩散分歧。各行视角和种子相同，红框标注核查区域。',['输入图','无引导 A','固定深度 F','联合调节 L','纯分歧 D','真实值 GT'],ids.map(([i,v])=>[all.names[i],i+' · V'+v,[[i+'/input',-1],...['A','F','L','D','GT'].map(k=>[i+'/'+k,v-1,box[i]?.[v],zoom?(i==='N10'?[32,0,268]:[27,0,258]):null])]]),zoom?220:200)
}
subset('first',focus,'移除几何置信度以后，立柱和灯头能否分开？',true)
subset('more',[['N18',5],['X080',5],['X214',2],['H05',5]],'七柱长椅、四柱椅背、玩具马和举手玩偶')
for(let i of (all.dev+' '+all.scans+' '+all.synth).split(' ')){
 if(!fs.existsSync('raw/'+i+'/D.png'))continue
 const methods=[['raw','TGS 深度'],['A','无引导'],['F','固定 0.75'],['L','联合调节'],...(fs.existsSync('raw/'+i+'/U.png')?[['U','等均值']]:[]),['D','纯分歧'],['GT','真实值']]
 const n=JSON.parse(fs.readFileSync('raw/'+i+'/D.json')).seed
 draw(i,i+'   '+all.names[i]+'  /  六视图对照','种子 '+n+'。各引导组使用相同的六张 TGS 深度。红框只作核查，深蓝色为深度背景。',['输入图','V1','V2','V3','V4','V5','V6'],methods.map(([a,b])=>[b,a,[[i+'/input',-1],...[1,2,3,4,5,6].map(v=>[i+'/'+a,v-1,box[i]?.[v]])]]),182)
}

const tests=[['N24',1],['N24',5],['N10',5],['X082',5]]
const shape=fs.readFileSync('silhouettes.csv','utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split(','))
draw('detail','局部放大  /  消掉了哪些错误，又保留了哪些？','每行左侧为红框内与 GT 前景掩码不符的像素数，按固定引导 → 纯分歧排列。像素误差下降不等于部件恢复。',['输入图','TGS 深度','无引导 A','固定 F','纯分歧 D','真实值 GT'],tests.map(([i,v])=>{
 const q=shape.find(x=>x[0]===i&&+x[1]===v&&x[2]==='box')
 const [x,y,w,h]=box[i][v],dim=Math.max(w,h)+22
 const fit=t=>Math.max(0,Math.min(320-dim,Math.round(t)))
 const crop=[fit(x+w/2-dim/2),fit(y+h/2-dim/2),dim]
 return [i+' · V'+v,q[4]+' → '+q[5],[[i+'/input',-1],...['raw','A','F','D','GT'].map(k=>[i+'/'+k,v-1,box[i][v],crop])]]
}),211)
