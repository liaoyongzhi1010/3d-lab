const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||(fs.existsSync('../chapter47/raw')?'../chapter47/raw':'../07-第三章实验总览与补充验证/raw');const out=process.argv[3]||'figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=137, W=left+N*cols.length+18,H=126+N*rows.length+17;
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





const box=JSON.parse(fs.readFileSync('regions.json'))
// Added only for visual inspection after generation. Never used in localization.py.
box.X211={1:[43,99,218,113]}
box.X216[5]=[119,95,94,83]
box.X217={2:[50,111,241,95]}
box.X162={5:[91,156,135,94]}
box.H02={3:[130,56,122,95]}
box.H04={4:[67,51,117,123]}
const all=JSON.parse(fs.readFileSync('samples.json'))
fs.mkdirSync(out,{recursive:true})
function resolve(p){return path.join(/\/(L|M|Z)$/.test(p)?'raw':root,p+'.png')}
function ready(i){return fs.existsSync('raw/'+i+'/M.png')}
const focus=[['X082',2],['X082',5],['N10',1],['N10',5]]
function show(dest,ids,label,sub,z=false){
 const cols=['输入原图','无引导 A','固定 0.75 F','等均值 M','局部调节 L','真实值 GT']
 draw(dest,label,sub,cols,ids.map(([i,v])=>[all.names[i],i+' · V'+v,[[i+'/input',-1],...['A','F','M','L','GT'].map(a=>[i+'/'+a,v-1,box[i]?.[v],z?(i==='N10'?[32,0,268]:[27,0,258]):null])]]),z?225:203)
}
show('focus',focus,'椅背立柱和灯头  /  相同输入、视角和种子','红框内逐个核对立柱和灯头。M 与 L 在每一视角和阶段的平均控制强度相同。输入图保留原始视野。',true)
const more=[['N18',5],['X080',5],['X214',2],['H05',5]]
if(more.every(([i])=>ready(i)))show('more',more,'重复结构、后腿与手臂  /  其他观察案例','同一行比较相同相机下的结构，还需结合其他视角判断遮挡。红框是核查位置。')
const methods=[['raw','TGS 深度'],['A','无引导'],['F','固定 0.75'],['M','等均值'],['L','局部调节'],['GT','真实值']]
for(const i of (all.dev+' '+all.scans+' '+all.synth).split(' ')){
 if(!ready(i)) continue
 const n=JSON.parse(fs.readFileSync('raw/'+i+'/M.json')).seed
 draw(i,all.names[i]+'    /    '+i+'  ·  六视角对照','种子 '+n+'。三个引导组使用同一份 TGS 深度。红框标记预先选定的核查区域，深蓝色为深度背景。',['输入图','V1','V2','V3','V4','V5','V6'],methods.map(([a,b])=>[b,a,[[i+'/input',-1],...[1,2,3,4,5,6].map(v=>[i+'/'+a,v-1,box[i]?.[v]])]]),186)
}

if(ready('H04'))show('extra',[['X211',1],['X216',5],['X217',2],['X162',5],['H02',3],['H04',4]],'补充组  /  飞机、剪刀、夹具、恐龙、小狗与机器人','事后标注结构核查区。注意剪刀指孔、恐龙的断脚和小狗耳朵。红框内保留未解决的问题。')
