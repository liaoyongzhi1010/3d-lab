const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||'../chapter47/raw';const out=process.argv[3]||'figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=132, W=left+N*cols.length+18,H=126+N*rows.length+17;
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


box.N10={1:[40,43,228,128],2:[67,40,187,105],4:[62,48,180,94],5:[49,54,242,108]}
box.X216={1:[130,130,143,91],2:[86,75,105,77],3:[46,145,131,62],5:[143,53,62,90]}

fs.mkdirSync(out,{recursive:true})
function resolve(file){return path.join(/\/(O|R|U|G)(_d)?$/.test(file)?'outputs':root,file+'.png')}
let ids=[['X082','六柱椅背',2],['X082','六柱椅背',5],['N10','五灯支架',1],['N10','五灯支架',5]]
function panel(name,rows,N=226) {
draw(name,'三维高斯校正  /  部件核对','每行相机和随机种子相同。红框标记需核查的区域，椅背看立柱数量，灯头看相邻间隙。',['输入图','无引导 A','固定深度 F','高斯校正 O','真实值 GT'],rows.map(([i,n,v])=>[n,i+' · V'+v,[[i+'/input',-1],...['A','F','O','GT'].map(a=>[i+'/'+a,v-1,box[i]?.[v]])]]),N)}
panel('first',ids)
if(fs.existsSync('outputs/H05/O.png'))panel('more',[['N18','七柱长椅',5],['X080','四柱椅背',5],['X214','玩具马',2],['H05','举手玩偶',5]],204)

if(fs.existsSync('outputs/N10/R.png')) {
draw('focus','不透明度校正后，椅背和灯头恢复了吗？','V2 与 V5 观察同一排立柱，V1 与 V5 检查灯头间隙。红框位置在各方法间保持一致，GT 只用于比较。',['输入图','无引导 A','固定深度 F','直接衰减 O','轮廓约束 R','真实值 GT'],ids.map(([i,n,v])=>[n,i+' · V'+v,[[i+'/input',-1],...['A','F','O','R','GT'].map(a=>[i+'/'+a,v-1,box[i][v]])]]),209)
draw('zoom','同机位放大  /  逐个核对部件','左侧两列是三维高斯投影的深度，右侧四列是生成图与真值。深蓝为深度背景。',['原始深度','R 校正深度','无引导 A','固定深度 F','轮廓约束 R','真实值 GT'],ids.map(([i,n,v])=>[n,i+' · V'+v,['raw','R_d','A','F','R','GT'].map(a=>[i+'/'+a,v-1,box[i][v],i==='N10'?[38,0,258]:[30,16,255]])]),224)
}

if(fs.existsSync('outputs/X082/G.png'))draw('control','ControlNet 局部控制能修复结构吗？','相同的 TGS 原始深度。U 和 G 对每个视角的高分辨率残差使用相同的平均强度，G 按跨视图冲突定位降权。',['输入图','无引导 A','固定深度 F','均匀减弱 U','局部减弱 G','真实值 GT'],ids.map(([i,n,v])=>[n,i+' · V'+v,[[i+'/input',-1],...['A','F','U','G','GT'].map(a=>[i+'/'+a,v-1,box[i][v]])]]),214)
const all=JSON.parse(fs.readFileSync(path.join(root,'../samples.json'),'utf8'))
let keys=(all.dev+' '+all.scans+' '+all.synth).split(' ')
for(const i of ['X082','N10','N18','H05','X080','X214']){
if(!fs.existsSync('outputs/'+i+'/R.png')) continue
let methods=[['raw','TGS 深度'],['O_d','衰减后深度'],['R_d','轮廓约束深度'],['A','无引导'],['F','固定深度'],['O','直接衰减'],['R','轮廓约束'],...(fs.existsSync('outputs/'+i+'/U.png')?[['U','均匀减弱'],['G','局部减弱']]:[]),['GT','真实值']]
draw(i,all.names[i]+'  /  '+i+'    ·    六视角核查','左一列是输入图。红框标记同一视角下的观察位置，深蓝为深度背景。种子 '+JSON.parse(fs.readFileSync(path.join(root,i,'F.json'))).seed+'。',['输入','V1','V2','V3','V4','V5','V6'],methods.map(([a,name])=>[name,a,[[i+'/input',-1],...[1,2,3,4,5,6].map(v=>[i+'/'+a,v-1,box[i]?.[v]])]]),186)}
fs.writeFileSync('regions.json',JSON.stringify(Object.fromEntries(keys.filter(k=>box[k]).map(k=>[k,box[k]])),null,2)+'\n')
