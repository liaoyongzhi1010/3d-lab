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

const old=fs.existsSync('../final42/raw')?'../final42/raw':'../02-共享三维引导-六视图对照/raw'
const review=JSON.parse(fs.readFileSync(path.join(old,'../review.json')))
function resolve(file){
 const here=path.join(root,file+'.png')
 return fs.existsSync(here)?here:path.join(old,file+'.png')
}
const names={A:'无引导',B:'固定深度',N:'旧自适应',C:'旧完整',D:'固定＋旧交换',R:'新版无交换',G:'新版含交换',GT:'真值',raw:'原始深度'}
const list=['T10','T10s2718',...Object.keys(review),'H05s123','H05s2026','H14s123','H14s2026']
const angles=[1,2,3,4,5,6]
for(let id of list){
 const k=id.split('s')[0],isSeat=k==='T10',s=id.includes('s')?id.split('s')[1]:k==='X214'?2026:42
 if(!fs.existsSync(path.join(root,id,'G.png')))continue
 const arm=(isSeat?['raw','A','B','C','R','G','GT']:['raw','A','B','C','D','R','G','GT']).filter(m=>fs.existsSync(resolve(id+'/'+m)))
 const name=isSeat?'三脚凳':review[k][0]
 const sub=isSeat?'先看 V2、V4 可分辨的支撑，再核对腿尖和朝向。两张图都画成四条腿属于共同偏差。':id.includes('s')?'重复实验沿用同一份几何输入。比较有无交换时新增的错误和保留下来的细节。':review[k][2]+'  逐行查看同一机位，框只标出观察位置。'
 draw(id,name+'    /    '+k+'    ·    种子 '+s,sub,['输入图像',...angles.map(v=>'V'+v)],arm.map(m=>[names[m],m+'    /    '+s,[[id+'/input',-1],...angles.map(v=>[id+'/'+m,v-1,m==='raw'?null:box[k]?.[v]])]]),170)
}
const eg=[['T10',2,4],['H05',1,5],['X214',1,2],['H14',2,5]]
if(eg.every(([i])=>fs.existsSync(resolve(i+'/R')))) draw('gallery','局部复核    /    哪些改变来自共享深度？','第一列为原图。两张无引导视图用来找冲突，后四列对照第二个方向。连接恢复不等于全部细节正确。',['原图','无引导 ①','无引导 ②','固定 ②','新版无交换 ②','新版含交换 ②','真值 ②'],
eg.map(([id,a,b])=>[(id==='T10'?'三脚凳':review[id][0]),id+'    V'+a+' / V'+b,[[id+'/input',-1],...[['A',a],['A',b],['B',b],['R',b],['G',b],['GT',b]].map(([m,v])=>[id+'/'+(fs.existsSync(resolve(id+'/'+m))?m:'missing'),v-1,box[id][v]])]]),192)
draw('stool-seeds','同一张三脚凳    /    两次采样','V2、V4 都可辨四条蓝腿，固定引导和新版均恢复到三条。腿尖偏色和形状差异仍在。',['无引导 · V2','无引导 · V4','固定 · V2','固定 · V4','新版 · V2','新版 · V4','真值 · V4'],
['T10','T10s2718'].map((i,j)=>['三脚凳',j?'种子 2718':'种子 42',[['A',2],['A',4],['B',2],['B',4],['G',2],['G',4],['GT',4]].map(([m,v])=>[i+'/'+m,v-1,box.T10[v],[30,31,260]])]),179)
