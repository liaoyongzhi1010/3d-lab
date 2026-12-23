const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||'experiment-preview/story40';const out=process.argv[3]||'experiments/reconstruction-1/results/story40/figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=149, W=left+N*cols.length+18,H=126+N*rows.length+17;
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
 const key=path.join(root,file+'.png')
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




const ids=Array.from({length:12},(_,i)=>'W'+(112+i)),cols=['单图输入','V1 · 30°','V2 · 90°','V3 · 150°','V4 · 210°','V5 · 270°','V6 · 330°']
const names=['球头立柱','靠背长椅','梯子']
const row=(c,k,l,m)=>[l,m,[[c+'/input',-1],...Array.from({length:6},(_,i)=>[c+'/'+k,i])]]
for(const [i,name] of names.entries()){
 const objects=ids.slice(i*4,i*4+4)
 draw('screen-'+i,'无引导六视图    /    '+name+'    ·    种子 42','同一行来自一次联合生成。先排除遮挡，再核对可见部件是否相容。输入不含任何其他视角或深度图。',cols,objects.map(c=>row(c,'A42',c,name)),157)
}

const armnames={A:'A 无引导',B:'B 固定深度',C:'C 轮廓校正',D:'D 自适应',E:'E 组合约束',G:'G 高斯交换',R:'GT 真值'}
const arms=['A','B','C','D','G','E','R']
const pathArm=(k,s)=>k==='R'?'REF':k+s
const has=(c,k)=>fs.existsSync(path.join(root,c,k+'.png'))
const loci=(c)=>c==='W116'?[0,4]:[1,4]
const box=(c,v)=>c==='W116'&&v===0?[37,40,183,155]:v===1?[68,72,194,88]:[30,48,254,168]
for(const c of ids)for(const s of [42,123,2026]){
 if(!has(c,'E'+s)||!has(c,'G'+s))continue
 const focus=['W116','W118'].includes(c)
 const r=arms.map(k=>{
 let q=row(c,pathArm(k,s),armnames[k],k==='R'?'仅供评测':'种子 '+s)
 if(focus)for(let v of loci(c))q[2][v+1].push(box(c,v))
 return q
 })
 draw(c+'-'+s,c+'    /    '+names[Math.floor((+c.slice(1)-112)/4)]+'     ·     完整六视图','横向核对同一物体的可见部件。B、G 使用原始深度，C、D、E 使用单图校正深度，最后一行是对应真值。',cols,
 [row(c,'raw','TGS 深度','校正前'),row(c,'cal','TGS 深度','校正后'),...r],156)
}

function paired(c,s,labels,outFile){
 const [v,w]=loci(c)
 const r=labels.map(k=>{
 const f=c+'/'+pathArm(k,s),q=f+'-border-'
 return [armnames[k],k==='R'?'诊断对照':'种子 '+s,[[c+'/input',-1],[f,v,box(c,v)],[f,w,box(c,w)],[q+'field',10,[58,48,210,132]],[q+'alpha',10],[q+'alpha',11]]]
 })
 draw(outFile,c+'    /    '+(+c.slice(1)-112)+' 柱靠背    ·    对照生成视角与六图重建','红框为同一排立柱。右侧取重建后的两个新角度，白色表示不透明。数横梁下方的黑色开口，并检查位置及宽度。',['单张输入','V'+(v+1),'V5','高斯重建 · 90°','不透明度 · 90°','不透明度 · 270°'],r,197)
}
for(const c of ['W116','W118'])if(has(c,'D42-border-alpha'))paired(c,42,['A','B','C','D','R'],c+'-diagnosis')

for(const c of ids)for (const s of [42,123,2026]){
 if(!has(c,'E'+s+'-border-field'))continue
 const r=arms.map(k=>{let j=pathArm(k,s),q=c+'/'+j+'-border-'
 return [armnames[k],k==='R'?'仅供诊断':'种子 '+s, ['field','alpha'].flatMap(a=>[10,11,12].map(v=>[q+a,v]))]})
 draw(c+'-'+s+'-novel',c+'    /    六图重建后从三个新角度观察    ·    种子 '+s,'同样的六图分割、相机估计和高斯重建设置。左侧为渲染颜色，右侧为不透明度。GT 行为真值六图重建，也可能出错。',
 ['90° / 0°','270° / 0°','105° / 12°','90° / 0°','270° / 0°','105° / 12°'],
 [['直接真值','原始几何', [10,11,12].map(v=>[c+'/novel',v])],...r],149)
 if(['W116','W118'].includes(c))paired(c,s,arms,c+'-'+s+'-focus')
}
for(const c of ['W116','W118']){
 const ab=[['REF','原始真值','不删柱'],['omit5','单个视角','只删 V5'],['mix125','三个指定机位','V1 · V2 · V5'],['odd','三个俯视','V1 · V3 · V5'],['even','三个仰视','V2 · V4 · V6'],['all','全部视角','六图共同缺柱']]
 if(!has(c,'all-border-alpha'))continue
 draw('test-'+c,c+'    /    只改变同一根柱在哪些机位缺失','受控渲染实验。除指定机位的一根中柱外，其他几何、相机及着色保持不变。最后一列为完整六图重建后的新角度。',['V1','V2','V3','V4','V5','V6','新机位 · 90°'],
 ab.map(([k,a,b])=>[a,b,[...Array.from({length:6},(_,i)=>[c+'/'+k,i]),[c+'/'+k+'-border-alpha',10]]]),161)
}
