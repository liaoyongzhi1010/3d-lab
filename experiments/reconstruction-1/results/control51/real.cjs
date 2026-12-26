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






const ids=JSON.parse(fs.readFileSync('selected.json'))
function resolve(p){
 const [i,a]=p.split('/')
 if(root=='real')return path.join(root,p+'.png')
 return path.join(root,i.startsWith('g')?'real38':'real37','raw',i,(a=='A'?'A'+ids[i][1]:a)+'.png')
}
const cols=['输入图','V1','V2','V3','V4','V5','V6']
function row(i,a,b,k){
 const boxes=ids[i][3]
 return [a,b,[[i+'/input',-1],...[1,2,3,4,5,6].map(v=>[i+'/'+k,v-1,boxes[v]])]]
}
for(const g of [false,true]){
 const cases=Object.keys(ids).filter(i=>i.startsWith('g')==g)
 draw(g?'scanA':'photoA',g?'扫描模型渲染  /  无引导六视图':'实拍物体  /  无引导六视图',g?'GSO · 各物体均为种子 42。红框为核查区，需排除遮挡和多物体的实际间隔。':'YCB · 注意锅铲分叉和飞机悬空零件。孔板待核，三叶桨用于区分生成错误与跨视图冲突。',cols,cases.map(i=>row(i,ids[i][0],'种子 '+ids[i][1],'A')),174)
 if(root!='real')continue
 for(const i of cases){
 const [title,seed,msg]=ids[i]
 if(!fs.existsSync('real/'+i+'/D.png'))continue
 draw(i,title+'  /  '+(g?'GSO 扫描渲染':'YCB 实拍，无目标视角 GT')+'  ·  种子 '+seed,msg,cols,[['raw','TGS 深度'],['A','无引导'],['F','固定 0.75'],['D','纯分歧'],...(g?[['GT','真实值']]:[])].map(([k,name])=>row(i,name,k,k)),180)
 }
}

if(root=='real'){
 for (const [dest,cases,title] of [
   ['photos',[['spatula',3],['spatula',6],['plane',2],['plane',5],['peg',5],['rotor',4]],'实拍  /  分叉、悬空和叶片数量'],
   ['scans',[['g06',1],['g06',3],['g07',3],['g07',6],['g09',2],['g05',3]],'扫描模型  /  物体连接和局部形状']]){
  const gt=dest=='scans'
  const arms=['raw','A','F','D',...(gt?['GT']:[])]
  if(!cases.every(([i])=>fs.existsSync('real/'+i+'/D.png')))continue
  draw(dest,title,'红框为无引导时选定的核查部位。'+(gt?'最后一列是同一目标视角的渲染图。':'实拍输入没有对应目标相机真值。'),['输入图','TGS 深度','无引导 A','固定 0.75','纯分歧 D',...(gt?['真实值 GT']:[])],cases.map(([i,v])=>[ids[i][0],i+' · V'+v,[[i+'/input',-1],...arms.map(k=>[i+'/'+k,v-1,ids[i][3][v]])]]),157)
 }
}
