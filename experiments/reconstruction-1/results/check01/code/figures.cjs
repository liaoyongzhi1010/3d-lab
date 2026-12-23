const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||'cases';const out=process.argv[3]||'图表'
function draw(dest,title,sub,cols,rows,N=212){
 const left=160, W=left+N*cols.length+18,H=126+N*rows.length+17;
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
 buf.push('<circle cx="'+xx+'" cy="'+yy+'" r="10.3" fill="#15324e" stroke="white" stroke-width="1.15"/>')
 t(xx,yy+4.3,label,13.4,1,'white','middle')
 }
 if(box){const [a,b,c,d]=box.map((value,index)=>(value-(index===0?ox%320:index===1?oy%320:0))*(N-4)/dim);rect(x+a,y+b,c,d,'none','#fff',4);rect(x+a,y+b,c,d,'none','#f22c31',2.6)}
 }
 rect(0,0,W,H,'#f6f8fb');t(19,35,title,25,1); t(19,66,sub,16,0,'#465c76')
 cols.forEach((c,j)=>t(left+N*(j+.5),105,c,18,1,'#20405a','middle'))
 rows.forEach(([a,b,items],i)=>{let y=122+i*N;t(16,y+N*.47,a,18,1);t(16,y+N*.47+27,b,15,0,'#486278');items.forEach((v,j)=>pic(v[0],left+j*N,y,v[1],v[2],v[3],v[4]))})
 const defs=Array.from(ds.values()).map(m=>'<image id="'+m.id+'" width="'+m.w+'" height="'+m.h+'" xlink:href="data:image/png;base64,'+m.raw+'"/>').join('')
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,dest+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB, sans-serif"><defs>'+defs+'</defs>'+buf.join('')+'</svg>'})
}




const info = JSON.parse(fs.readFileSync(path.join(__dirname,'annotations.json'),'utf-8'))
fs.mkdirSync(out,{recursive:true})
const cols=['输入原图','V1','V2','V3','V4','V5','V6']
const count=(e,v)=> e.counts[v]||'?'
const lab=e=> e.tag==='排除'?'排除':e.tag==='待核'?'待核对':count(e,e.a)+' 根 / '+count(e,e.b)+' 根'
const row=e=>[e.name,e.ID+' · '+lab(e),[[e.ID+'/input',-1],...Array.from({length:6},(_,i)=>[e.ID+'/views',i,e.box[i+1]])]]
function panel(id,v) {
 const e=info.find(p=>p.ID===id)
 const b=e.box[v]
 let crop
 if(b){
   const n=Math.ceil(Math.max(b[2],b[3])*1.12)
   crop=[0,1].map(i=>Math.max(0,Math.min(320-n,Math.round(b[i]+(b[i+2]-n)/2)))).concat(n)
 }
 return [id+'/views',v-1,b,crop,e.marks[v]?.map((p,i)=>p.concat(i+1))]
}
for (const e of info){
 let labels=cols.map((l,i)=>l+(e.counts[i]?'   ·   '+e.counts[i]+' 根':''))
 draw(e.ID,e.ID+'    '+e.name+'    /    '+e.tag,e.note,labels,[row(e)],263)
 if(Object.keys(e.marks).length>0){
 let views=Object.keys(e.marks).map(Number)
 draw(e.ID+'-zoom',e.name+'    /    '+e.parts+'逐个核对',e.note,views.map(v=>'V'+v+'   ·   '+e.counts[v]+' 根'),[[e.ID,'局部放大',views.map(v=>panel(e.ID,v))]],views.length==2?438:337)
 }
}
function gallery(ids,src,title,caption,n=215){
 draw(src,title,caption,cols,ids.map(id=>row(info.find(i=>i.ID===id))),n)
}
gallery(['X080','N24','X082'],'01-主例','同一个物体，换个角度就少了一根？','每一行是同一次无深度引导的生成。红框标出同一排部件，未标框的视角不作为计数依据。')
gallery(['X106','N18'],'02-补充','球头架与长椅    /    更密集的重复部件','两侧端点都在视野内。可结合局部编号图逐根检查。')
gallery(['X012','X062'],'04-排除','两种容易误判的圆凳','上排两个仰视角都生成了四条腿。下排 V4 两侧的腿都发生重叠，放大后仍能看见后方伸出的脚尖。')
draw('00-局部对照','同排部件的数量能否对上？','方框取自同一组六视图。数字由人工按从左到右的顺序标注，编号只用于计数。',['角度一','角度二'],['X080','N24'].map(id=>{let e=info.find(j=>j.ID===id);return [e.name,'V'+e.a+' ('+count(e,e.a)+')   /   V'+e.b+' ('+count(e,e.b)+')',[panel(id,e.a),panel(id,e.b)]]}),350)
for(let k=0;k<48;k+=6){
 let group=Array.from({length:6},(_,i)=>'N'+String(k+i+1).padStart(2,'0'))
 draw('全览-'+group[0],group[0]+' – '+group[5]+'    /    新增样本全集','每一行来自单独一次生成，包含未见明显矛盾及可能受遮挡影响的样本。',cols,group.map(id=>[id,'seed '+JSON.parse(fs.readFileSync(path.join(root,id,'record.json'))).seed,[[id+'/input',-1],...[0,1,2,3,4,5].map(i=>[id+'/views',i])]]),192)
}
