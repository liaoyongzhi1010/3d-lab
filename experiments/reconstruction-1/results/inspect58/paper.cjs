const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||'raw';const out=process.argv[3]||'figures'
function draw(dest,title,sub,cols,rows,N=212){
 const clean=dest.startsWith("plate-"),top=clean?56:122
 const left=clean?96:139, W=left+N*cols.length+18,H=top+4+N*rows.length+17;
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
 rect(0,0,W,H,clean?'white':'#f6f8fb');if(!clean){t(19,35,title,25,1); t(19,66,sub,16,0,'#465c76')}
 cols.forEach((c,j)=>t(left+N*(j+.5),top-17,c,clean?23:18,1,'#20405a','middle'))
 rows.forEach(([a,b,items],i)=>{let y=top+i*N;t(16,y+N*.47,a,18,1);t(16,y+N*.47+27,b,15,0,'#486278');items.forEach((v,j)=>pic(v[0],left+j*N,y,v[1],v[2],v[3],v[4]))})
 const defs=Array.from(ds.values()).map(m=>'<image id="'+m.id+'" width="'+m.w+'" height="'+m.h+'" xlink:href="data:image/png;base64,'+m.raw+'"/>').join('')
 const svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB, sans-serif"><defs>'+defs+'</defs>'+buf.join('')+'</svg>'
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,dest+'.png')],{input:svg})
 if(clean||['chair','comb','lamp','multiseed','focus','robust'].includes(dest)){
    fs.mkdirSync('paper',{recursive:true})
    fs.writeFileSync('paper/'+dest+'.svg',svg)
    cp.execFileSync('rsvg-convert',['--unlimited','-z','2','-o',path.join('paper',dest+'@2x.png')],{input:svg})
 }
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


box.X210={3:[126,151,64,58],6:[132,153,57,57]}
box.N10={1:[45,41,213,132],2:[54,37,195,127],4:[55,42,194,116],5:[54,46,222,122]}
box.X216={1:[130,130,143,91],2:[86,75,105,77],3:[46,145,131,62],5:[143,53,62,90]}
const config=JSON.parse(fs.readFileSync("samples.json"))
const name=i=>config.names[i.split('s')[0]]
const ids=['dev','scans','synth','repeat'].flatMap(k=>config[k].split(' '))
const prev=fs.existsSync('../inspect57/rankgen')?'../inspect57/rankgen':'../17-几何可靠性与第三章定稿资料/rankgen'
function resolve(file){if(!file.includes('-')&&file.endsWith('/K'))return path.join('confirm',file+'.png');if(file.includes('-')&&file.endsWith('/K'))return path.join('repeatK',file+'.png');if(file.includes('-')||file.endsWith('/J'))return path.join('extra',file+'.png');return path.join(file.endsWith('/D')?prev:/\/[EJ]$/.test(file)?'data':root,file+'.png')}
const pick=(i,m,v)=>[i+'/'+m,v-1,box[i.split('s')[0]]?.[v]]

const focus=[
['X082',2,[35,22,256],[77,87,185,71],'椅背立柱'],
['X082',5,[34,10,252],[48,72,221,108],'椅背立柱'],
['N10',5,[30,0,260],[54,46,222,122],'灯头间隙'],
['N24',2,[66,22,193],[88,61,144,74],'齿顶连接'],
['N24',5,[62,13,196],[80,56,164,70],'齿顶连接']]
const titles={K:'跨视角复核 K',A:'无引导 A',F:'固定深度 F',D:'上一版 D',E:'空隙抑制 E',GT:'真值 GT',raw:'TGS 深度'}
function panel(tag,head,desc,list,arms,sz){
 draw(tag,head,desc,['单张输入',...arms.map(a=>titles[a])],list.map(([i,v,c,b,what])=>[what,i+'   /   V'+v,[[i+'/input',-1],...arms.map(a=>[i+'/'+a,v-1,b,c])]]),sz)
}
if(process.env.K)panel('focus','同一深度先验下的三处结构冲突','红框内比较立柱数、灯头间隙和齿顶横杆。每行给出同一视角，所有生成列共用种子 42。',focus,['A','F','E','K','GT'],196)
panel('first','固定深度与局部抑制   /   部件能否分开？','每行保持相机和裁剪范围一致。红框标出同一位置。椅背比较 V2 与 V5 的柱数，工具检查顶部有无多余横杆。',focus,['A','F','E','GT'],219)

const {scan,load}=require('./scan.cjs')
function counted(i,v,a,rect,crop){
 const chair=i==='X082',f=load(resolve(i+'/'+a)),y=chair?(v===2?130:140):120
 const spans=scan(f,v,y,chair?90:10,chair)
 const pts=spans.filter(([u,w])=>w-u>=4).map(([u,w],j)=>[(u+w)/2,y,j+1])
 return [i+'/'+a,v-1,rect,crop,pts]
}
const row4=['A','F','E','GT']
draw('chair','椅背立柱    /    同一排立柱，两个观察方向','从左到右编号，包含两侧边柱。每列的 V2 和 V5 来自同一次六视图生成。红框标记对照范围。',['输入原图','无引导 A','固定引导 F','局部抑制 E','真值 GT'],[2,5].map((v,j)=>['V'+v,j?'背侧':'正侧',[['X082/input',-1],...row4.map(a=>counted('X082',v,a,j?[50,76,216,110]:[78,82,177,75],[39,23,239]))]]),264)
draw('comb','五齿工具    /    检查齿顶是否被横杆连在一起','红框只标记齿顶，序号标在各齿中部。检查各列的两个视角能否保持同样的齿数和开口。',['输入原图','无引导 A','固定引导 F','局部抑制 E','真值 GT'],[2,5].map((v,j)=>['V'+v,j?'背侧':'正侧',[['N24/input',-1],...row4.map(a=>counted('N24',v,a,[78,j?47:59,170,j?59:47],[65,17,196]))]]),264)

if(process.env.REVIEW){
 const pickIds=['X106','X210','H15','X211','N15','N04','N18','X174']
 const rows=['id,view,mean_abs_FK']
 let ranked=[]
 for(let i of pickIds){
  const f=load(resolve(i+'/F')),k=load(resolve(i+'/K'))
  const order=[]
  for(let v=1;v<=6;v++){
   let d=0
   for(let y=0;y<320;y++)for(let x=0;x<320;x++){
      let a=f(v,x,y),b=k(v,x,y)
      d+=Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1])+Math.abs(a[2]-b[2])
   }
   const mad=d/(320*320*3)
   order.push([v,mad]);rows.push([i,v,mad].join(','))
  }
  const top=order.sort((a,b)=>b[1]-a[1]).slice(0,2)
  ranked.push([i,'V'+top[0][0]+'   /   V'+top[1][0],[[i+'/input',-1],...top.flatMap(([v])=>['A','F','K','GT'].map(a=>[i+'/'+a,v-1]))]])
 }
 fs.writeFileSync('review.csv',rows.join('\\n')+'\\n')
 draw('review','补充检查    /    固定引导与跨视角复核','每件选取 F、K 像素差异最大的两个视角，差异大小不表示质量优劣。', ['输入','A','F','K','GT','A','F','K','GT'],ranked,138)
}
if(process.env.FULL){
 for(const i of ids.filter(x=>config.repeat.split(' ').indexOf(x)<0)){
    const keys=['raw','A','F','D','E',...(process.env.K?['K']:[]),'GT']
    draw('all-'+i,name(i)+'    /    '+i+'    ·    种子 '+require('./data/'+i+'/E.json').seed,'逐行比较同一组视角是否相容，再逐列核对同一机位的形状。红框只用于观察。',['输入原图','V1','V2','V3','V4','V5','V6'],keys.map(k=>[titles[k],'',[[i+'/input',-1],...[1,2,3,4,5,6].map(v=>k==='raw'?[i+'/'+k,v-1]:pick(i,k,v))]]),177)
 }
}
if(process.env.EXTRA){
 const photo=(i,a,v,z,b,c)=>[(z===42&&a!=='J'||a==='GT'?i:i+'-'+z)+'/'+a,v-1,b,c]
 draw('lamp','灯头粘连    /    放宽检测条件的影响','E 使用原有的空隙检测，J 只取消深入前景的要求。正面轮廓能否区分五个灯头，仍需与同一机位核对。',['输入原图','无引导 A','固定 F','局部抑制 E','放宽检测 J','真值 GT'],[1,5].map(v=>['N10  V'+v,'种子 42',[['N10/input',-1],...['A','F','E','J','GT'].map(a=>photo('N10',a,v,42,[45,46,231,104],[29,6,265]))]]),205)
 draw('multiseed','更换种子后，局部改善能否保留？','同一行比较固定 F 和局部抑制 E。每个种子重新生成无引导预览并计算控制区域，未根据结果选图。',['F · 42','E · 42','F · 123','E · 123','F · 2026','E · 2026','真值 GT'],[focus[0],focus[1],focus[2],focus[3],focus[4]].map(([i,v,c,b,t])=>[t,i+' / V'+v,[...[42,123,2026].flatMap(z=>['F','E'].map(a=>photo(i,a,v,z,b,c))),photo(i,'GT',v,42,b,c)]]),184)
}

if(process.env.K){
 const rows=['A','F','K','GT'],header=['输入图像','无引导','固定深度引导','跨视角复核','真值']
 for(const [id,dest,label] of [['N24','tool','五齿工具'],['X082','chair','六柱椅背']]){
  const chair=id==='X082'
  const items=[2,5].map((v,j)=>['V'+v,id,[[id+'/input',-1],...rows.map(a=>counted(id,v,a,chair?(j?[50,76,216,110]:[78,82,177,75]):[78,j?47:59,170,j?59:47],chair?[39,23,239]:[65,17,196]))]])
  draw('plate-'+dest,'','',header,items,274)
 }
 const table=[3,6].map((v,j)=>['V'+v,'X210',[['X210/input',-1],...rows.map(a=>['X210/'+a,v-1,box.X210[v],[57,48,207]])]])
 draw('plate-table','','',header,table,274)
}
if(process.env.REPEAT_K){
 const p=(id,a,v,z,b,c)=>[(z===42||a==='GT'?id:id+'-'+z)+'/'+a,v-1,b,c]
 draw('robust','复测    /    跨视角复核在不同种子下的结果','每对相邻列使用同一种子。红框表示固定的观察范围，末列为同机位真值。',['固定 · 42','复核 · 42','固定 · 123','复核 · 123','固定 · 2026','复核 · 2026','真值'],focus.map(([i,v,c,b,t])=>[t,i+' / V'+v,[...[42,123,2026].flatMap(z=>['F','K'].map(a=>p(i,a,v,z,b,c))),p(i,'GT',v,42,b,c)]]),184)
}

if(process.env.REPEAT_K){
 for(const i of ['N10','X082','N24']){
   const vrows=[]
   for(const z of [123,2026])for(const a of ['A','F','K']){
     vrows.push([titles[a], '种子 '+z,[[i+'/input',-1],...[1,2,3,4,5,6].map(v=>[i+'-'+z+'/'+a,v-1,box[i]?.[v]])]])
   }
   vrows.push(['真值 GT','',[[i+'/input',-1],...[1,2,3,4,5,6].map(v=>pick(i,'GT',v))]])
   draw('rerun-'+i,name(i)+'    /    六个视角的复测','每组三行共用同一随机种子。单个视角的局部改善能否在其他视角保留？',['原图','V1','V2','V3','V4','V5','V6'],vrows,174)
 }
}

if(process.env.REPEAT_K){
 const cells=[2,5].map(v=>['V'+v,'N10 · 123',[['N10/input',-1],...['A','F','K','GT'].map(a=>[(a==='GT'?'N10':'N10-123')+'/'+a,v-1,box.N10[v],[34,15,250]])]])
 draw('plate-lamp','','',['输入图像','无引导','固定深度引导','跨视角复核','真值'],cells,274)
}
