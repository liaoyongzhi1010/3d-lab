const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||'raw';const out='figures'
function draw(dest,title,sub,cols,rows,N=212){
 const clean=dest.startsWith("plate-"),top=clean?56:122
 const left=clean?141:139, W=left+N*cols.length+18,H=top+4+N*rows.length+17;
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
 if(box){let [a,b,c,d]=box.map((value,index)=>(value-(index===0?ox%320:index===1?oy%320:0))*(N-4)/dim);let r=Math.min(N-7,a+c),bt=Math.min(N-7,b+d);a=Math.max(3,a);b=Math.max(3,b);c=r-a;d=bt-b;rect(x+a,y+b,c,d,'none','#fff',4);rect(x+a,y+b,c,d,'none','#f22c31',2.6)}
 }
 rect(0,0,W,H,clean?'white':'#f6f8fb');if(!clean){t(19,35,title,25,1); t(19,66,sub,16,0,'#465c76')}
 cols.forEach((c,j)=>t(left+N*(j+.5),top-17,c,clean?23:18,1,'#20405a','middle'))
 rows.forEach(([a,b,items],i)=>{let y=top+i*N;t(16,y+N*.47,a,18,1);t(16,y+N*.47+27,b,15,0,'#486278');items.forEach((v,j)=>pic(v[0],left+j*N,y,v[1],v[2],v[3],v[4]))})
 const defs=Array.from(ds.values()).map(m=>'<image id="'+m.id+'" width="'+m.w+'" height="'+m.h+'" xlink:href="data:image/png;base64,'+m.raw+'"/>').join('')
 const svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB, sans-serif"><defs>'+defs+'</defs>'+buf.join('')+'</svg>'
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,dest+'.png')],{input:svg})
 if(clean){
    fs.mkdirSync('paper',{recursive:true})
    fs.writeFileSync('paper/'+dest+'.svg',svg)
    cp.execFileSync('rsvg-convert',['--unlimited','-z','2','-o',path.join('paper',dest+'@2x.png')],{input:svg})
 }
}






const add=require('./supplement/pool.json'),pool=require('./pool.json'),names={...pool,...add,N10:{name:'五灯支架'},N24:{name:'五齿工具'}}
function path5903(i,a) {
 const p='contrast/runs/'+i+'-5903/'
 if(['raw','input','GT'].includes(a))return 'data/'+i+'/'+a
 return p+(a==='K'&&!require('./'+p+'route.json').active?'F':a)
}
const use=(i,n,a)=>+n===5903?path5903(i,a):(add[i]?'supplement/':'')+(a==='A'&&Number(n)===42||['raw','input','GT'].includes(a)?'data/'+i+'/'+a:'runs/'+i+'-'+n+'/'+a)
const resolve=f=>f+'.png'
const item=(i,n,a,v)=>[use(i,n,a),v-1]
const cols=['输入','V1','V2','V3','V4','V5','V6']
const full=(i,n,k)=>[i+'  '+k,names[i].name,[[use(i,n,'input'),-1],...[1,2,3,4,5,6].map(v=>item(i,n,k,v))]]
if(process.argv[2]==='before'){
 const ids=process.argv.slice(4)
 draw(process.argv[3],'筛查    /    生成视图与同机位真值','每件上行为无引导六视图 A，下行为真值 GT。仅在相同机位确实能看到相应部件时判读。',cols,ids.flatMap(i=>['A','GT'].map(a=>full(i,42,a))),156)
}

const boxes={H17:{1:[160,20,106,157],2:[157,26,94,138],4:[65,22,104,165],5:[47,13,139,164]},
 H20:{2:[161,52,128,166],5:[11,54,126,176]},N30:{2:[51,48,209,110],5:[44,48,225,117]},
 N05:{1:[38,60,258,142],4:[44,66,217,136],5:[62,34,198,161]}}
const marked=(i,n,a,v)=>[...item(i,n,a,v),boxes[i]?.[v]]
if(process.argv[2]==='selection'){
 const list=[['H17',2,5,'举臂玩偶'],['N05',1,4,'梳齿架'],['N30',2,5,'六灯支架']]
 draw('screen','生成前筛查    /    哪些局部值得复测？','红框对照同一机位。第一行检查举起的手臂，第二行检查柱间多出的结构，第三行检查灯头数量与间隙。',['输入图','无引导 · 角度一','真值 · 角度一','无引导 · 角度二','真值 · 角度二'],list.map(([i,u,v,title])=>[title,i+'   V'+u+' / V'+v,[[use(i,42,'input'),-1],...[u,v].flatMap(j=>['A','GT'].map(a=>marked(i,42,a,j)))]]),227)
}

Object.assign(boxes,{
 H07:{1:[193,48,109,131],2:[124,14,121,107],3:[27,57,100,173],4:[48,55,157,102],5:[101,11,106,108],6:[179,52,83,137]},
 G09:{1:[87,44,143,127],2:[76,40,158,127],3:[68,46,165,102],4:[91,54,126,97],5:[93,38,153,128],6:[92,46,145,123]},
 G06:{1:[49,59,223,142],5:[31,49,248,147]},
 H18:{1:[145,37,127,130],2:[145,45,138,121],4:[36,35,125,126],5:[26,28,126,136]},
 N28:{1:[70,24,164,104],2:[65,36,190,108],4:[72,32,179,105],5:[62,19,187,111]},
 N26:{1:[43,36,232,134],2:[51,43,215,116],4:[45,22,227,142],5:[40,32,233,119]},
 H16:{1:[129,36,142,134],2:[159,54,134,134],4:[28,49,130,136],5:[23,32,135,162]},H08:{1:[121,41,142,152],2:[170,102,93,124],4:[78,37,145,127],3:[48,37,147,137],5:[146,29,123,134],6:[152,41,120,145]},
 N03:{1:[24,38,264,108],2:[60,22,205,128],4:[33,47,241,96],5:[42,30,222,133]},N02:{1:[64,25,189,113],2:[65,37,181,122],4:[63,34,188,102],5:[64,24,182,121]},
 N01:{1:[50,38,237,115],4:[57,52,204,98]},N10:{2:[54,37,195,127],5:[54,46,222,122]},N24:{2:[66,50,192,104],5:[63,41,196,108]}
})
if(process.argv[2]==='quick'){
 const ids=process.argv.slice(4),keys=process.env.K?['F','K','GT']:['A','F','GT']
 draw(process.argv[3],'六视角复核    /    种子 42','A 无引导     F 固定引导     K 跨视角复核     GT 同机位真值。红框只标记需比较的位置。',cols,ids.flatMap(i=>keys.map(a=>[i+'  '+a,names[i].name,[[use(i,42,'input'),-1],...[1,2,3,4,5,6].map(v=>marked(i,42,a,v))]])),141)
}

if(process.argv[2]==='archive'){
 const cases=process.argv.slice(5)
 draw(process.argv[3],'历史玩偶的举手动作复查','比较整组姿态与同机位真值。红框会单独用于确认后的细节图。',cols,cases.flatMap(i=>['A','GT'].map(k=>[i,k,[[process.argv[4]+'/'+i+'/input',-1],...[1,2,3,4,5,6].map(v=>[process.argv[4]+'/'+i+'/'+k,v-1])]])),126)
}

if(process.argv[2]==='arms'){
 const lst=[['H13',2,[128,16,130,180]],['H13',4,[51,15,127,183]],['H14',2,[147,48,132,122]]]
 draw('plate-reference','','',['输入图像','无引导','固定引导','跨视角复核','真值'],lst.map(([i,v,b])=>['V'+v,i,[['archive/'+i+'/input',-1],...['A','F','K','GT'].map(a=>['archive/'+i+'/'+a,v-1,b,[22,2,277]])]]),232)
}

function compare(name,ids,title,sub,N=204){
 let rows=ids.map(([i,n,v,c,b])=>['V'+v,i+' · '+n,[[use(i,n,'input'),-1],...['A','F','K','GT'].map(a=>[use(i,n,a),v-1,b||boxes[i]?.[v],c])]])
 draw(name,title,sub,['单张输入','无引导','固定引导','跨视角复核','同机位真值'],rows,N)
}
if(process.argv[2]==='spot'){
 const t=process.argv.slice(4).map(z=>z.split('-'))
 compare(process.argv[3], t.map(([i,n,v])=>[i,+n,+v,[31,12,262]]),'局部对照    /    同种子、同视角','逐行看固定引导与跨视角复核的差异。红框位置由相同视角确定，不参与推理。',211)
}
if(process.argv[2]==='trial'){
 let [i,n]=process.argv[3].split('-')
 draw('trial-'+i+'-'+n,names[i].name+'    /    '+i+'    ·    种子 '+n,'同一行来自一次完整的六视图生成。红框只用于对照同一机位。',cols,['raw','A','F','K','GT'].map((a,k)=>[['TGS 深度','无引导','固定引导',+n===5903?'方向性检查':'跨视角复核','同机位真值'][k],a==='raw'?'':a==='K'&&+n===5903?'R':a,[[use(i,n,'input'),-1],...[1,2,3,4,5,6].map(v=>a==='raw'?item(i,n,a,v):marked(i,n,a,v))]]),173)
}

if(process.argv[2]==='more'){
 const list=process.argv.slice(4),raw=process.argv[3]
 draw('candidates','额外筛查    /    改变观察角度与部件数量','无引导六视图。各列摄像机相同。',cols,list.map(i=>[i,'种子 42',[[raw+'/'+i+'/input',-1],...[1,2,3,4,5,6].map(v=>[raw+'/'+i+'/views',v-1])]]),139)
}

if(process.argv[2]==='hands'){
 const rows=[]
 for(let i of ['H17','H16','H20'])for(let n of [42,123,2026])rows.push([i,''+n,[[use(i,n,'input'),-1],...[1,2,3,4,5,6].map(j=>item(i,n,'A',j))]])
 draw('hands','举臂与侧伸手    /    无引导的重复采样','每件输入独立生成三次。横向比较六个角度，纵向比较种子。',cols,rows,117)
}

if(process.argv[2]==='vanish'){
 let a=[['H17',2],['H17',5],['H18',2],['H18',5]]
 draw('vanish','手臂在哪里？    /    两组侧视输入','每两行是一件物体。V5 红框覆盖真值中手臂的位置，实际生成可能存在姿态偏转或遮挡。',['单张输入','无引导 · 种子 42','同机位真值'],a.map(([i,v])=>['V'+v,i,[[use(i,42,'input'),-1],...['A','GT'].map(k=>[use(i,42,k),v-1,boxes[i][v],[26,5,266]])]]),236)
}

if(process.argv[2]==='maps'){
 let examples=process.argv.slice(4)
 draw(process.argv[3],'复核实际削弱了哪里的深度？','黄色是通过复核的空隙，青色越亮表示附近引导减弱越多，深蓝保留固定强度。红框只作局部定位。',['无引导','TGS 深度','复核与作用范围','固定引导','跨视角复核','同机位真值'],examples.map(id=>{
  let [i,n,v]=id.split('-')
  return [i+'  V'+v,'种子 '+n,['A','raw','gate','F','K','GT'].map(k=>[use(i,n,k),v-1,boxes[i]?.[v]])]
 }),181)
}
if(process.argv[2]==='detail'){
 const list=process.argv.slice(4).map(x=>x.split('-'))
 compare('plate-'+process.argv[3],list.map(([i,n,v])=>[i,+n,+v,[24,7,274]]),'','',235)
}

if(process.argv[2]==='export'){
  fs.writeFileSync('boxes.json',JSON.stringify(boxes,null,2)+'\n')
}

if(process.argv[2]==='five'){
 const rows=[42,123,2026,2718,31415].map(n=>[String(n),n===42||n===123||n===2026?'上轮':'本轮',['N10','N24'].flatMap(i=>['F','K','GT'].map(a=>[a!=='GT'&&[42,123,2026].includes(n)?'archive/'+i+'-'+n+'/'+a:use(i,n,a),4,boxes[i][5],i==='N10'?[29,4,263]:[59,14,202]]))])
 draw('old-five','五灯支架与五齿工具    /    五个种子复核','固定 V5 机位。左右两组分别看灯头分离、齿顶横杆和齿数。前 3 个种子来自上一轮，后 2 个是新采样。',['五灯 · 固定','五灯 · 复核','同机位真值','五齿 · 固定','五齿 · 复核','同机位真值'],rows,182)
}
if(process.argv[2]==='stack'){
 const i=process.argv[3],v=Number(process.argv[4]),lst=[42,123,2026]
 draw('stack-'+i,names[i].name+'    /    三种子对照','固定 V'+v+' 机位。每行是同种子无引导预览、预测深度、复核区域、两种引导和真值。',['无引导','TGS 深度','复核区域','固定引导','跨视角复核','真值'],lst.map(n=>['种子 '+n,i+'  V'+v,['A','raw','gate','F','K','GT'].map(a=>[use(i,n,a),v-1,boxes[i]?.[v]])]),191)
}

if(process.argv[2]==='count'||process.argv[2]==='count5903'){
 const fresh=process.argv[2]==='count5903'
 const {load,scan}=require('./scan.cjs'),rows=[],store=['id,seed,arm,view,y,threshold,min_width,segments,centers']
 for(let n of (fresh?[5903]:[2718,31415]))for(let v of [2,5]){
   let frames=[['data/N24/input',-1]]
   for(let a of ['A','F','K','GT']){
     const file=use('N24',n,a)
     let pts
     if(a==='K'||a==='GT'){
       const img=load(file+'.png')
       for(let y of [116,120,124])for(let t of [8,10,12]){
         let spans=scan(img,v,y,t,false).filter(([l,r])=>r-l>=4),centers=spans.map(([l,r])=>Math.round((l+r)/2))
         store.push(['N24',n,a,v,y,t,5,centers.length,centers.join(' ')].join(','))
         if(y===120&&t===10)pts=centers.map((x,j)=>[x,y,j+1])
       }
     }
     frames.push([file,v-1,[67,v===2?45:38,187,v===2?58:62],[54,12,211],pts])
   }
   rows.push(['V'+v,'种子 '+n,frames])
 }
 draw(fresh?'plate-count5903':'plate-count','','',['输入图像','无引导','固定引导',fresh?'方向性检查':'跨视角复核','真值'],rows,212)
 fs.writeFileSync(fresh?'contrast/teeth5903.csv':'teeth.csv',store.join('\n')+'\n')
}

if(process.argv[2]==='bulbs'){
 const {load}=require('./scan.cjs'),{parts,file}=require('./bulbs.cjs')
 const rows=[['N10',123],['N10',2718],['N30',123]].map(([i,n])=>{
   const frames=[['data/'+i+'/input',-1]]
   for(let a of ['F','K','GT']){
     const f=file(i,n,a),p=parts(load(f+'.png'),5,35)
     frames.push([f,4,[45,53,230,109],[30,4,263],p.map(([x,y],j)=>[x,y-30,j+1])])
   }
   return [i+'   V5','种子 '+n,frames]
 })
 draw('plate-bulbs','','',['单张输入','固定引导','跨视角复核','同机位真值'],rows,234)
}

if(process.argv[2]==='pre-add'){
 const rows=['N28','N26','H18'].flatMap(i=>[2,5].map(v=>[i+'   V'+v,names[i].name,[[use(i,42,'input'),-1],...['raw','A','A','GT'].map((k,l)=>marked(i,l===2?123:42,k,v))]]))
 draw('pre-add','多余连接与手臂可见性    /    引导前的对照','同一组相机。红框标记需要核对的位置。先看无引导生成，再检查同机位真值能否排除遮挡。',['单张输入','TGS 深度','无引导 · 42','无引导 · 123','同机位真值'],rows,190)
}

if(process.argv[2]==='a-seeds'){
 const rows=['N28','N26','H18'].flatMap(i=>[42,123,2026].map(n=>[i,'种子 '+n,[[use(i,n,'input'),-1],...[1,2,3,4,5,6].map(v=>marked(i,n,'A',v))]]))
 draw('a-seeds','无引导六视图    /    新增三组输入','先逐种子检查六视角的局部结构，再固定采样条件比较两种深度引导。',cols,rows,117)
}

if(process.argv[2]==='sockets'){
 const {load}=require('./scan.cjs'),{parts,file}=require('./bulbs.cjs')
 const rows=[]
 const i='N26'
 for(let n of [42,123,2026])for(let v of [2,5]){
   if(!fs.existsSync(file(i,n,'K')+'.png'))continue
   const frames=[['supplement/data/N26/input',-1]]
   for(let a of ['A','F','K','GT']){
     const f=file(i,n,a),p=parts(load(f+'.png'),v,65,true)
     frames.push([f,v-1,[41,50,243,135],[34,4,254],p.map(([x,y],j)=>[x,y+22,j+1])])
   }
   rows.push(['V'+v,'种子 '+n,frames])
 }
 draw('plate-sockets','','',['单张输入','无引导','固定引导','跨视角复核','同机位真值'],rows,205)
}
if(process.argv[2]==='rake'){
 const {load,scan}=require('./scan.cjs'),rows=[],store=['id,seed,arm,view,y,threshold,min_width,segments,centers']
 for(let n of [42,123,2026])for(let v of [2,5]){
   if(!fs.existsSync(use('N28',n,'K')+'.png'))continue
   const frames=[['supplement/data/N28/input',-1]]
   for(let a of ['A','F','K','GT']){
     const file=use('N28',n,a)
     let pts
     if(a==='K'||a==='GT'){
       const img=load(file+'.png')
       for(let y of [116,120,124])for(let t of [8,10,12]){
         let spans=scan(img,v,y,t,false).filter(([l,r])=>r-l>=4),centers=spans.map(([l,r])=>Math.round((l+r)/2))
         store.push(['N28',n,a,v,y,t,5,centers.length,centers.join(' ')].join(','))
         if(y===120&&t===10)pts=centers.map((x,j)=>[x,y,j+1])
       }
       if(a==='K' && new Set(store.slice(-9).map(q=>q.split(',')[7])).size>1)pts=undefined
     }
     frames.push([file,v-1,[65,40,193,63],[51,9,217],pts])
   }
   rows.push(['V'+v,'种子 '+n,frames])
 }
 draw('plate-rake','','',['单张输入','无引导','固定引导','跨视角复核','真值'],rows,212)
 fs.writeFileSync('rake.csv',store.join('\n')+'\n')
}

if(process.argv[2]==='fresh'){
 const rows=process.argv.slice(3).map(iv=>{
   const [i,v]=iv.split('-'),n=5903
   return [i+'   V'+v,'种子 5903',[[use(i,n,'input'),-1],...['A','F','K','GT'].map(a=>[use(i,n,a),+v-1,boxes[i]?.[v],[24,7,274]])]]
 })
 draw("plate-fresh","","",['单张输入','无引导','固定引导','方向性检查','同机位真值'],rows,211)
}

if(process.argv[2]==='selected'){
 const sel=[['N10',123,5],['N26',123,5],['N24',42,2],['N24',42,5]]
 const rows=sel.map(([i,n,v])=>{
 const f=a=>['N10','N24'].includes(i)&&a!=='GT'?'archive/'+i+'-'+n+'/'+a:use(i,n,a)
 let box=i==='N24'?[72,46,178,76]:[41,53,240,107]
 let bounds=i==='N24'?[55,14,216]:[27,2,270]
 return [i+'   V'+v,'种子 '+n,[[use(i,n,'input'),-1],...['A','F','K','GT'].map(a=>[f(a),v-1,box,bounds])]]
 })
 draw('plate-selected','','',['单张输入','无引导','固定引导','跨视角复核','同机位真值'],rows,223)
}
