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
const config=JSON.parse(fs.readFileSync("samples.json"))
const name=i=>config.names[i.split('s')[0]]
const ids=['dev','scans','synth','repeat'].flatMap(k=>config[k].split(' '))
function resolve(file){return path.join(root,file+'.png')}
const pick=(i,m,v)=>[i+'/'+m,v-1,box[i.split('s')[0]]?.[v]]
const labels={raw:'TGS 深度',A:'无引导',F:'固定 0.75',T:'分时引导',P:'置信度分时',GT:'GT 真值'}
const desc={raw:'同一份 3DGS',A:'Zero123++',F:'全程恒定',T:'前强后弱',P:'按位置调幅',GT:'仅用于评估'}
const available=i=>['A','T','F','P','GT'].every(m=>fs.existsSync(resolve(i+'/'+m)))
for (let i of ids.filter(available)){
 const r=JSON.parse(fs.readFileSync(path.join(root,i,'source.json')))
 draw(i,name(i)+'    /    '+i+'     ·     随机种子 '+r.seed,'同一列为同一相机。按行检查同一物体的几何关系，再按列比较不同方法。'+(box[i.split('s')[0]]?'红框标注观察区域。':''),['输入原图','V1','V2','V3','V4','V5','V6'],Object.keys(labels).map(m=>[labels[m],desc[m],[[i+'/input',-1],...[1,2,3,4,5,6].map(v=>m==='raw'?[i+'/raw',v-1]:pick(i,m,v))]]),184)
}
function compare(dest,title,subtitle,list){
 if(list.some(([i])=>!available(i)))return
 draw(dest,title,subtitle,['输入原图','无引导 ①','无引导 ②','固定 ②','分时 ②','置信度分时 ②','GT ②'],list.map(([i,v,w])=>[name(i),(i.includes('s')?'种子 '+i.split('s')[1]:i)+'  V'+v+' / V'+w,[[i+'/input',-1],pick(i,'A',v),...['A','F','T','P','GT'].map(m=>pick(i,m,w))]]),185)
}
compare('start','首批对照    /    姿态与部件数量','红框对照同一只手与椅背立柱。左两张无引导图来自同一次六视图生成，后续各列固定在第二个方向。',[['H05',1,5],['X082',2,5]])
compare('gallery','哪些冲突可以用深度缓解？','同一行的无引导 ① 和 ② 是两个视角。后四列与 ② 同机位。红框定位观察区域，包含修复与未修复情况。',[['H05',1,5],['X082',2,5],['X214',1,2],['H19',5,2]])
compare('count','细长部件    /    数清数量之后，还要检查连接','每行比较同一排构件。受遮挡或端点重叠影响的视角不作数量判断。',[['N24',2,5],['X106',1,5],['X080',1,5],['N18',1,5]])
compare('repeat','复测    /    输入固定，重新采样','上两行使用种子 123 和 2026。下两行为三脚凳的种子 42 和 2718。共同多一条腿单列为形状偏差。',[['H05s123',1,5],['H05s2026',1,5],['T10',2,4],['T10s2718',2,4]])
function detail(file,title,note,items){
 if (items.some(([i])=>!available(i)))return
 draw(file,title,note,['输入原图','TGS 深度','无引导','固定 0.75','分时','置信度分时','GT'],items.map(([i,v])=>[name(i),i+'  /  V'+v,[[i+'/input',-1],[i+'/raw',v-1],...['A','F','T','P','GT'].map(m=>pick(i,m,v))]]),182)
}
detail('detail','深度保留了什么，又丢掉了什么？','红框内的灯泡间隙和剪刀双孔在深度图中已不清楚。比较同机位的无引导、三种引导及真值。',[['N10',5],['X216',1]])
detail('examples','姿态、数量和外观    /    共享深度的能力边界','观察红框中的手臂、椅背立柱与背面眼睛。固定和两种分时方式使用同一张深度条件。',[['H05',5],['X082',5],['N10',5],['H19',2]])
const neg=['H05','X082','X214','H19','N24','X080','X106','N18','H13']
if(neg.every(i=>fs.existsSync(resolve(i+'/W')))){
 draw('swap','同一份深度，改变视角对应','仅把仰角同为 −20° 的 V2 和 V4 深度互换。种子、深度图集合和引导强度保持不变。比较 V2 的输出。',['输入原图','错位深度','正确深度','错位生成','正确生成','GT'],['H05','X082','X214','N24'].map(i=>[name(i),i+'  /  V2',[[i+'/input',-1],[i+'/swap',1],[i+'/raw',1],...['W','F','GT'].map(m=>pick(i,m,2))]]),187)
}
const plates=[['X214',2],['X217',5],['N15',2],['H05',5]]
if(plates.every(([i])=>fs.existsSync(resolve(i+'/F-support')))){
 draw('support','几何核查    /    前景位置能否得到其他五个视角的支持？','橙红表示在采样射线上找不到五个视图同时支持的位置。青色只说明轮廓相容。角度和分割误差也会影响结果。',['输入原图','无引导','无引导核查','固定 0.75','固定核查','GT'],plates.map(([i,v])=>[name(i),i+'  /  V'+v,[[i+'/input',-1],...['A','A-support','F','F-support','GT'].map(m=>[i+'/'+m,v-1])]]),183)
}
const scanlist=['X210','X211','X216','X217','X162','X174']
if(scanlist.every(available))detail('scans','补充验证    /    六个扫描资产','顺序固定。输入均为扫描资产渲染图。每行选同一机位展示，完整六视图见逐例图册。',scanlist.map((i,j)=>[i,[4,1,1,5,2,4][j]]))
if(config.synth.split(' ').every(available))detail('synth','补充验证    /    六个合成物体','与扫描资产使用相同的四组条件和随机种子配对规则。建议重点看立柱、灯泡间隙和手臂连接。',config.synth.split(' ').map((i,j)=>[i,[5,5,1,2,1,2][j]]))
const chairCounts={A:[[123,147,169,188,210],[98,133,170,206]],F:[[98,130,154,178,205,236],[72,103,121,146,172,197,243]],T:[[98,130,154,178,205,236],[72,103,121,146,172,197,243]],P:[[98,130,154,178,205,236],[72,103,121,146,172,197,243]],GT:[[102,127,152,179,205,233],[74,103,136,169,204,239]]}
draw('chair','六柱椅背    /    两个视角分别有几根柱？','数字按各视角从左到右独立编号，包含两侧边柱。固定引导使计数更接近真值，但同组两视角仍相差一根。',['无引导','固定 0.75','分时','置信度分时','GT'],[2,5].map((v,j)=>['视角 '+v,j?'背侧':'正侧',Object.entries(chairCounts).map(([a,pts])=>['X082/'+a,v-1,box.X082[v],[26,28,266],pts[j].map((x,k)=>[x,j?140:130,k+1])])]),253)
fs.writeFileSync('tables/inspection.csv','\ufeffid,arm,view,visible_count,x_pixel,y_pixel\n'+Object.entries(chairCounts).flatMap(([a,pts])=>pts.map((xs,j)=>['X082',a,j?5:2,xs.length,xs.join(' '),j?140:130].join(','))).join('\n')+'\n')
draw('arms','同一只手能否在两个视角保持举起？','每一列使用相同条件。检查手掌相对肩膀的位置。红框用于观察姿态，手掌和头部仍有粘连。',['原图','TGS 深度','无引导','固定 0.75','分时','置信度分时','GT'],[1,5].map(v=>['H05   V'+v,'种子 42',[['H05/input',-1],['H05/raw',v-1],...['A','F','T','P','GT'].map(m=>pick('H05',m,v))]]),192)
