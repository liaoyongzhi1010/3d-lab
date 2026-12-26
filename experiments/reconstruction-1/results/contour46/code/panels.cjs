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


const prev=fs.existsSync('../final42/raw')?'../final42':'../02-共享三维引导-六视图对照'
const archive=fs.existsSync('../paired43/raw')?'../paired43':'../03-固定深度与去噪交换'
const review=JSON.parse(fs.readFileSync(prev+'/review.json'))
function resolve(file){
 const [id,m]=file.split('/'),folder=['D','F','Q','V','L','U','M'].includes(m)?root:(id.startsWith('T10')||m=='R')?archive+'/raw':prev+'/raw'
 return path.join(folder,file+'.png')
}
const pick=(i,m,v)=>[i+'/'+m,v-1,box[i.split('s')[0]]?.[v]]
const basecols=['输入原图','A 无引导','B 固定 0.50','固定 0.75','C 普通自适应','D 轮廓保护','GT 真值']
const scan=(i,v)=>[[i+'/input',-1],...['A','B','F','R','D','GT'].map(m=>pick(i,m,v))]
function pair(i,vs,t,s){
 if(!fs.existsSync(resolve(i+'/F')))return
 draw(i+'-focus',t,s,basecols,vs.map(v=>['视角 '+v,i+'   /   V'+v,scan(i,v)]),188)
}
pair("H05",[1,2,5],"举手玩偶    /    同一只手在三个视角的位置","红框对照手臂与头部的相对位置。V3、V6 遮挡明显，未用于判读举手动作。种子 42。")
pair("T10",[2,4,6],"三脚凳    /    数一数座面下的支撑","V2、V4 同时多出一条腿属于共同偏差。红框还可检查腿尖与凳面的连接。种子 42。")
pair("X214",[1,2,5],"玩具马    /    从尾部下方检查后腿","重点对照 V2、V5 侧面的后腿，注意腿是否完整、两蹄是否粘连。种子 2026。")

pair("X082",[2,5],"六柱椅背    /    两个方向能否数出同样多的柱子","先数 V2、V5 的红色立柱。柱之间的缝隙与承重横杆都应保留。种子 42。")
pair("H19",[2,3,5],"背面生眼    /    轮廓相似时的朝向判断","V2、V3 是背侧，V5 是正面。看背侧是否也出现了眼睛。种子 42。")
pair("H14",[1,2,5],"伸手玩偶    /    手掌是否与身体相连","多个方向的手臂都断开属于共同的连接错误。对照手腕和身体之间是否留空。种子 42。")
pair("X080",[1,5],"四柱椅背    /    中间两柱的间隙","红框检查中间两柱是否粘成一块。种子 42。")
pair("N18",[1,5],"七柱长椅    /    柱间空隙与连接","种子 42。核对 V1 与 V5 的靠背结构。")
pair("N24",[2,5],"五齿工具    /    齿数和空隙","同一处齿间空隙是否保留。种子 42。")
pair("X106",[1,5],"球头立柱    /    球头与支撑柱","种子 42。对照红框中的数量、缺口与连接关系。")
pair("H13",[2,4,5],"举臂玩偶    /    手臂是否分叉","种子 42。核对头顶多余的手臂与肩部连接。")
const rows={raw:'TGS 深度',A:'A   无引导',B:'B   固定 0.50',F:'B   固定 0.75',R:'C   普通自适应',D:'D   轮廓保护',Q:'D   轮廓保护',GT:'GT  真值',M:'分区常数'}
const subrow={raw:'六个目标相机',A:'Zero123++',B:'原对照',F:'强度对照',R:'基准 0.50',D:'基准 0.50',Q:'基准 0.75',GT:'仅评估使用',M:'基准 0.50'}
const ids='H05 T10 X214 H14 X082 H19 X080 N18 X106 N24 X212 X206 H01 H13 H15 H05s123 H14s123 T10s2718 H05s2026 H14s2026'.split(' ')
for(const i of ids){
 if(!fs.existsSync(resolve(i+'/F'))) continue
 const k=i.split('s')[0],seed=JSON.parse(fs.readFileSync(path.join(root,i,'D.json'))).seed
 const [name,kind,sub]=review[k]||['三脚凳','共同偏差','检查 V2 和 V4 的支撑数量与腿尖颜色。']
 const vs=[1,2,3,4,5,6],marks=box[k]
 const arms=['raw','A','B','F','R','D','Q','GT'].filter(m=>fs.existsSync(resolve(i+'/'+m)))
 draw(i,name+'    /    '+i+'    ·    种子 '+seed+'    ·    '+kind,(i.includes('s')?'额外种子单列复核。先看 A 的原始现象，再核对相同角度下的引导结果。':sub)+'  '+(marks?'红框位置沿用无引导时的观察区域。':'遮挡难以排除，不作修复判定。'),['输入原图',...vs.map(v=>'V'+v)],arms.map(m=>[rows[m],subrow[m],[[i+'/input',-1],...vs.map(v=>[i+'/'+m,v-1,m==='raw'?null:marks?.[v]])]]),186)
}

const zooms={H05:[1,5],X082:[2,5],T10:[2,4],H14:[2,5],H19:[5,2],X214:[1,2],H13:[2,5],X106:[1,5],N18:[1,5],N24:[2,5],X080:[1,5]}
function gallery(dest,items,title,note){
 if(items.some(i=>!fs.existsSync(resolve(i+'/Q'))))return
 const cols=['输入原图','无引导 ①','无引导 ②','固定 .50 ②','轮廓 .50 ②','固定 .75 ②','轮廓 .75 ②','GT ②']
 draw(dest,title,note,cols,items.map(i=>{
    const k=i.split('s')[0],[a,b]=zooms[k],name=review[k]?.[0]||'三脚凳'
    return [name,k+'   V'+a+' / V'+b,[[i+'/input',-1],pick(i,'A',a),...['A','B','D','F','Q','GT'].map(m=>pick(i,m,b))]]
 }),169)
}
gallery('gallery',['H05','X082','X214','H19'],'六视图中的部件冲突    /    修复、残留与失败','先对照两张无引导图。后五列固定在第二个方向，红框标记相同部件。不同方向看不见的区域不作比较。')
gallery('links',['H14','T10','X106','N24'],'连接与数量    /    数量恢复后，局部是否仍完整？','玩偶断手、三脚凳多腿属于共同形状错误。下两行对照立柱、齿数和缝隙。后五列均为第二个方向。')
gallery('hard',['H13','X080','N18','H19'],'仍未解决的结构问题    /    手臂、细柱与朝向','部件趋同仍可能共同画错。后五列均为第二个方向。')
for(const k of ['H05','H14','T10']){
 const batch=ids.filter(i=>i.split('s')[0]===k)
 if(batch.some(i=>!fs.existsSync(resolve(i+'/Q')))) continue
 const [a,b]=zooms[k]
 draw(k+'-seeds',(review[k]?.[0]||'三脚凳')+'   /   同一输入，不同种子','种子变化会影响无引导时的失败现象。固定与自适应使用相同初始种子，红框在各行保持不变。',['无引导 V'+a,'无引导 V'+b,'固定 .50','轮廓 .50','固定 .75','轮廓 .75','GT V'+b],batch.map(i=>['种子 '+(i.split('s')[1]||'42'),k+'    对照 V'+b,[pick(i,'A',a),...['A','B','D','F','Q','GT'].map(m=>pick(i,m,b))]]),183)
}

if(fs.existsSync(resolve('H05s123/Q')))draw('janus','种子 123    /    动作恢复后，背面出现新冲突','红框只检查头部。V1、V2 是正侧，V4、V5 是背侧。对照固定 0.50 与轮廓保护 0.50 的背面。',['输入原图','A 无引导','固定 0.50','轮廓 0.50','固定 0.75','轮廓 0.75','GT 真值'],[1,2,4,5].map(v=>['视角 '+v,'H05  /  123',[['H05s123/input',-1],...['A','B','D','F','Q','GT'].map(m=>['H05s123/'+m,v-1,[87,37,155,152],[43,4,238]])]]),173)

const band=[['H05',5],['X082',5],['X214',2],['H14',2]]
if(band.every(([i])=>fs.existsSync(resolve(i+'/U')))){
 draw('strength','固定深度引导的强度检查    /    四个原始样本','视角和种子固定，四档强度使用同一张输入和同一组深度。只作强度敏感性检查，不替代 14 组配对比较。',['输入原图','无引导','固定 0.25','固定 0.50','固定 0.75','固定 1.00','GT 真值'],band.map(([i,v])=>[review[i][0],i+'   /   V'+v,[[i+'/input',-1],...['A','L','B','F','U','GT'].map(m=>pick(i,m,v))]]),179)
}
const mi=[['X082',5],['X106',5],['H05',5],['H19',2]]
if(mi.every(([i])=>fs.existsSync(resolve(i+'/M')))){
 draw('matched','同样的边缘与内部平均权重    /    置信度是否有额外帮助？','分区常数在同一方向使用与轮廓保护相同的两区均值。数值见配对表，红框只标记部件。',['原始深度','无引导','固定 0.50','分区常数','轮廓 0.50','GT 真值'],mi.map(([i,v])=>[review[i][0],i+'   /   V'+v,[[i+'/raw',v-1],...['A','B','M','D','GT'].map(m=>pick(i,m,v))]]),180)
}
